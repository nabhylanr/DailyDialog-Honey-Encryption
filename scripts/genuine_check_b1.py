"""B1 genuine side of the model-free check (no GPU): B1's own flags (scripts/b1_decoys.flags, imported) on the
correct-key decryptions stored by scripts/b1_decoys.py.

    python scripts/genuine_check_b1.py --lane dd

Source: outputs/b1{,/t10}/progress.jsonl, candidate 0 = decryption under the correct key (batch 1, as at encryption;
b1_decoys.run_dialog). Checked before flagging: candidate 0 equals the B1-normalized plaintext of real_b1.jsonl and
round_trip is true for every message. B1 encrypts every message (no capacity limit), so nothing is "not encrypted".
Sanity: flags() on the first 20 saved decoys (decoys.jsonl) against the saved decoy.csv.
Writes outputs/genuine_check/<lane>/dd_B1/{messages.csv, report.json}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

from b1_decoys import flags  # noqa: E402

RUNS = {"dd8": (8, ROOT / "outputs/b1"), "dd10": (10, ROOT / "outputs/b1/t10")}
FLAGS = ["non_normalized", "empty", "unk", "rejectable"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lane", required=True)
    a = p.parse_args()
    t0 = time.perf_counter()
    out = ROOT / "outputs" / "genuine_check" / a.lane / "dd_B1"
    out.mkdir(parents=True, exist_ok=True)
    rows, checks, san = [], {}, []
    for setting, (turns, d) in RUNS.items():
        with open(d / "progress.jsonl", encoding="utf-8") as f:
            rs = [r for r in map(json.loads, f) if "candidates" in r]
        with open(d / "real_b1.jsonl", encoding="utf-8") as f:
            real = {r["dialog"]: r["utterances"] for r in map(json.loads, f)}
        checks[setting] = {"dialogs": len(rs), "messages": sum(len(r["round_trip"]) for r in rs),
                           "candidate0_equals_real_b1": sum(r["candidates"][0]["utterances"] == real[r["dialog"]] for r in rs),
                           "round_trip_messages_true": sum(sum(r["round_trip"]) for r in rs)}
        for r in rs:
            for t, x in enumerate(r["candidates"][0]["utterances"]):
                rows.append({"scheme": "B1", "dataset": "dd", "setting": setting, "turns": turns, "dialogue": r["dialog"],
                             "turn": t, "encrypted_ok": True, "cause": None,
                             "exact_recovery": x == real[r["dialog"]][t] and bool(r["round_trip"][t]), **flags(x), "text": x})
        saved = pd.read_csv(d / "decoy.csv")
        with open(d / "decoys.jsonl", encoding="utf-8") as f:
            dec = [json.loads(l) for l in f][:20]
        ids = [r["dialog"] for r in dec]
        got = pd.DataFrame([{"dialog": r["dialog"], "turn": t, **flags(x)} for r in dec for t, x in enumerate(r["utterances"])])
        ref = saved[saved["dialog"].isin(ids)].reset_index(drop=True)
        cols = ["dialog", "turn"] + FLAGS
        eq = (got[cols].astype(str).values == ref[cols].astype(str).values).all(axis=1) if len(got) == len(ref) else []
        san.append({"setting": setting, "decoy_dir": str(d.relative_to(ROOT)), "dialogs": len(dec), "messages": len(ref),
                    "messages_flags_identical": int(sum(eq)), "all_flags_identical": bool(len(eq) and all(eq))})
    msgs = pd.DataFrame(rows)
    msgs.to_csv(out / "messages.csv", index=False)
    report = {"scheme": "B1", "source": "outputs/b1{,/t10}/progress.jsonl candidate 0 (correct key, batch 1)",
              "decryption_checks": checks, "sanity": san,
              "recovery_mismatches": msgs.loc[~msgs["exact_recovery"], ["setting", "dialogue", "turn"]].to_dict("records"),
              "minutes": (time.perf_counter() - t0) / 60}
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)
    if report["recovery_mismatches"] or not all(s["all_flags_identical"] for s in san):
        sys.exit("B1 GENUINE CHECK FAILED")


if __name__ == "__main__":
    main()
