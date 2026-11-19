"""Post-shutdown check of outputs/b2_ref: re-decode the last 3 records of every batch and compare with what was saved.

    python scripts/b2ref_resume_check.py     # -> outputs/b2_ref/resume_check/resume_check.json

Decoys: the seed stream is rebuilt exactly as eval_dte.decoys() draws it (Random(seed + 1), seed_bits // 8 bytes per
turn, decoy_turns per dialog, dialogs in order), so decoy j gets the same bytes as B2's decoy j; the last 3 decoys of
dd8_main, dd8_extra and dd10 are decoded again with eval_dte.decode_dialog on the B2Ref dte and compared with
progress.jsonl (seed digest, text, ids, status), decoys.jsonl (text, status) and decoy.csv (all flag columns).
Genuine: Random(42) is advanced by the fill of every earlier encrypted message (seed_bits - bits bits each, in order),
the last 3 dialogs are encrypted + decrypted again and compared field by field with progress.jsonl.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import eval_dte as ed  # noqa: E402
from dailydialog import normalize  # noqa: E402

import pandas as pd  # noqa: E402

import genuine_check_run as gc  # noqa: E402
from b2ref_run import OUT, genuine, setup  # noqa: E402

BATCHES = [("l1", "dd8_main", 42, 300, 8), ("l1", "dd8_extra", 1042, 178, 8), ("l2", "dd10", 42, 322, 10)]
FLAGS = ["status", "n_tokens", "truncated", "non_canonical", "non_normalized", "empty", "rejectable"]


def decoy_checks(ref, new_state):
    res = []
    for lane, name, seed, n, turns in BATCHES:
        d = OUT / lane / "decoys" / name
        prog = [json.loads(x) for x in (d / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
        saved = [json.loads(x) for x in (d / "decoys.jsonl").read_text(encoding="utf-8").splitlines()]
        csv = pd.read_csv(d / "decoy.csv")
        drng = random.Random(seed + 1)
        seeds = [[drng.randbytes(ref.cfg.seed_bits // 8) for _ in range(turns)] for _ in range(n)]
        for j in range(n - 3, n):
            dec = ed.decode_dialog(ref, new_state("B2"), seeds[j])
            p = prog[j]
            rows = []
            for i, x in enumerate(dec):
                fl = {"truncated": x.status != "eom", "non_canonical": not ed.is_canonical(ref, x),
                      "non_normalized": normalize(x.text) != x.text, "empty": x.text.strip() == ""}
                rows.append({"status": x.status, "n_tokens": len(x.ids), **fl, "rejectable": any(fl.values())})
            got = pd.DataFrame(rows)[FLAGS].reset_index(drop=True)
            want = csv[csv["dialog"] == j].sort_values("turn")[FLAGS].reset_index(drop=True)
            r = {"lane": lane, "batch": name, "decoy": j, "call_index": p["call"],
                 "seed_digest": hashlib.sha256(b"".join(seeds[j])).hexdigest() == p["seeds"],
                 "text": [x.text for x in dec] == p["text"] == saved[j]["utterances"],
                 "ids": [x.ids for x in dec] == p["ids"],
                 "status": [x.status for x in dec] == p["status"] == saved[j]["status"],
                 "flags": got.astype(str).equals(want.astype(str))}
            r["all"] = all(r[k] for k in ("seed_digest", "text", "ids", "status", "flags"))
            res.append(r)
            print(json.dumps(r), flush=True)
    return res


def genuine_checks(ref, new_state):
    g = OUT / "l3" / "genuine"
    prog = {r["id"]: r for r in map(json.loads, (g / "progress.jsonl").read_text(encoding="utf-8").splitlines())}
    dialogs, _ = gc.load_genuine("dd")
    rng = random.Random(42)
    for did, _ in dialogs[:-3]:  # fill drawn by every earlier message that reached seed_from_bits
        for t in prog[did]["turns"]:
            if t.get("bits") is not None and t["bits"] <= ref.cfg.seed_bits:
                rng.getrandbits(ref.cfg.seed_bits - t["bits"]) if t["bits"] < ref.cfg.seed_bits else None
    prompt = new_state("B2").prompt_ids()
    res = []
    for did, utts in dialogs[-3:]:
        recs = []
        for i, text in enumerate(utts[:10]):
            try:
                msg, n_tok = ref.encode_bits(prompt, text)
            except ValueError as e:
                recs.append({"turn": i, "encrypted": False, "error": type(e).__name__})
                continue
            x = ref.decode(prompt, ref.seed_from_bits(msg, n_tok, rng).seed)
            recs.append(gc.turn_record(ref, i, text, x) | {"bits": len(msg)})
        want = prog[did]["turns"]
        keys = ["turn", "encrypted", "text", "ids", "status", "exact", "message_ids", "bits"]
        same = len(recs) == len(want) and all(
            all(a.get(k) == b.get(k) for k in keys) for a, b in zip(recs, want) if b["encrypted"]) and all(
            a["encrypted"] == b["encrypted"] for a, b in zip(recs, want))
        r = {"dialog": did, "turns": len(recs), "encrypted": sum(a["encrypted"] for a in recs), "all": same}
        res.append(r)
        print(json.dumps(r), flush=True)
    return res


def main():
    assert genuine  # same module as the run
    _, tok, ref, new_state = setup("cuda")
    out = OUT / "resume_check"
    out.mkdir(parents=True, exist_ok=True)
    rep = {"decoys": decoy_checks(ref, new_state), "genuine": genuine_checks(ref, new_state)}
    rep["all_match"] = all(r["all"] for r in rep["decoys"] + rep["genuine"])
    (out / "resume_check.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("ALL MATCH" if rep["all_match"] else "MISMATCH", flush=True)


if __name__ == "__main__":
    main()
