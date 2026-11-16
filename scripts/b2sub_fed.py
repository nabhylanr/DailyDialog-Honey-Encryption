"""FED of B2 on the encryptable subset: eval_fed.summarize() (unchanged) on the stored per-dialogue scores.

    python scripts/b2sub_fed.py

Input: outputs/b2_fix/fed{8,10}/scores_conditional.csv (B2 decoys of the fix + real side reused from fed_478 / fed_t10).
Rows kept: subset genuine dialogues; B2 decoys at the same positions (primary) or all (sensitivity). Source order and
rng = those of the original run (report.json scores keys; numpy default_rng(42), conditional scored first).
Writes outputs/b2_subset/fed/fed.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import b2sub_common as C  # noqa: E402
from eval_fed import summarize  # noqa: E402

RUNS = {8: ("dd8", ROOT / "outputs/b2_fix/fed8"), 10: ("dd10", ROOT / "outputs/b2_fix/fed10")}
PAPER = ["turn/relevant", "turn/understandable", "turn/correct", "turn/fluent", "dialog/coherent", "dialog/error recovery",
         "dialog/depth", "dialog/diverse"]


def main():
    out = C.OUT / "fed"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for t, (setting, d) in RUNS.items():
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        sources = list(rep["scores"]["conditional"])
        assert rep["config"]["seed"] == C.SEED
        df = pd.read_csv(d / "scores_conditional.csv", dtype={"dialog": str})
        ids = C.subset_ids(setting)
        real = df[df["source"] == "real"]
        K = [k for k, i in enumerate(real["dialog"]) if i in ids]
        dec = df[df["source"] == "B2"]
        assert all(int(x) == k for k, x in enumerate(dec["dialog"]))
        # the stored run reproduces with the full rows (check)
        full = summarize(df, sources, np.random.default_rng(C.SEED))
        st = rep["scores"]["conditional"]["B2"]["metrics"]
        repro = max(max(abs(full["B2"]["metrics"][m]["minus_real"] - st[m]["minus_real"]),
                        *(abs(x - y) for x, y in zip(full["B2"]["metrics"][m]["minus_real_ci95"], st[m]["minus_real_ci95"])))
                    for m in PAPER)  # max abs difference (scores re-read from CSV: float rounding only)
        res[t] = {"n_real_all": len(real), "n_subset": len(K), "reproduces_stored": repro,
                  "old": {m: rep["scores"]["conditional"]["B2"]["metrics"][m] for m in PAPER}}
        for mode in ("primary", "sensitivity"):
            keep_dec = dec["dialog"].astype(int).isin(K) if mode == "primary" else pd.Series(True, index=dec.index)
            sub = pd.concat([real[real["dialog"].isin(ids)], dec[keep_dec]])
            s = summarize(sub, sources, np.random.default_rng(C.SEED))
            res[t][mode] = {"n_real": int((sub["source"] == "real").sum()), "n_decoy": int((sub["source"] == "B2").sum()),
                            "metrics": {m: s["B2"]["metrics"][m] for m in PAPER}}
    (out / "fed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({t: {k: v for k, v in r.items() if k in ("n_subset", "reproduces_stored")} for t, r in res.items()}))


if __name__ == "__main__":
    main()
