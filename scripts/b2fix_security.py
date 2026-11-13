"""DailyDialog security evaluation (scripts/eval_security.py, unchanged) with the new B2 decoys, into outputs/b2_fix/security.

    python scripts/b2fix_security.py

The run reproduces outputs/security (all sources, 8 and 10 turns, T = 1, seed 42) with B2 replaced:
- eval_security.RUNS points B2 at outputs/b2_fix/decoys/{dd8,dd10}/decoys.jsonl (A1-A4: the original files of
  outputs/fed_478 and outputs/fed_t10; real dialogs: the same scores_conditional.csv);
- level 0 reads B2 from the new decoy reports;
- features.csv (the script's cache) = the stored A1-A4 rows of outputs/security/features.csv + B2 rows computed here
  with eval_security.compute_features (S1/S2/S4 for the B2 real and decoy dialogs; the B2 real-side S4 depends on
  MessageVocab and is recomputed with the fixed mask). The new B2 real-side S1/S2 are compared with the stored ones.
Then eval_security.main() runs with the default sources, so bootstrap streams and CV folds are those of the original.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

import eval_security as es  # noqa: E402

OUT = "outputs/b2_fix/security"
NEW_B2 = {8: "outputs/b2_fix/decoys/dd8/decoys.jsonl", 10: "outputs/b2_fix/decoys/dd10/decoys.jsonl"}
es.RUNS = {8: ("outputs/fed_478", ["decoys_a.jsonl", "../b2_fix/decoys/dd8/decoys.jsonl"]),
           10: ("outputs/fed_t10", ["decoys_a/decoys.jsonl", "../b2_fix/decoys/dd10/decoys.jsonl"])}
_level0 = es.level0


def level0(turns, sources, decoys=None):
    return _level0(turns, sources, {**(decoys or {}), "B2": NEW_B2[turns]})


es.level0 = level0


def main():
    out = ROOT / OUT
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "features.csv"
    if not cache.exists():
        old = pd.read_csv(ROOT / "outputs/security/features.csv", dtype={"dialog": str})
        sets = {t: es.load_sets(t, ["B2"], None) for t in (8, 10)}
        b2 = es.compute_features(argparse.Namespace(sources=["B2"], temperature={"B2": 1.0}), sets, "cuda")
        key = ["turns", "scheme", "kind", "dialog"]
        o, n = old[(old["scheme"] == "B2") & (old["kind"] == "real")], b2[b2["kind"] == "real"]
        m = o.merge(n, on=key, suffixes=("_old", "_new"))
        chk = {"real_rows_old": len(o), "real_rows_new": len(n), "matched": len(m)}
        for c in es.FEATURES["S1"] + es.FEATURES["S2"] + es.FEATURES["S4"] + ["fallback_tokens"]:
            chk[f"max_abs_diff_{c}"] = float((m[c + "_old"] - m[c + "_new"]).abs().max())
        (out / "real_side_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
        print(json.dumps(chk, indent=1), flush=True)
        parts = []
        for t in (8, 10):
            parts += [old[(old["turns"] == t) & (old["scheme"] != "B2")], b2[b2["turns"] == t]]
        pd.concat(parts, ignore_index=True)[old.columns].to_csv(cache, index=False)
    sys.argv = ["eval_security.py", "--out", OUT]
    es.main()


if __name__ == "__main__":
    main()
