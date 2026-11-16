"""DailyDialog security evaluation of B2 on the encryptable subset (scripts/eval_security.py main(), unchanged).

    python scripts/b2sub_security.py primary       # subset genuine + B2 decoys at the same positions
    python scripts/b2sub_security.py sensitivity   # subset genuine + all saved B2 decoys

As scripts/b2fix_security.py (RUNS, level0 -> outputs/b2_fix/decoys), with the feature cache = the stored
outputs/b2_fix/security/features.csv whose B2 rows are restricted to the subset (A1-A4 rows untouched), and
eval_security.divergence restricted the same way for B2 (b2sub_common.DivergenceFilter). All sources run in the original
order with seed 42. Sensitivity run also writes kg_subset.json: key guessing of the subset genuine dialogues against
the original 99-decoy pool (seed 42 + original index), scores of the sensitivity fit.
Writes outputs/b2_subset/security/<mode>/.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

import b2sub_common as C  # noqa: E402
import eval_security as es  # noqa: E402

NEW_B2 = {8: "outputs/b2_fix/decoys/dd8/decoys.jsonl", 10: "outputs/b2_fix/decoys/dd10/decoys.jsonl"}
SETTING = {8: "dd8", 10: "dd10"}


def main():
    mode = sys.argv[1]
    assert mode in ("primary", "sensitivity")
    out = C.OUT / "security" / mode
    out.mkdir(parents=True, exist_ok=True)
    ids = {t: C.subset_ids(SETTING[t]) for t in (8, 10)}
    old = pd.read_csv(ROOT / "outputs/b2_fix/security/features.csv", dtype={"dialog": str})
    feats, K = C.replace_b2(old, (8, 10), ids, mode)
    cache = out / "features.csv"
    if not cache.exists():
        feats.to_csv(cache, index=False)
    (out / "subset.json").write_text(json.dumps({t: {"n_subset": len(ids[t]), "positions": K[t]} for t in K}), encoding="utf-8")

    es.RUNS = {8: ("outputs/fed_478", ["decoys_a.jsonl", "../b2_fix/decoys/dd8/decoys.jsonl"]),
               10: ("outputs/fed_t10", ["decoys_a/decoys.jsonl", "../b2_fix/decoys/dd10/decoys.jsonl"])}
    _level0 = es.level0
    es.level0 = lambda turns, sources, decoys=None: _level0(turns, sources, {**(decoys or {}), "B2": NEW_B2[turns]})
    div = C.DivergenceFilter(es, mode)
    _load = es.load_sets

    def load_sets(turns, sources, limit, decoys=None):
        s = _load(turns, sources, limit, decoys)
        real_b2 = old[(old["turns"] == turns) & (old["scheme"] == "B2") & (old["kind"] == "real")]["dialog"].tolist()
        assert [i for i, _ in s["real"]] == real_b2, "real order must equal the stored feature order"
        div.register(s["B2"], ids[turns], K[turns])
        return s

    es.load_sets, es.divergence = load_sets, div
    try:
        sys.argv = ["eval_security.py", "--out", str(out.relative_to(ROOT))]
        es.main()
    finally:
        es.load_sets, es.divergence, es.level0 = _load, div.orig, _level0

    if mode == "sensitivity":
        sc = pd.read_csv(out / "scores.csv", dtype={"dialog": str})
        kg = {t: C.kg_subset(es, sc, t, "B2", K[t]) for t in (8, 10)}
        (out / "kg_subset.json").write_text(json.dumps(kg, indent=1), encoding="utf-8")
        print(json.dumps(kg, indent=1))


if __name__ == "__main__":
    main()
