"""CORD-19 evaluation of B2 on the encryptable subset (scripts/cord19_eval.py main(), unchanged).

    python scripts/b2sub_cord19.py primary       # subset genuine + B2 decoys at the same positions
    python scripts/b2sub_cord19.py sensitivity   # subset genuine + all saved B2 decoys

Redirected as in scripts/b2fix_cord19_eval.py (decoy_dir: A1/A2/A4 from outputs/cord19, B2 from outputs/b2_fix/decoys;
encodable_single from outputs/b2_fix/cord19/capacity/b2_test.csv), with OUT / OUT_DIR = outputs/b2_subset/cord19/<mode>
holding copies of the inputs (seed_bits, data_report, recovery and capacity reports, part1.csv), so no existing summary is
written. Feature cache = outputs/b2_fix/cord19/eval/features.csv with the B2 rows of both settings restricted to the
subset (55 sequences, 699 sentences); eval_security.divergence restricted the same way for B2. All sources in the
original order, seed 42. The "B2 (encodable real)" row of cord19_eval is computed as before and is not used.
Sensitivity also writes kg_subset.json (original 99-decoy pool per genuine item, seed 42 + original index).
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

import b2sub_common as C  # noqa: E402
import cord19_eval as ce  # noqa: E402
import eval_security as es  # noqa: E402
from cord19 import use_cord19  # noqa: E402

OLD = ROOT / "outputs" / "cord19"
FIX = ROOT / "outputs" / "b2_fix" / "cord19"
DEC = ROOT / "outputs" / "b2_fix" / "decoys"
SETTING = {ce.SEQ: "seq8", ce.SINGLE: "single"}


def decoy_dir(setting, s):
    if s == "B2":
        return DEC / ("cord19_seq" if setting == ce.SEQ else "cord19_single") / "B2"
    return OLD / ("decoys" if setting == ce.SEQ else "decoys_single") / s


def encodable_single():
    b2 = pd.read_csv(FIX / "capacity" / "b2_test.csv")
    return {f"{d}|{t}" for d, t, s in zip(b2["dialog"], b2["turn"], b2["status"]) if s == "ok"}


def copy_inputs(new):
    files = {"data_report.json": FIX / "data_report.json", "seed_bits.json": FIX / "seed_bits.json",
             "capacity/b2.json": FIX / "capacity/b2.json", "capacity/b2_test.json": FIX / "capacity/b2_test.json",
             "capacity/b2_test.csv": FIX / "capacity/b2_test.csv", "recovery/B2/report.json": FIX / "recovery/B2/report.json",
             "eval/part1.csv": FIX / "eval/part1.csv",
             **{f"recovery/{s}/report.json": OLD / f"recovery/{s}/report.json" for s in ("A1", "A2", "A4")}}
    for dst, src in files.items():
        (new / dst).parent.mkdir(parents=True, exist_ok=True)
        if not (new / dst).exists():
            shutil.copy(src, new / dst)


def main():
    mode = sys.argv[1]
    assert mode in ("primary", "sensitivity")
    new = C.OUT / "cord19" / mode
    copy_inputs(new)
    ids = {t: C.subset_ids(SETTING[t]) for t in (ce.SEQ, ce.SINGLE)}
    old = pd.read_csv(FIX / "eval" / "features.csv", dtype={"dialog": str})
    feats, K = C.replace_b2(old, (ce.SEQ, ce.SINGLE), ids, mode)
    if not (new / "eval" / "features.csv").exists():
        feats.to_csv(new / "eval" / "features.csv", index=False)
    (new / "subset.json").write_text(json.dumps({SETTING[t]: {"n_subset": len(ids[t]), "positions": K[t]} for t in K}),
                                     encoding="utf-8")

    use_cord19()
    div = C.DivergenceFilter(es, mode)
    _load = ce.load_sets

    def load_sets(limit=None):
        sets = _load(limit)
        for t in (ce.SEQ, ce.SINGLE):
            real_b2 = old[(old["turns"] == t) & (old["scheme"] == "B2") & (old["kind"] == "real")]["dialog"].tolist()
            assert [i for i, _ in sets[t]["real"]] == real_b2, "real order must equal the stored feature order"
            div.register(sets[t]["B2"], ids[t], K[t])
        return sets

    saved = (ce.decoy_dir, ce.encodable_single, ce.OUT, ce.OUT_DIR, ce.load_sets, es.divergence)
    ce.decoy_dir, ce.encodable_single, ce.load_sets, es.divergence = decoy_dir, encodable_single, load_sets, div
    ce.OUT, ce.OUT_DIR = new / "eval", new
    try:
        sys.argv = ["cord19_eval.py"]
        ce.main()
    finally:
        ce.decoy_dir, ce.encodable_single, ce.OUT, ce.OUT_DIR, ce.load_sets, es.divergence = saved

    if mode == "sensitivity":
        sc = pd.read_csv(new / "eval" / "scores.csv", dtype={"dialog": str})
        kg = {SETTING[t]: C.kg_subset(es, sc, t, "B2", K[t]) for t in (ce.SEQ, ce.SINGLE)}
        (new / "kg_subset.json").write_text(json.dumps(kg, indent=1), encoding="utf-8")
        print(json.dumps(kg, indent=1))


if __name__ == "__main__":
    main()
