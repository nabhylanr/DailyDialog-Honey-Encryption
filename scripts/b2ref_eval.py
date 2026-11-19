"""B2-ref evaluation (after scripts/b2ref_lanes.sh l1, l2, l3), into outputs/b2_ref/eval/.

    python scripts/b2ref_eval.py features    # B2-ref decoy features (eval_security.compute_features; GPU)
    python scripts/b2ref_eval.py security    # control (B2-fix inputs) + full (B2-ref in B2's slot), eval_security.main()
    python scripts/b2ref_eval.py subset      # "both encrypt" subset, B2 and B2-ref, primary + sensitivity
    python scripts/b2ref_eval.py fed         # FED subset rows (eval_fed.summarize)

features: compute_features for source "B2" (SCHEMES["B2"] = gpt2-medium, no context; S4 = DTE bits under gpt2-medium
WITHOUT the SAAC truncation, for B2 and B2-ref alike) on the stored real dialogs + the B2-ref decoys; the recomputed real
rows are compared with the stored B2-fix real rows; cache = stored outputs/b2_fix/security/features.csv with only the
B2 decoy rows replaced by the B2-ref decoy rows (same n, so CV folds and every bootstrap stream equal the B2-fix run).
security: eval_security.main() unchanged, RUNS / level0 pointing B2 at the decoy set of the run:
  control = B2-fix features and decoys (must reproduce outputs/b2_fix/security), full = B2-ref.
subset: genuine dialogs fully encrypted by B2 (genuine_flags.csv) and fully encrypted + exactly recovered by B2-ref
(outputs/b2_ref/l3/genuine/messages.csv); b2sub_common.replace_b2 / DivergenceFilter / kg_subset as in outputs/b2_subset.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import b2sub_common as C  # noqa: E402
import eval_security as es  # noqa: E402

O = ROOT / "outputs" / "b2_ref"
E = O / "eval"
FIX_FEATS = ROOT / "outputs/b2_fix/security/features.csv"
DECOYS = {"B2": {8: "outputs/b2_fix/decoys/dd8/decoys.jsonl", 10: "outputs/b2_fix/decoys/dd10/decoys.jsonl"},
          "B2REF": {8: "outputs/b2_ref/l1/decoys/dd8/decoys.jsonl", 10: "outputs/b2_ref/l2/decoys/dd10/decoys.jsonl"}}
SETTING = {8: "dd8", 10: "dd10"}
FEAT_COLS = None


def patch(scheme):
    """eval_security globals for one B2 decoy set; returns a restore function."""
    saved = (es.RUNS, es.level0, es.load_sets, es.divergence)
    d = DECOYS[scheme]
    es.RUNS = {8: ("outputs/fed_478", ["decoys_a.jsonl", "../" + d[8].split("outputs/")[1]]),
               10: ("outputs/fed_t10", ["decoys_a/decoys.jsonl", "../" + d[10].split("outputs/")[1]])}
    lv = saved[1]
    es.level0 = lambda turns, sources, decoys=None: lv(turns, sources, {**(decoys or {}), "B2": d[turns]})

    def restore():
        es.RUNS, es.level0, es.load_sets, es.divergence = saved
    return restore


def features():
    E.mkdir(parents=True, exist_ok=True)
    restore = patch("B2REF")
    try:
        sets = {t: es.load_sets(t, ["B2"], None) for t in (8, 10)}
    finally:
        restore()
    for t in (8, 10):
        assert len(sets[t]["B2"]) == len(sets[t]["real"])
    new = es.compute_features(argparse.Namespace(sources=["B2"], temperature={"B2": 1.0}), sets, "cuda")
    old = pd.read_csv(FIX_FEATS, dtype={"dialog": str})
    key = ["turns", "scheme", "kind", "dialog"]
    o, n = old[(old["scheme"] == "B2") & (old["kind"] == "real")], new[new["kind"] == "real"]
    m = o.merge(n, on=key, suffixes=("_old", "_new"))
    chk = {"real_rows_old": len(o), "real_rows_new": len(n), "matched": len(m),
           **{f"max_abs_diff_{c}": float((m[c + "_old"] - m[c + "_new"]).abs().max())
              for c in es.FEATURES["S1"] + es.FEATURES["S2"] + es.FEATURES["S4"] + ["fallback_tokens"]}}
    (E / "real_side_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print(json.dumps(chk, indent=1), flush=True)
    new[new["kind"] == "decoy"].to_csv(E / "b2ref_decoy_features.csv", index=False)
    parts = []
    for t in dict.fromkeys(old["turns"].tolist()):
        for s in dict.fromkeys(old.loc[old["turns"] == t, "scheme"]):
            g = old[(old["turns"] == t) & (old["scheme"] == s)]
            if s == "B2":
                g = pd.concat([g[g["kind"] == "real"], new[(new["turns"] == t) & (new["kind"] == "decoy")]])
            parts.append(g)
    feats = pd.concat(parts, ignore_index=True)[old.columns]
    assert len(feats) == len(old)
    feats.to_csv(E / "features_b2ref.csv", index=False)


def run_main(scheme, feats, out, ids=None, K=None, mode=None):
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "features.csv").exists():
        feats.to_csv(out / "features.csv", index=False)
    restore = patch(scheme)
    if ids is not None:
        div = C.DivergenceFilter(es, mode)
        _load = es.load_sets

        def load_sets(turns, sources, limit, decoys=None):
            s = _load(turns, sources, limit, decoys)
            div.register(s["B2"], ids[turns], K[turns])
            return s
        es.load_sets, es.divergence = load_sets, div
    try:
        sys.argv = ["eval_security.py", "--out", str(out.relative_to(ROOT))]
        es.main()
    finally:
        restore()


def security():
    old = pd.read_csv(FIX_FEATS, dtype={"dialog": str})
    run_main("B2", old, E / "security_control")
    run_main("B2REF", pd.read_csv(E / "features_b2ref.csv", dtype={"dialog": str}), E / "security_full")


def both_ids():
    m = pd.read_csv(O / "l3" / "genuine" / "messages.csv", dtype={"dialogue": str}, low_memory=False)
    ok = (m["encrypted_ok"].astype(str).eq("True") & m["exact_recovery"].astype(str).eq("True")).groupby(
        [m["setting"], m["dialogue"]]).all()
    out = {}
    for t in (8, 10):
        ref = set(ok.loc[SETTING[t]][ok.loc[SETTING[t]]].index)
        out[t] = C.subset_ids(SETTING[t]) & ref
    return out


def subset():
    ids = both_ids()
    srcs = {"B2": pd.read_csv(FIX_FEATS, dtype={"dialog": str}),
            "B2REF": pd.read_csv(E / "features_b2ref.csv", dtype={"dialog": str})}
    kg = {}
    for scheme, base in srcs.items():
        for mode in ("primary", "sensitivity"):
            feats, K = C.replace_b2(base, (8, 10), ids, mode)
            out = E / f"subset_{scheme.lower()}_{mode}"
            run_main(scheme, feats, out, ids, K, mode)
            (out / "subset.json").write_text(json.dumps({t: {"n_subset": len(ids[t]), "positions": K[t]} for t in K}),
                                             encoding="utf-8")
            if mode == "sensitivity":
                sc = pd.read_csv(out / "scores.csv", dtype={"dialog": str})
                kg[scheme] = {t: {a: {k: v for k, v in r.items() if k != "ranks"} | {"ranks": r["ranks"].tolist()}
                                  for a, r in C.kg_subset(es, sc, t, "B2", K[t], with_ranks=True).items()} for t in (8, 10)}
    (E / "subset_kg.json").write_text(json.dumps(kg), encoding="utf-8")


def fed():
    from eval_fed import summarize
    ids = both_ids()
    runs = {"B2": {8: ROOT / "outputs/b2_fix/fed8", 10: ROOT / "outputs/b2_fix/fed10"},
            "B2REF": {8: O / "l1" / "fed8", 10: O / "l2" / "fed10"}}
    res = {}
    for scheme, d in runs.items():
        for t in (8, 10):
            df = pd.read_csv(d[t] / "scores_conditional.csv", dtype={"dialog": str})
            rep = json.loads((d[t] / "report.json").read_text(encoding="utf-8"))
            sources = list(rep["scores"]["conditional"])
            real, dec = df[df["source"] == "real"], df[df["source"] == "B2"]
            K = [k for k, i in enumerate(real["dialog"]) if i in ids[t]]
            assert all(int(x) == k for k, x in enumerate(dec["dialog"]))
            sub = pd.concat([real[real["dialog"].isin(ids[t])], dec[dec["dialog"].astype(int).isin(K)]])
            s = summarize(sub, sources, np.random.default_rng(42))
            res[f"{scheme}|{t}"] = {"full": rep["scores"]["conditional"]["B2"]["metrics"],
                                    "full_n": rep["scores"]["conditional"]["B2"]["n"],
                                    "subset": s["B2"]["metrics"], "subset_n": int((sub["source"] == "real").sum())}
    (E / "fed.json").write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    {"features": features, "security": security, "subset": subset, "fed": fed}[sys.argv[1]]()
