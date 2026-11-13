"""CORD-19 evaluation (scripts/cord19_eval.py, unchanged) with the new B2 decoys, into outputs/b2_fix/cord19/.

    python scripts/b2fix_cord19_b2.py capacity validation && python scripts/b2fix_cord19_b2.py capacity test
    python scripts/b2fix_cord19_b2.py recovery
    python scripts/b2fix_cord19_eval.py

Redirected (module globals only): cord19_eval.decoy_dir (B2 -> outputs/b2_fix/decoys/cord19_{seq,single}/B2),
cord19_eval.OUT (-> outputs/b2_fix/cord19/eval), cord19_eval.OUT_DIR (-> outputs/b2_fix/cord19, which holds the new B2
capacity and recovery reports and copies of the unchanged inputs: A1/A2/A4 recovery reports, data_report.json,
seed_bits.json), and the encodable set of the sensitivity row (new capacity/b2_test.csv).
Caches written before cord19_eval.main(): part1.csv = stored rows with the B2 row recomputed (cord19_eval.kl_both,
nll_per_message, ppl_stats); features.csv = stored A rows + B2 rows from eval_security.compute_features (real-side B2
S4 recomputed with the fixed mask; real-side S1/S2 compared with the stored ones). main() then runs every source in the
original order, so bootstrap streams and CV folds are those of the original run.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import cord19_eval as ce  # noqa: E402
import eval_security as es  # noqa: E402
import sft  # noqa: E402
from cord19 import use_cord19  # noqa: E402
from lexical_longrange import tokens  # noqa: E402

OLD = ROOT / "outputs" / "cord19"
NEW = ROOT / "outputs" / "b2_fix" / "cord19"
DEC = ROOT / "outputs" / "b2_fix" / "decoys"



def decoy_dir(setting, s):
    if s == "B2":
        return DEC / ("cord19_seq" if setting == ce.SEQ else "cord19_single") / "B2"
    return OLD / ("decoys" if setting == ce.SEQ else "decoys_single") / s  # original A decoys (ce.OUT_DIR is patched)


def encodable_single():
    b2 = pd.read_csv(NEW / "capacity" / "b2_test.csv")
    return {f"{d}|{t}" for d, t, s in zip(b2["dialog"], b2["turn"], b2["status"]) if s == "ok"}


def prepare():
    for f in ("data_report.json", "seed_bits.json"):
        if not (NEW / f).exists():
            shutil.copy(OLD / f, NEW / f)
    for s in ("A1", "A2", "A4"):
        (NEW / "recovery" / s).mkdir(parents=True, exist_ok=True)
        if not (NEW / "recovery" / s / "report.json").exists():
            shutil.copy(OLD / "recovery" / s / "report.json", NEW / "recovery" / s / "report.json")
    for f in ("capacity/b2.json", "capacity/b2_test.json", "capacity/b2_test.csv", "recovery/B2/report.json"):
        if not (NEW / f).exists():
            sys.exit(f"missing {NEW / f}: run scripts/b2fix_cord19_b2.py first")
    out = NEW / "eval"
    out.mkdir(parents=True, exist_ok=True)
    sets = ce.load_sets()
    if not (out / "part1.csv").exists():
        p1 = pd.read_csv(OLD / "eval" / "part1.csv", index_col="source")
        msgs = [u for _, us in sets[ce.SEQ]["B2"] for u in us]
        ref = pd.Series([w for d in sft.load_dialogs("train") for u in d["utterances"] for w in tokens(u)]).value_counts()
        row = {"messages": len(msgs), **ce.kl_both(msgs, ref)}
        for name, label in (("gpt2-medium", "medium"), ("gpt2-large", "large")):
            tok = AutoTokenizer.from_pretrained(name)
            lm = AutoModelForCausalLM.from_pretrained(name).to("cuda").eval()
            row |= {f"{label}_{m}": x for m, x in ce.ppl_stats(ce.nll_per_message(lm, tok, msgs, "cuda")).items()}
            del lm
            torch.cuda.empty_cache()
        for k, v in row.items():
            p1.loc["B2", k] = v
        p1.to_csv(out / "part1.csv")
        print("part1 B2 done", flush=True)
    if not (out / "features.csv").exists():
        old = pd.read_csv(OLD / "eval" / "features.csv", dtype={"dialog": str})
        parts, news = [], []
        order = list(dict.fromkeys(old["turns"].tolist()))  # settings in the cached order
        for t in order:
            new = es.compute_features(argparse.Namespace(sources=["B2"], temperature={"B2": 1.0}),
                                      {t: {"real": sets[t]["real"], "B2": sets[t]["B2"]}}, "cuda")
            news.append(new)
            parts += [old[(old["turns"] == t) & (old["scheme"] != "B2")], new]
        b2 = pd.concat(news, ignore_index=True)
        key = ["turns", "scheme", "kind", "dialog"]
        o, n = old[(old["scheme"] == "B2") & (old["kind"] == "real")], b2[b2["kind"] == "real"]
        m = o.merge(n, on=key, suffixes=("_old", "_new"))
        chk = {"real_rows_old": len(o), "real_rows_new": len(n), "matched": len(m)}
        for c in es.FEATURES["S1"] + es.FEATURES["S2"] + es.FEATURES["S4"] + ["fallback_tokens"]:
            chk[f"max_abs_diff_{c}"] = float((m[c + "_old"] - m[c + "_new"]).abs().max())
        (out / "real_side_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
        print(json.dumps(chk, indent=1), flush=True)
        pd.concat(parts, ignore_index=True)[old.columns].to_csv(out / "features.csv", index=False)


def main():
    NEW.mkdir(parents=True, exist_ok=True)
    use_cord19()
    ce.decoy_dir, ce.encodable_single = decoy_dir, encodable_single
    ce.OUT, ce.OUT_DIR = NEW / "eval", NEW
    prepare()
    sys.argv = ["cord19_eval.py"]
    ce.main()


if __name__ == "__main__":
    main()
