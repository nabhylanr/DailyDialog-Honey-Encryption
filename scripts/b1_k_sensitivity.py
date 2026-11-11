"""Baseline B1: sensitivity of A_PPL and A_rank to the ELECTRA top-K (D8), on the calibration's validation dialogs.

Reads the caches of scripts/b1_calibrate_k.py (outputs/b1/k_calibration/k{K}/progress.jsonl and lm_bits.jsonl; no
model is run). Per K: B1_real (correct key) vs wrong key 1, folds grouped by dialog (eval_b1.grouped_oof), AUC with a
95% bootstrap CI (eval_security.distinguish); key guessing S@1 / MRR among the 1 + n_wrong decryptions of each
ciphertext (eval_b1.kg_ranks). A_PPL = gpt2-large log-perplexity (bits * ln 2), A_rank = S4r features.

    python scripts/b1_k_sensitivity.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_security as es
from b1_calibrate_k import read_cache
from eval_b1 import FEATURES, NAMES, fmt, grouped_oof, kg_ranks, kg_summary

ATTACKERS = ["S2", "S4r"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--cal", default="outputs/b1/k_calibration")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    cal = ROOT / a.cal
    meta = json.loads((cal.parent / f"{cal.name}.json").read_text(encoding="utf-8"))
    lm = read_cache(cal / "lm_bits.jsonl")
    out, csv = [], []
    for row in meta["rows"]:
        k = row["k"]
        prog = read_cache(cal / f"k{k}" / "progress.jsonl")
        recs = []
        for did in meta["dialogs"]:
            r = prog[did]
            assert r["candidates"][0]["utterances"] == r["real"], "correct-key candidate != B1_real"
            for c, cand in enumerate(r["candidates"]):
                b = lm[f"real|{did}" if c == 0 else f"{k}|{did}|{c}"]["bits"]
                recs.append({"dialog": did, "cand": c, "logppl": b * math.log(2), "rank_mean": cand["rank_mean"],
                             "logprob_mean": cand["logprob_mean"]})
        cf = pd.DataFrame(recs)
        res = {"k": k, "n_dialogs": len(meta["dialogs"]), "n_cand": int(cf.groupby("dialog").size().iloc[0]),
               "gap": row["gap"], "chosen": k == meta["chosen_k"]}
        for j, att in enumerate(ATTACKERS):
            y, pr, _, pc = grouped_oof(cf, FEATURES[att], a.seed)
            res[att] = es.distinguish(y, pr, np.random.default_rng([a.seed, k, j])) | kg_summary(kg_ranks(cf, pc))
            csv.append({"k": k, "attacker": NAMES[att], "auc": res[att]["auc"], "auc_lo": res[att]["auc_ci"][0],
                        "auc_hi": res[att]["auc_ci"][1], "s1": res[att]["s1"], "mrr": res[att]["mrr"]})
        out.append(res)
        print(f"K = {k}: " + ", ".join(f"{NAMES[x]} AUC {fmt(res[x]['auc'], res[x]['auc_ci'])}" for x in ATTACKERS),
              flush=True)

    n, nc = out[0]["n_dialogs"], out[0]["n_cand"]
    L = ["# B1: sensitivity of A_PPL and A_rank to the ELECTRA top-K (D8)", "",
         f"Same {n} validation dialogs (8 turns, never test) and caches as outputs/b1/k_calibration.md; no model rerun. "
         f"Distinguishing: B1_real (correct key) vs wrong key 1, {n} + {n} dialogs, logistic regression with 5 folds "
         "grouped by dialog (eval_b1.grouped_oof), AUC with 95% bootstrap CI (1000 resamples). Key guessing: rank of "
         f"the correct key among the {nc} decryptions of its own ciphertext (random S@1 = {1 / nc:.3f}). "
         "A_PPL = gpt2-large log-perplexity (S2); A_rank = mean rank and mean log-prob of the decoded general tokens "
         f"in their ELECTRA tables (S4r). n = {n} per class, so this is a sensitivity check, not a final result "
         f"(final runs: K = {meta['chosen_k']}, outputs/b1/summary.md); a bootstrap CI of an AUC of 1.000 collapses "
         "to [1.000, 1.000] because every resample is still perfectly separated.", "",
         "| K | gap (bits/token) | A_PPL AUC | A_PPL S@1 | A_rank AUC | A_rank S@1 |", "|---|---|---|---|---|---|"]
    for r in out:
        mark = " **(chosen)**" if r["chosen"] else ""
        L.append(f"| {r['k']}{mark} | {r['gap']:.3f} | {fmt(r['S2']['auc'], r['S2']['auc_ci'])} | {r['S2']['s1']:.3f} | "
                 f"{fmt(r['S4r']['auc'], r['S4r']['auc_ci'])} | {r['S4r']['s1']:.3f} |")
    (ROOT / "outputs/b1/k_sensitivity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    pd.DataFrame(csv).to_csv(ROOT / "outputs/b1/k_sensitivity.csv", index=False)
    print("wrote outputs/b1/k_sensitivity.md")


if __name__ == "__main__":
    main()
