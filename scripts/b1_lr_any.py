"""Baseline B1: lr_any (lexical_longrange.measures) of original real, A4, B2, B1 and B1_real at 8 and 10 turns.

real/A4/B2 per-dialog values from outputs/temperature/length_analysis/lexical.csv (A4 at T*), B1/B1_real from
outputs/b1[/t10]/lexical.csv (eval_b1.py). Means with 95% bootstrap CIs; A4 - real and B1 - B1_real as unpaired
differences (lexical_longrange.bootstrap_diff, 5000 resamples). No model is run.

    python scripts/b1_lr_any.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_b1 import B1_DIRS, COMPARE_LEX, fmt, fmtd
from lexical_longrange import bootstrap_diff

SOURCES = ["real", "A4", "B2", "B1_real", "B1"]


def mean_ci(x, rng, n=5000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    cmp_lex = pd.read_csv(ROOT / COMPARE_LEX)
    rng = np.random.default_rng(42)
    L = ["# B1: lr_any check", "",
         "lr_any (lexical_longrange.py): share of turns i ≥ 4 with a content word absent from turns i−1 and i−2 but "
         "present in some turn ≤ i−3. real / A4 (T*) / B2: outputs/temperature/length_analysis/lexical.csv; B1_real / "
         "B1: outputs/b1[/t10]/lexical.csv. Cells: mean [95% bootstrap CI]; differences unpaired, 5000 resamples.", "",
         "| Turns | n | " + " | ".join(SOURCES) + " | A4 − real | B1 − B1_real |",
         "|---|---|" + "---|" * (len(SOURCES) + 2)]
    verdicts = []
    for t in (8, 10):
        b1 = pd.read_csv(ROOT / "outputs/b1" / B1_DIRS[t] / "lexical.csv")
        x = {s: cmp_lex.loc[(cmp_lex["turns"] == t) & (cmp_lex["source"] == s), "lr_any"] for s in SOURCES[:3]}
        x |= {s: b1.loc[b1["source"] == s, "lr_any"] for s in SOURCES[3:]}
        ns = {len(v) for v in x.values()}
        assert len(ns) == 1, f"{t} turns: unequal n {ns}"
        d_a4, ci_a4 = bootstrap_diff(x["A4"], x["real"], rng)
        d_b1, ci_b1 = bootstrap_diff(x["B1"], x["B1_real"], rng)
        L.append(f"| {t} | {ns.pop()} | " + " | ".join(fmt(*mean_ci(x[s], rng)) for s in SOURCES)
                 + f" | {fmtd(d_a4, ci_a4)} | {fmtd(d_b1, ci_b1)} |")
        exceeds = "exceeds" if ci_a4[0] > 0 else ("is below" if ci_a4[1] < 0 else "does not differ significantly from")
        verdicts.append(f"- {t} turns: A4 {exceeds} original real (A4 − real = {fmtd(d_a4, ci_a4)}).")
    L += ["", "**Does A4 exceed original real?**", "", *verdicts, "",
          "B1's lr_any is not comparable to the other schemes: wrong-key decoys keep the same keyword set across the "
          "whole conversation (one context ID per conversation, A3), so the keywords recur turn to turn by "
          "construction and inflate lr_any above its own real dialog (B1_real), which equals original real here.", ""]
    (ROOT / "outputs/b1/lr_any_check.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
