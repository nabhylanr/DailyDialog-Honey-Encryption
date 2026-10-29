"""A4 - A2 per dialog length (8 and 10 turns) for FED and the lexical long-range measures.

Reads the FED runs listed in lexical_longrange.RUNS (scores_conditional.csv, report.json) and
outputs/length_analysis/lexical.csv, and writes outputs/length_analysis/summary.md and a4_minus_a2.png. Differences are
unpaired with a 95% bootstrap CI (5000 resamples, fixed seed). Numbers only; no conclusions.

    python scripts/lexical_longrange.py
    python scripts/length_analysis.py
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lexical_longrange import OUT, ROOT, RUNS, SOURCES, bootstrap_diff

FED = ["turn/relevant", "turn/understandable", "turn/correct", "turn/fluent", "dialog/coherent", "dialog/error recovery",
       "dialog/depth", "dialog/diverse"]
LEXICAL = ["lr_any", "lr_share", "adj"]
PLOT = ["lr_any", "dialog/coherent"]


def main():
    lex = pd.read_csv(OUT / "lexical.csv", dtype={"dialog": str})
    fed, trunc = {}, {}
    for t, (run, _) in RUNS.items():
        fed[t] = pd.read_csv(ROOT / run / "scores_conditional.csv", dtype={"dialog": str})
        trunc[t] = json.loads((ROOT / run / "report.json").read_text(encoding="utf-8"))["truncated_contexts_pct"]

    rng = np.random.default_rng(42)
    res = {}  # (metric, turns) -> (mean A2, mean A4, diff, ci)
    for t in RUNS:
        for m in FED + LEXICAL:
            g = fed[t] if m in FED else lex[lex["turns"] == t]
            a2, a4 = g.loc[g["source"] == "A2", m], g.loc[g["source"] == "A4", m]
            res[m, t] = (a2.mean(), a4.mean(), *bootstrap_diff(a4, a2, rng))

    lens = list(RUNS)
    L = ["# A4 - A2 by dialog length", "",
         "FED: conditional score (DialoGPT-large), higher is better. Lexical measures: scripts/lexical_longrange.py.",
         "Cells: A4 - A2, unpaired, with 95% bootstrap CI (5000 resamples).", "",
         "Absolute FED scores depend on dialog length and must not be compared across lengths; only the differences "
         "between sources at the same length can.", "",
         "## Conversations per source", "",
         "| Turns | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for t in lens:
        n = fed[t].groupby("source").size()
        L.append(f"| {t} | " + " | ".join(str(n.get(s, 0)) for s in SOURCES) + " |")
    L += ["", "FED contexts cut to fit 1024 tokens (%):", "",
          "| Turns | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for t in lens:
        L.append(f"| {t} | " + " | ".join(f"{trunc[t].get(s, float('nan')):.1f}" for s in SOURCES) + " |")
    L += ["", "## A4 - A2", "", "| Metric | " + " | ".join(f"{t} turns" for t in lens) + " |", "|---|" + "---|" * len(lens)]
    for m in FED + LEXICAL:
        L.append(f"| {m} | " + " | ".join(
            f"{res[m, t][2]:+.3f} [{res[m, t][3][0]:+.3f}, {res[m, t][3][1]:+.3f}]" for t in lens) + " |")
    L += ["", "## Means (A2 / A4)", "", "| Metric | " + " | ".join(f"{t} turns" for t in lens) + " |",
          "|---|" + "---|" * len(lens)]
    for m in FED + LEXICAL:
        L.append(f"| {m} | " + " | ".join(f"{res[m, t][0]:.3f} / {res[m, t][1]:.3f}" for t in lens) + " |")
    L += ["", "![A4 - A2 by dialog length](a4_minus_a2.png)", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")

    fig, axes = plt.subplots(1, len(PLOT), figsize=(4.2 * len(PLOT), 3.4))
    for ax, m in zip(axes, PLOT):
        d = np.array([res[m, t][2] for t in lens])
        lo, hi = np.array([res[m, t][3][0] for t in lens]), np.array([res[m, t][3][1] for t in lens])
        ax.errorbar(lens, d, yerr=[d - lo, hi - d], fmt="o-", capsize=4, color="#2a6f97")
        ax.axhline(0, color="#888", lw=0.8, ls="--")
        ax.set(xticks=lens, xlabel="dialog length (turns)", ylabel="A4 - A2", title=m)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A4 - A2 with 95% bootstrap CI", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "a4_minus_a2.png", dpi=150)
    print(f"wrote {OUT / 'summary.md'} and a4_minus_a2.png")


if __name__ == "__main__":
    main()
