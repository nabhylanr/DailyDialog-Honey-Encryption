"""A4 - A2 per dialog length (8 and 10 turns) for FED and the lexical long-range measures.

Reads the FED runs listed in lexical_longrange.RUNS (scores_conditional.csv, report.json) and
outputs/length_analysis/lexical.csv, and writes outputs/length_analysis/summary.md and a4_minus_a2.png. Differences are
unpaired with a 95% bootstrap CI (5000 resamples, fixed seed). Numbers only; no conclusions.

With --fed, --out and --auc the same for other runs (the DTE temperature T*): lexical.csv is read from --out, and the
A4 - A2 AUC rows of S1/S2/S4 come from the scheme_diffs.csv files of scripts/temperature_compare.py (2000 bootstrap
draws, real dialogs paired, decoys resampled separately); --plot picks the two panels.

    python scripts/lexical_longrange.py
    python scripts/length_analysis.py
    python scripts/length_analysis.py --fed 8=outputs/temperature/fed 10=outputs/temperature/t10/fed \
        --auc 8=outputs/temperature/scheme_diffs.csv 10=outputs/temperature/t10/scheme_diffs.csv \
        --plot lr_any "AUC S2" --out outputs/temperature/length_analysis --title "at T*"
"""
import argparse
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
ATTACKERS = ["S1", "S2", "S4"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fed", nargs="+", default=None, metavar="TURNS=RUN", help="FED runs instead of lexical_longrange.RUNS")
    p.add_argument("--auc", nargs="+", default=None, metavar="TURNS=CSV", help="scheme_diffs.csv per length")
    p.add_argument("--plot", nargs=2, default=PLOT)
    p.add_argument("--out", default=None)
    p.add_argument("--title", default="", help="appended to the heading and the plot title")
    a = p.parse_args()
    out = ROOT / a.out if a.out else OUT
    runs = {int(t): r for t, r in (x.split("=") for x in a.fed)} if a.fed else {t: r for t, (r, _) in RUNS.items()}
    aucs = {int(t): pd.read_csv(ROOT / c) for t, c in (x.split("=") for x in a.auc)} if a.auc else {}
    lex = pd.read_csv(out / "lexical.csv", dtype={"dialog": str})
    fed, trunc = {}, {}
    for t, run in runs.items():
        fed[t] = pd.read_csv(ROOT / run / "scores_conditional.csv", dtype={"dialog": str})
        trunc[t] = json.loads((ROOT / run / "report.json").read_text(encoding="utf-8"))["truncated_contexts_pct"]

    rng = np.random.default_rng(42)
    res = {}  # (metric, turns) -> (mean A2, mean A4, diff, ci)
    for t in runs:
        for m in FED + LEXICAL:
            g = fed[t] if m in FED else lex[lex["turns"] == t]
            a2, a4 = g.loc[g["source"] == "A2", m], g.loc[g["source"] == "A4", m]
            res[m, t] = (a2.mean(), a4.mean(), *bootstrap_diff(a4, a2, rng))
    auc_rows = [f"AUC {x}" for x in ATTACKERS] if aucs else []
    for t, d in aucs.items():
        d = d[d["contrast"] == "A4 - A2"].set_index("attacker")
        for x in ATTACKERS:
            res[f"AUC {x}", t] = (None, None, d.loc[x, "auc_diff"], [d.loc[x, "lo"], d.loc[x, "hi"]])

    lens = list(runs)
    L = ["# A4 - A2 by dialog length" + (f" {a.title}" if a.title else ""), "",
         "FED: conditional score (DialoGPT-large), higher is better. Lexical measures: scripts/lexical_longrange.py.",
         "Cells: A4 - A2, unpaired, with 95% bootstrap CI (5000 resamples).", "",
         "Absolute FED scores depend on dialog length and must not be compared across lengths; only the differences "
         "between sources at the same length can.", ""]
    if aucs:
        L += ["FED runs: " + ", ".join(f"{t} turns {r}" for t, r in runs.items()) + ". AUC rows: A4 - A2 of the "
              "out-of-fold distinguishing AUC (decoy vs real), from " + ", ".join(f"{t} turns {c}" for t, c in (
                  x.split("=") for x in a.auc)) + " (2000 bootstrap draws, real dialogs paired, decoys resampled "
              "separately).", ""]
    L += ["## Conversations per source", "",
          "| Turns | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for t in lens:
        n = fed[t].groupby("source").size()
        L.append(f"| {t} | " + " | ".join(str(n.get(s, 0)) for s in SOURCES) + " |")
    if aucs:
        L += ["", "Lexical dialogs per source:", "", "| Turns | " + " | ".join(SOURCES) + " |",
              "|---|" + "---|" * len(SOURCES)]
        for t in lens:
            n = lex[lex["turns"] == t].groupby("source").size()
            L.append(f"| {t} | " + " | ".join(str(n.get(s, 0)) for s in SOURCES) + " |")
    L += ["", "FED contexts cut to fit 1024 tokens (%):", "",
          "| Turns | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for t in lens:
        L.append(f"| {t} | " + " | ".join(f"{trunc[t].get(s, float('nan')):.1f}" for s in SOURCES) + " |")
    L += ["", "## A4 - A2", "", "| Metric | " + " | ".join(f"{t} turns" for t in lens) + " |", "|---|" + "---|" * len(lens)]
    for m in FED + LEXICAL + auc_rows:
        L.append(f"| {m} | " + " | ".join(
            f"{res[m, t][2]:+.3f} [{res[m, t][3][0]:+.3f}, {res[m, t][3][1]:+.3f}]" for t in lens) + " |")
    L += ["", "## Means (A2 / A4)", "", "| Metric | " + " | ".join(f"{t} turns" for t in lens) + " |",
          "|---|" + "---|" * len(lens)]
    for m in FED + LEXICAL:
        L.append(f"| {m} | " + " | ".join(f"{res[m, t][0]:.3f} / {res[m, t][1]:.3f}" for t in lens) + " |")
    L += ["", "![A4 - A2 by dialog length](a4_minus_a2.png)", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")

    fig, axes = plt.subplots(1, len(a.plot), figsize=(4.2 * len(a.plot), 3.4))
    for ax, m in zip(axes, a.plot):
        d = np.array([res[m, t][2] for t in lens])
        lo, hi = np.array([res[m, t][3][0] for t in lens]), np.array([res[m, t][3][1] for t in lens])
        ax.errorbar(lens, d, yerr=[d - lo, hi - d], fmt="o-", capsize=4, color="#2a6f97")
        ax.axhline(0, color="#888", lw=0.8, ls="--")
        ax.set(xticks=lens, xlabel="dialog length (turns)", ylabel="A4 - A2", title=m)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("A4 - A2 with 95% bootstrap CI" + (f" {a.title}" if a.title else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "a4_minus_a2.png", dpi=150)
    print(f"wrote {out / 'summary.md'} and a4_minus_a2.png")


if __name__ == "__main__":
    main()
