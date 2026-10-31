"""Model-free lexical measures of long-range reference, per dialog length and source (exploratory, added after FED 8).

With k = 2 the LM prompt keeps only the last two turns as text, so a word that comes back from turn <= i-3 can only have
been carried by the dialogue graph (or by chance). Per dialog:

- content words: lowercase tokens [a-z']+ longer than 2 characters, not in sklearn's ENGLISH_STOP_WORDS (sets per turn)
- adj: share of turns i >= 2 (1-based) that share at least one content word with turn i-1
- lr_any: share of turns i >= 4 with a content word that is absent from turns i-1 and i-2 but present in some turn <= i-3
- lr_share: per turn i >= 4 with content words, the share of its content words meeting the lr_any condition; averaged
- words: tokens [a-z']+ per turn; distinct_1 / distinct_2: distinct unigrams / bigrams (within turns) over all of them
- question: share of turns ending in "?"

Real dialogs are exactly the ones FED scored at that length (scores_conditional.csv, source real), cut to that length.
Writes outputs/length_analysis/lexical.csv (one row per dialog) and lexical.md (means and differences with 95% CIs).

    python scripts/lexical_longrange.py
    python scripts/lexical_longrange.py --turns 8 --run outputs/temperature/fed --files ../decoys_a/A1/decoys.jsonl ...         --out outputs/temperature/lexical     # one other run; files are relative to --run
    python scripts/lexical_longrange.py --runs 8 outputs/temperature/fed ../decoys_a/A1/decoys.jsonl ... \\
        --runs 10 outputs/temperature/t10/fed ../decoys_a/A1/decoys.jsonl ... --out outputs/temperature/length_analysis
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dailydialog import PROCESSED_DIR

# Turns -> FED run dir and its decoy files.
RUNS = {
    8: ("outputs/fed_478", ["decoys_a.jsonl", "decoys_b2.jsonl"]),
    10: ("outputs/fed_t10", ["decoys_a/decoys.jsonl", "decoys_b2/decoys.jsonl"]),
}
SOURCES = ["real", "A1", "A2", "A3", "A4", "B2"]
METRICS = ["adj", "lr_any", "lr_share", "words", "distinct_1", "distinct_2", "question"]
CONTRASTS = [("A4", "A2"), ("A2", "real"), ("A4", "real")]
OUT = ROOT / "outputs" / "length_analysis"  # default output; --out for another run
TOKEN = re.compile(r"[a-z']+")


def tokens(text):
    return TOKEN.findall(text.lower())


def content(toks):
    return {t for t in toks if len(t) > 2 and t not in ENGLISH_STOP_WORDS}


def measures(utterances):
    toks = [tokens(u) for u in utterances]
    cw = [content(t) for t in toks]
    adj = [bool(cw[i] & cw[i - 1]) for i in range(1, len(cw))]
    lr_any, lr_share = [], []
    for i in range(3, len(cw)):
        far = set().union(*cw[:i - 2]) - cw[i - 1] - cw[i - 2]
        hit = cw[i] & far
        lr_any.append(bool(hit))
        if cw[i]:
            lr_share.append(len(hit) / len(cw[i]))
    words = [w for t in toks for w in t]
    bigrams = [b for t in toks for b in zip(t, t[1:])]
    return {"adj": np.mean(adj), "lr_any": np.mean(lr_any), "lr_share": np.mean(lr_share) if lr_share else np.nan,
            "words": len(words) / len(toks), "distinct_1": len(set(words)) / max(len(words), 1),
            "distinct_2": len(set(bigrams)) / max(len(bigrams), 1),
            "question": np.mean([u.rstrip().endswith("?") for u in utterances])}


def bootstrap_diff(x, y, rng, n=5000):
    """Unpaired: mean(x) - mean(y) with a 95% percentile CI."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    d = x[rng.integers(0, len(x), (n, len(x)))].mean(1) - y[rng.integers(0, len(y), (n, len(y)))].mean(1)
    return float(x.mean() - y.mean()), [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def dialogs(turns):
    run, files = RUNS[turns]
    ids = pd.read_csv(ROOT / run / "scores_conditional.csv", dtype={"dialog": str})
    ids = ids.loc[ids["source"] == "real", "dialog"].tolist()
    with open(PROCESSED_DIR / "dialogs_test.jsonl", encoding="utf-8") as f:
        real = {d["id"]: d["utterances"] for d in map(json.loads, f)}
    out = [("real", i, real[i][:turns]) for i in ids]
    for name in files:
        with open(ROOT / run / name, encoding="utf-8") as f:
            out += [(r["variant"], str(r["dialog"]), r["utterances"]) for r in map(json.loads, f)]
    if any(len(u) != turns for _, _, u in out):
        sys.exit(f"{run}: a dialog does not have {turns} turns")
    return out


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("--turns", type=int, default=None, help="with --run and --files: score that run instead of RUNS")
    p.add_argument("--run", default=None)
    p.add_argument("--files", nargs="+", default=None)
    p.add_argument("--runs", nargs="+", action="append", default=None, metavar="TURNS RUN FILE",
                   help="repeatable: score these runs instead of RUNS; files are relative to RUN")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    if a.run:
        RUNS.clear()
        RUNS[a.turns] = (a.run, a.files)
    if a.runs:
        RUNS.clear()
        RUNS.update({int(t): (run, files) for t, run, *files in a.runs})
    if a.out:
        OUT = ROOT / a.out
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [{"turns": t, "source": s, "dialog": d, **measures(u)} for t in RUNS for s, d, u in dialogs(t)]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "lexical.csv", index=False)

    rng = np.random.default_rng(42)
    L = ["# Lexical long-range measures (exploratory)", "",
         "Per-dialog measures, mean per source; differences are unpaired with a 95% bootstrap CI (5000 resamples).", ""]
    for t in RUNS:
        g = df[df["turns"] == t]
        by = {s: g[g["source"] == s] for s in SOURCES}
        L += [f"## {t} turns", "",
              "| Metric | " + " | ".join(f"{s} (n={len(by[s])})" for s in SOURCES) + " | "
              + " | ".join(f"{a} - {b}" for a, b in CONTRASTS) + " |",
              "|---|" + "---|" * (len(SOURCES) + len(CONTRASTS))]
        for m in METRICS:
            cells = [f"{by[s][m].mean():.3f}" for s in SOURCES]
            for a, b in CONTRASTS:
                d, ci = bootstrap_diff(by[a][m], by[b][m], rng)
                cells.append(f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        L.append("")
    (OUT / "lexical.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT / 'lexical.csv'} and lexical.md")


if __name__ == "__main__":
    main()
