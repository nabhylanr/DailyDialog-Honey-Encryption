"""Section for the "Liu-faithful seed length" run, from outputs/b2_validation/b3/.

    python scripts/b2val_b3_report.py            # writes b3/section.md and b3/partB3.csv
    python scripts/b2val_b3_report.py --append   # also appends b3/section.md to summary.md (once)

Definitions follow Part B (scripts/b2val_report.py, whose helpers are imported unchanged).
"""
import argparse
import json
import math
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import pandas as pd  # noqa: E402

from b2val_report import DATASETS, LIU_KL, LIU_PPL, NAMES, jl, kl_uni, md, pct, ppl_block, sentences, unigram  # noqa: E402

OUT = ROOT / "outputs" / "b2_validation"
B3 = OUT / "b3"
MARK = "## Part B, additional run: Liu-faithful seed length"
SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
WORDCH = re.compile(r"\w")
IMPLS = {"official (encode_saac)": "official_scored.jsonl", "B2 (our coder, official stopping rule)": "b2_decode.jsonl"}
LIU = "Liu et al. (Table I)"


def n_sent(text):
    return sum(bool(WORDCH.search(x)) for x in SPLIT.split(text.strip()))


def med_mean(xs, f="{:.1f}"):
    return f"{f.format(st.mean(xs))} / {f.format(st.median(xs))}"


def fmt(v):
    if isinstance(v, str):
        return v
    return "–" if v is None or pd.isna(v) else (f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}")


def mark(df, cols, target):
    """Bold + ◀ on the overall closest cell (Liu row excluded); returns (formatted df, best, best pooled)."""
    body = df[df["impl"] != LIU]
    cand = [(abs(r[c] - target), r["impl"], r["dataset"], c, r[c]) for _, r in body.iterrows() for c in cols
            if not pd.isna(r[c])]
    best = min(cand)
    best_p = min(x for x in cand if x[2] == "Pooled")
    t = df.copy().astype(object)
    for c in cols:
        t[c] = [("**" + fmt(v) + "** ◀" if (r["impl"], r["dataset"], c) == best[1:4] else fmt(v))
                for v, (_, r) in zip(df[c], df.iterrows())]
    return t, best, best_p


def build():
    seeds = {r["id"]: r for r in jl(B3 / "seeds.jsonl")}
    sk = json.loads((B3 / "skipped.json").read_text(encoding="utf-8"))
    data = {k: jl(B3 / f) for k, f in IMPLS.items()}
    offdec = {r["id"]: r for r in jl(B3 / "official_decode.jsonl")}
    real = {ds: sentences(ds) for ds in DATASETS}
    out = [MARK, "",
           "Task section \"B.3\"; the earlier sections above are unchanged (the existing \"B.3 Perplexity\" heading is the "
           "1024-bit run). Scripts: `scripts/b2val_b3_ours.py` (.venv), `scripts/b2val_b3_official.py` "
           "(.venv-stegatext), `scripts/b2val_b3_report.py`. Outputs: `outputs/b2_validation/b3/`.", "",
           "### Setup", "",
           "- Sentences: the first 1,000 of each Shen dataset (drug, cnn_dm, covid_19), the sentences whose seeds the "
           "official Part B decoder used; same gpt2-medium weights, δ = 0.01, topk = 50, context \"\" (prompt "
           "[<|endoftext|>]).",
           "- L = length of the bit string returned by the official `decode_saac` (text → bits) for the sentence "
           "(`official/encode.jsonl`). It includes the bits `decode_saac` emits from its 26-bit window at the last token "
           "(A.2).",
           "- Skipped: sentences in the official rejection set of A.2, (a) \"Unable to fix BPE error\", (b) round trip "
           "fails, or a crash.",
           "- Seeds: `random.Random(42)`, one stream, `getrandbits(L)` per kept sentence in sentence order (drug, cnn_dm, "
           "covid_19), as an L-bit string, MSB first (`b3/seeds.jsonl`).",
           "- official: `encode_saac` (bits → text, unmodified) on the L bits, until all L bits are consumed or 256 steps "
           "(its own rule). One warm-up decode runs first.",
           "- B2 (our coder, official stopping rule): per step src/dte.py's B2 distribution and pick rule unchanged "
           "(message grammar mask, saac_mask, 32-bit quantization, token-id CDF order); the decode point is the L seed "
           "bits followed by \"1\" and 63 zeros (the midpoint of the seed's 2^-L cell; zero padding puts the point on "
           "the cell edge, where the interval rarely falls inside the cell); no stop at the terminal \"\\n\" token; stop "
           "when the interval fixes all L leading bits, or after 256 tokens. Decoded text = tokenizer decode of all ids.",
           "- Sentences per decoy: segments of the stripped text split after `.`, `!` or `?` followed by whitespace, and "
           "at newlines, counting segments that contain a word character.",
           "- PPL and KL: as in Part B (B.3, B.4 and Assumptions): full gpt2-medium softmax given <|endoftext|>; "
           "official kept sets rebuilt from `topk_list` on .venv logits; B2 statistics from the logits its decoder "
           "used; unigram KL vs all sentences of the dataset (pooled: the union).", ""]

    # skipped
    rows = []
    for ds in DATASETS:
        s = sk["skipped"][ds]
        rows.append({"dataset": NAMES[ds], "sentences": sk["n_per_dataset"], "(a) unable": s["a_unable"],
                     "(b) round trip fails": s["b_roundtrip"], "crash": s["crash"],
                     "skipped (a or b or crash)": s["a_or_b_or_crash"],
                     "kept": sk["n_per_dataset"] - s["a_or_b_or_crash"]})
    rows.append({"dataset": "Pooled", **{k: sum(r[k] for r in rows) for k in rows[0] if k != "dataset"}})
    out += ["### Sentences and skips", "", md(pd.DataFrame(rows)), ""]

    # lengths
    rows = []
    for impl, R in data.items():
        for ds in DATASETS + ["pooled"]:
            M = [r for r in R if ds == "pooled" or r["dataset"] == ds]
            toks = [len(r["ids"]) for r in M]
            sents = [n_sent(r["text"]) for r in M]
            if impl.startswith("official"):
                stop = (f"bits consumed {sum(not offdec[r['id']]['max_step_warning'] for r in M)}, "
                        f"256 steps {sum(offdec[r['id']]['max_step_warning'] for r in M)}")
            else:
                c = Counter(r["status"] for r in M)
                stop = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in sorted(c.items()))
            rows.append({"impl": impl, "dataset": NAMES[ds], "n": len(M),
                         "L bits: mean / median": med_mean([seeds[r["id"]]["L"] for r in M]),
                         "tokens: mean / median": med_mean(toks), "sentences: mean / median": med_mean(sents),
                         "contains \\n": pct(sum("\n" in r["text"].strip() for r in M), len(M)), "stop": stop})
    rows.append({"impl": "Liu et al. Table II decoys (as stated in the task)", "dataset": "–", "n": "–",
                 "L bits: mean / median": "–", "tokens: mean / median": "about 40–60",
                 "sentences: mean / median": "2–3", "contains \\n": "–", "stop": "–"})
    out += ["### Bit length and decoy length", "", md(pd.DataFrame(rows)), ""]

    # PPL / KL
    rows = []
    for impl, R in data.items():
        for ds in DATASETS + ["pooled"]:
            M = [r for r in R if ds == "pooled" or r["dataset"] == ds]
            keep = [r for r in M if len(r["ids"]) > 1 and r["text"].strip()]
            row = {"impl": impl, "dataset": NAMES[ds], "n": len(M), "excluded (≤1 token/empty)": len(M) - len(keep)}
            row["PPL mean"], row["PPL median"], row["PPL corpus"] = ppl_block([r["nll"] for r in M])
            row["PPL mean excl"], row["PPL median excl"], row["PPL corpus excl"] = ppl_block([r["nll"] for r in keep])
            fin = [r for r in M if r["nll_off"] and not any(math.isinf(x) for x in r["nll_off"])]
            row["PPL Shen-style mean"] = st.mean(math.exp(st.mean(r["nll_off"])) for r in fin) if fin else float("nan")
            row["Shen-style: msgs excluded (token with P = 0)"] = len(M) - len(fin)
            for key, lab in (("kl_raw", "raw GPT-2"), ("kl_off", "P w/o EOT,\\n\\n"), ("kl_grammar", "B2 grammar")):
                if key in M[0]:
                    row[f"−log2 Z_K/token ({lab})"] = st.mean(x for r in M for x in r[key])
                    row[f"−log2 Z_K/msg ({lab})"] = st.mean(sum(r[key]) for r in M)
                else:
                    row[f"−log2 Z_K/token ({lab})"] = row[f"−log2 Z_K/msg ({lab})"] = float("nan")
            if "kl_shen" in M[0]:
                ks = [x for r in M for x in r["kl_shen"]]
                row["Shen kl()/token"] = st.mean(x for x in ks if not math.isinf(x))
                row["Shen kl(): steps = ∞ %"] = 100 * sum(math.isinf(x) for x in ks) / len(ks)
            else:
                row["Shen kl()/token"] = st.mean(r["avg_kl_shen"] for r in M)
                row["Shen kl(): steps = ∞ %"] = float("nan")
            dec = unigram(r["text"] for r in M)
            ref = unigram(s for d in DATASETS for s in real[d]) if ds == "pooled" else unigram(real[ds])
            a, b = kl_uni(dec, ref), kl_uni(ref, dec)
            row.update({"uni D(decoy‖data) nats": a, "uni D(decoy‖data) bits": a / math.log(2),
                        "uni D(data‖decoy) nats": b, "uni D(data‖decoy) bits": b / math.log(2)})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(B3 / "partB3.csv", index=False)
    ppl_cols = [c for c in df.columns if c.startswith("PPL")]
    kl_cols = [c for c in df.columns if "Z_K" in c or c == "Shen kl()/token" or c.startswith("uni ")]

    liu_ppl = {"impl": LIU, "dataset": "–", "n": "–", "excluded (≤1 token/empty)": "–",
               "Shen-style: msgs excluded (token with P = 0)": "–", **{c: LIU_PPL for c in ppl_cols}}
    t = pd.concat([pd.DataFrame([liu_ppl]), df[["impl", "dataset", "n", "excluded (≤1 token/empty)"] + ppl_cols
                                                + ["Shen-style: msgs excluded (token with P = 0)"]]], ignore_index=True)
    t, bp, bpp = mark(t, ppl_cols, LIU_PPL)
    t.loc[0, ppl_cols] = [str(LIU_PPL)] * len(ppl_cols)
    for c in ("n", "excluded (≤1 token/empty)", "Shen-style: msgs excluded (token with P = 0)"):
        t[c] = t[c].map(lambda v: v if isinstance(v, str) else int(v))
    out += ["### Perplexity (gpt2-medium)", "", md(t), "",
            f"Closest PPL variant to Liu's {LIU_PPL}: {bp[1]}, {bp[2]}, {bp[3]} = {bp[4]:.2f} (|Δ| = {bp[0]:.2f}); "
            f"among pooled rows: {bpp[1]}, {bpp[3]} = {bpp[4]:.2f} (|Δ| = {bpp[0]:.2f}). Columns as in B.3.", ""]

    liu_kl = {"impl": LIU, "dataset": "–", "n": "–", "Shen kl(): steps = ∞ %": "–", **{c: LIU_KL for c in kl_cols}}
    t = pd.concat([pd.DataFrame([liu_kl]), df[["impl", "dataset", "n"] + kl_cols + ["Shen kl(): steps = ∞ %"]]],
                  ignore_index=True)
    t, bk, bkp = mark(t, kl_cols, LIU_KL)
    t.loc[0, kl_cols] = [str(LIU_KL)] * len(kl_cols)
    t["n"] = t["n"].map(lambda v: v if isinstance(v, str) else int(v))
    t["Shen kl(): steps = ∞ %"] = t["Shen kl(): steps = ∞ %"].map(
        lambda v: v if isinstance(v, str) else ("–" if pd.isna(v) else f"{v:.2f}"))
    out += ["### KL variants", "", md(t), "",
            f"Closest KL variant to Liu's {LIU_KL}: {bk[1]}, {bk[2]}, {bk[3]} = {bk[4]:.4f} (|Δ| = {bk[0]:.4f}); among "
            f"pooled rows: {bkp[1]}, {bkp[3]} = {bkp[4]:.4f} (|Δ| = {bkp[0]:.4f}). Columns as in B.4; B2's Shen kl() is "
            "the mean over finite steps (share of infinite steps in the last column); the infinite steps are steps where "
            "B2's kept set contains <|endoftext|> (id 50256), which src/dte.py's MessageVocab allows as a body token and "
            f"the official P masks ({sum(50256 in r['ids'] for r in data['B2 (our coder, official stopping rule)'])} "
            f"of {len(data['B2 (our coder, official stopping rule)'])} B2 decoys contain it).", ""]

    # examples
    off = {r["id"]: r for r in data["official (encode_saac)"]}
    out += ["### Example decoys (official run; first 3 kept sentences of each dataset; newlines shown as ⏎)", ""]
    for ds in DATASETS:
        ids_ = [k for k in seeds if seeds[k]["dataset"] == ds and k in off][:3]
        for k in ids_:
            r = off[k]
            txt = r["text"].replace("\n", "⏎").replace("`", "'")
            out.append(f"- **{k}** (L = {seeds[k]['L']} bits, {len(r['ids'])} tokens, {n_sent(r['text'])} sentences): "
                       f"`{txt}`")
    out.append("")
    reg = B3 / "regression.md"
    if reg.exists():
        out += ["### Regression check (after this run)", "", reg.read_text(encoding="utf-8").strip(), ""]
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--append", action="store_true")
    a = p.parse_args()
    sec = build()
    (B3 / "section.md").write_text(sec, encoding="utf-8")
    print(sec)
    if a.append:
        summ = OUT / "summary.md"
        cur = summ.read_text(encoding="utf-8")
        if MARK in cur:
            raise SystemExit("section already appended; summary.md left unchanged")
        with open(summ, "a", encoding="utf-8") as f:
            f.write("\n" + sec)
        print("appended to", summ)


if __name__ == "__main__":
    main()
