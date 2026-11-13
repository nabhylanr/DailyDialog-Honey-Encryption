"""Tables for outputs/b2_validation/summary.md from the JSONL files of b2val_official.py and b2val_ours.py.

Writes outputs/b2_validation/{summary_tables.md, partB.csv, partA.json}; summary.md embeds summary_tables.md.
"""
import hashlib
import json
import math
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
OUT = ROOT / "outputs" / "b2_validation"
OURS, OFF = OUT / "ours", OUT / "official"
SG = ROOT / "data" / "processed" / "stegatext" / "StegaText"
DATASETS = ["drug", "cnn_dm", "covid_19"]
NAMES = {"drug": "Drug", "cnn_dm": "News", "covid_19": "COVID-19", "pooled": "Pooled"}
DELTA = 0.01
LIU_PPL, LIU_KL = 71.82, 2.6955
WORD = re.compile(r"\w+|[^\w\s]")


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sentences(ds):
    lines = (SG / "datasets" / ds / "plaintext.txt").read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() != ""]


def pct(x, n):
    return f"{100 * x / n:.1f}% ({x}/{n})" if n else "–"


def md(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


# ------------------------------------------------------------------ Part A

def part_a_floor():
    from b2val_coders import first_div
    a = {r["id"]: r["ids"] for r in jl(OFF / "decode_A.jsonl")}
    b = {r["id"]: r["ids"] for r in jl(OUT / "official_logits" / "official_repeat_A.jsonl")}
    d = {k: first_div(a[k], b[k]) for k in a}
    same = [k for k in a if d[k] is None and len(a[k]) == len(b[k])]
    return ["### A.0 Reproducibility of the official decoder itself", "",
            f"Official `encode_saac` run twice on the 200 seeds (stored run vs a repeat in a fresh process, both in "
            f".venv-stegatext): identical {pct(len(same), len(a))}; differing seeds: "
            + (", ".join(f"{k} (first divergence at token {d[k]})" for k in a if d[k] is not None) or "none")
            + ". The first decode after loading the model can differ from later calls (CUDA warm-up); A0 was the first "
            "call of the stored run, and all measured coders below run after a warm-up decode.", ""]


KPAIR = re.compile(r"^(.*?) \((\w+) k=(\d+) vs official k=(\d+)\)$")


def nonrepro_ids():
    from b2val_coders import first_div
    a = {r["id"]: r["ids"] for r in jl(OFF / "decode_A.jsonl")}
    b = {r["id"]: r["ids"] for r in jl(OUT / "official_logits" / "official_repeat_A.jsonl")}
    return {k for k in a if first_div(a[k], b[k]) is not None or len(a[k]) != len(b[k])}, b


def cause_lines(c):
    """Group 'label (X k=a vs official k=b)' causes by label and report the distribution of a - b."""
    groups, deltas = Counter(), {}
    for k, m in c.items():
        g = KPAIR.match(k)
        lab = f"{g.group(1)} ({g.group(2)} k ≠ official k)" if g else k
        groups[lab] += m
        if g:
            deltas.setdefault(lab, Counter())[int(g.group(3)) - int(g.group(4))] += m
    parts = []
    for lab, m in groups.most_common():
        if lab in deltas:
            d = deltas[lab]
            parts.append(f"{lab}: {m} (k − k_official = " + ", ".join(f"{x:+d}: {y}" for x, y in sorted(d.items()))
                         + ")")
        else:
            parts.append(f"{lab}: {m}")
    return "; ".join(parts)


def coder_ids(path):
    f = Path(path).parent / ("coders_A.jsonl" if Path(path).parent.name == "official_logits" else "decode_A.jsonl")
    return {r["id"]: r for r in jl(f)}


def part_a(path, title):
    A = json.loads(Path(path).read_text(encoding="utf-8"))
    n = len(A)
    out = [title, ""]
    rows, causes = [], {}
    nonrepro, rep = nonrepro_ids()
    cids = coder_ids(path)
    for a in A:
        for v in ("B2", "N1", "N2", "N2_id", "N3"):
            if a["id"] in nonrepro and a[v]["first_div"] is not None and "port" in a[v]["cause"]:
                a[v]["cause"] = "official stored run not reproducible at this seed (A.0)"
    for v in ("B2", "N1", "N2", "N2_id", "N3"):
        r = [a[v] for a in A]
        ids_v = {k: (x[v]["ids"] if isinstance(x[v], dict) else x[v]) for k, x in cids.items()}
        same_rep = sum(ids_v[a["id"]] == rep[a["id"]] for a in A)
        divs = [x["first_div"] for x in r if x["first_div"] is not None]
        bits = [x["bits_fixed_at_div"] for x in r if x.get("bits_fixed_at_div") is not None]
        rows.append({"coder": v,
                     "identical (same ids, same length)": pct(sum(x["identical"] for x in r), n),
                     "exact prefix (no divergence)": pct(sum(x["prefix_match"] for x in r), n),
                     "first divergence: median [min, max] token": (f"{st.median(divs):.0f} [{min(divs)}, {max(divs)}]"
                                                                   if divs else "–"),
                     "bits fixed at divergence: median [min, max]": (f"{st.median(bits):.0f} [{min(bits)}, {max(bits)}]"
                                                                     if bits else "–"),
                     "length: median": f"{st.median(x['len'] for x in r):.0f}",
                     "identical to official repeat run (A.0)": pct(same_rep, n)})
        causes[v] = Counter(x["cause"] for x in r if x["first_div"] is not None)
    out += [md(pd.DataFrame(rows)), "", f"Official decoded length: median {st.median(a['off_len'] for a in A):.0f}, "
            f"{sum(a['off_len'] == 256 for a in A)}/{n} stopped at max_step 256.", "",
            "Cause of the first divergence (counts):", ""]
    for v, c in causes.items():
        out.append(f"- **{v}**: " + (cause_lines(c) if c else "no divergence"))
    out += ["", "Examples (first 5 seeds, token at the first divergence, official vs ours):", ""]
    for a in A[:5]:
        for v in ("B2", "N2", "N3"):
            x = a[v]
            if x["first_div"] is not None:
                out.append(f"- {a['id']} {v}: pos {x['first_div']}, official {x['off_tok']} {x['off_str']!r} vs "
                           f"{x['our_tok']} {x['our_str']!r} — {x['cause']}")
    # distribution equivalence along the official path
    steps = [s for a in A for s in a["dist"]]
    m = len(steps)
    out += ["", f"Truncated distribution along the official token path ({m} steps over the 200 official decodes):", ""]
    rows = []
    for v in ("N1", "N2", "B2"):
        tvs = sorted(s[v]["tv"] for s in steps)
        rows.append({"coder": v, "kept set == official": pct(sum(s[v]["set_equal"] for s in steps), m),
                     "|k| − k_official: mean": f"{st.mean(s[v]['k'] - s['k_off'] for s in steps):+.2f}",
                     "|k| − k_official: median": f"{st.median(s[v]['k'] - s['k_off'] for s in steps):+.0f}",
                     "|k| = k_official + 1": pct(sum(s[v]['k'] - s['k_off'] == 1 for s in steps), m),
                     "TV to official: mean": f"{st.mean(tvs):.2e}", "TV median": f"{tvs[m // 2]:.2e}",
                     "TV p99": f"{tvs[int(.99 * m)]:.2e}", "TV max": f"{tvs[-1]:.2e}",
                     "official token kept": pct(sum(s[v]["off_tok_kept"] for s in steps), m)})
    out += [md(pd.DataFrame(rows)), ""]
    kl = [s["kl_off_bits"] for s in steps]
    out += [f"- Official kept set: −log2 Z_K > δ = {DELTA} at {pct(sum(x > DELTA + 1e-12 for x in kl), m)} of steps; "
            f"mean −log2 Z_K = {st.mean(kl):.5f} bits, max {max(kl):.5f}.",
            f"- Official truncated mass outside B2's message grammar: mean {st.mean(s['off_mass_outside_grammar'] for s in steps):.4f} per step, "
            f"> 0.01 at {pct(sum(s['off_mass_outside_grammar'] > .01 for s in steps), m)} of steps.", ""]
    return out


def part_a2_bits(path, label):
    e = json.loads(Path(path).read_text(encoding="utf-8"))
    r, n = e["rows"], len(e["rows"])
    if not n:
        return f"- {label}: no rows"
    return (f"- **{label}** ({n} sentences; {len(e['skipped'])} skipped because N2 or N3 rejected them): "
            f"N3 bits == official bits {pct(sum(x['n3_equals_off'] for x in r), n)} (common prefix median "
            f"{st.median(x['prefix_off_vs_n3'] for x in r):.0f} of {st.median(x['off_bits'] for x in r):.0f} bits); "
            f"official point (bits, zero padded) inside N2's exact interval {pct(sum(x['off_in_n2_interval'] for x in r), n)} "
            f"(common prefix with N2's interval bottom median {st.median(x['prefix_off_vs_n2L'] for x in r):.0f} bits); "
            f"official bits − N2 −log2(interval width): mean {st.mean(x['off_bits'] - x['n2_bits'] for x in r):+.2f}, "
            f"median {st.median(x['off_bits'] - x['n2_bits'] for x in r):+.2f} bits per sentence")


def part_a2():
    off = {r["id"]: r for r in jl(OFF / "encode.jsonl")}
    b2 = {r["id"]: r for r in jl(OURS / "encode_B2.jsonl")}
    out = ["### A.2 Encoding (text → seed / bits): rejections on all Shen sentences", "",
           "Official (`decode_saac`, never raises): *out-of-set* = at least one step where the true token was outside "
           "the truncated set (the code then tries its BPE fix); (a) = printed \"Unable to fix BPE error\" (it substitutes "
           "rank 0); (b) = the round trip `encode_saac(decode_saac(text))` does not reproduce the sentence as a prefix; "
           "crash = exception. (a) or (b) = messages the official code silently corrupts. "
           "B2 (`DTE.encode` of \" {text}\\n\"): out_of_support = OutOfSupportError, grammar = message grammar or "
           "tokenization round trip, capacity = more than 256 tokens.", ""]
    rows = []
    for ds in DATASETS + ["pooled"]:
        ks = [k for k in off if ds == "pooled" or off[k]["dataset"] == ds]
        n = len(ks)
        o = [off[k] for k in ks]
        b = [b2[k] for k in ks]
        a_ = [r["unable"] for r in o]
        b_ = [not r["rt_ok"] for r in o]
        rows.append({"dataset": NAMES[ds], "n": n,
                     "off out-of-set": pct(sum(r["events"] > 0 for r in o), n),
                     "off (a) unable": pct(sum(a_), n), "off (b) round trip fails": pct(sum(b_), n),
                     "off (a) or (b)": pct(sum(x or y for x, y in zip(a_, b_)), n),
                     "off crash": pct(sum(r["crash"] is not None for r in o), n),
                     "B2 out_of_support": pct(sum(r["status"] == "out_of_support" for r in b), n),
                     "B2 grammar": pct(sum(r["status"] == "grammar" for r in b), n),
                     "B2 capacity": pct(sum(r["status"] == "capacity" for r in b), n)})
    out += [md(pd.DataFrame(rows)), ""]
    ks = list(off)
    rej_o = {k for k in ks if off[k]["unable"] or not off[k]["rt_ok"]}
    oos_o = {k for k in ks if off[k]["events"] > 0}
    rej_b = {k for k in ks if b2[k]["status"] != "ok"}
    oos_b = {k for k in ks if b2[k]["status"] == "out_of_support"}
    out += ["Overlap (pooled, n = %d):" % len(ks), "",
            f"- official out-of-set ∩ B2 out_of_support: {len(oos_o & oos_b)}; only official: {len(oos_o - oos_b)}; "
            f"only B2: {len(oos_b - oos_o)}; neither: {len(set(ks) - oos_o - oos_b)}",
            f"- official (a) or (b) ∩ B2 rejected (any reason): {len(rej_o & rej_b)}; only official: {len(rej_o - rej_b)}; "
            f"only B2: {len(rej_b - rej_o)}; neither: {len(set(ks) - rej_o - rej_b)}", ""]
    out += ["Bit strings: sentences (seed 42) accepted by the official code (no out-of-set step, round trip ok) and by "
            "B2. Raw B2 vs official bit strings are not comparable (B2 encodes \" {text}\\n\" under its grammar, the "
            "official code encodes the raw sentence), so the comparison is on the raw token ids under N2 (exact "
            "interval) and N3 (port; bit string). The official code emits the whole 26-bit window bottom at the last "
            "token, so its bit count exceeds the interval's information content.", "",
            part_a2_bits(OUT / "official_logits" / "encode_A2.json", "official logits (.venv-stegatext)"),
            part_a2_bits(OURS / "encode_A2.json", "this venv's logits (.venv)"), ""]
    return out


# ------------------------------------------------------------------ Part B

def unigram(texts):
    return Counter(w for t in texts for w in WORD.findall(t.lower()))


def kl_uni(p, q):
    """D(P||Q) in nats, add-one smoothing over the joint vocabulary."""
    V = set(p) | set(q)
    n_p, n_q = sum(p.values()) + len(V), sum(q.values()) + len(V)
    return sum((p[w] + 1) / n_p * math.log(((p[w] + 1) / n_p) / ((q[w] + 1) / n_q)) for w in V)


def ppl_block(msgs):
    """msgs: list of (nll list). Mean of per-message PPL, median, corpus PPL."""
    per = [math.exp(st.mean(m)) for m in msgs if m]
    tok = [x for m in msgs for x in m]
    return st.mean(per), st.median(per), math.exp(st.mean(tok))


def part_b():
    real = {ds: sentences(ds) for ds in DATASETS}
    real_sc = jl(OURS / "real_scored.jsonl")
    b2 = jl(OURS / "decoys_B.jsonl")
    off = jl(OURS / "official_B_scored.jsonl")
    off_ids = {r["id"] for r in off}

    ds_rows = []
    for ds in DATASETS + ["pooled"]:
        ss = [s for d in DATASETS for s in real[d]] if ds == "pooled" else real[ds]
        nt = [len(r["nll"]) for r in real_sc if ds == "pooled" or r["dataset"] == ds]
        ds_rows.append({"dataset": NAMES[ds], "sentences": len(ss),
                        "words/sentence (split on ' ', as Shen)": f"{st.mean(len(s.split(' ')) for s in ss):.2f}",
                        "words/sentence (\\w+|punct)": f"{st.mean(len(WORD.findall(s)) for s in ss):.2f}",
                        "GPT-2 tokens/sentence": f"{st.mean(nt):.2f}"})
    shen = {"Drug": "3,972 / 19.01", "News": "6,437 / 14.30", "COVID-19": "2,000 / 24.21", "Pooled": "–"}
    for r in ds_rows:
        r["Shen reports (sentences / words)"] = shen[r["dataset"]]

    def series(impl):
        """impl -> list of dicts with nll, kl lists, text, dataset (official cut variants handled here)."""
        if impl == "B2 (all seeds)":
            return [dict(r, n=len(r["ids"])) for r in b2]
        if impl == "B2 (official's 3,000 seeds)":
            return [dict(r, n=len(r["ids"])) for r in b2 if r["id"] in off_ids]
        if impl == "official (uncut)":
            return [dict(r, n=len(r["ids"])) for r in off]
        if impl == "official (cut at first \\n)":
            out = []
            for r in off:
                c = r["cut"]
                out.append(dict(r, nll=r["nll"][:c], nll_off=r["nll_off"][:c], kl_raw=r["kl_raw"][:c],
                                kl_off=r["kl_off"][:c], text=r["text"].split("\n")[0], n=c))
            return out
        raise KeyError(impl)

    impls = ["B2 (all seeds)", "B2 (official's 3,000 seeds)", "official (uncut)", "official (cut at first \\n)"]
    rows = []
    for impl in impls:
        S = series(impl)
        for ds in DATASETS + ["pooled"]:
            M = [r for r in S if ds == "pooled" or r["dataset"] == ds]
            if not M:
                continue
            keep = [r for r in M if r["n"] > 1 and r["text"].strip()]
            row = {"impl": impl, "dataset": NAMES[ds], "n": len(M), "tokens/msg": st.mean(r["n"] for r in M),
                   "excluded (≤1 token/empty)": len(M) - len(keep)}
            row["PPL mean"], row["PPL median"], row["PPL corpus"] = ppl_block([r["nll"] for r in M])
            row["PPL mean excl"], row["PPL median excl"], row["PPL corpus excl"] = ppl_block([r["nll"] for r in keep])
            fin = [r for r in M if r["nll_off"] and not any(math.isinf(x) for x in r["nll_off"])]
            row["PPL Shen-style mean"] = st.mean(math.exp(st.mean(r["nll_off"])) for r in fin) if fin else float("nan")
            row["Shen-style: msgs excluded (token with P = 0)"] = len(M) - len(fin)
            for key, lab in (("kl_raw", "raw GPT-2"), ("kl_off", "P w/o EOT,\\n\\n"), ("kl_grammar", "B2 grammar")):
                if key in M[0]:
                    tok = [x for r in M for x in r[key]]
                    row[f"−log2 Z_K/token ({lab})"] = st.mean(tok)
                    row[f"−log2 Z_K/msg ({lab})"] = st.mean(sum(r[key]) for r in M)
                    row[f"steps −log2 Z_K>δ ({lab}) %"] = 100 * sum(x > DELTA + 1e-12 for x in tok) / len(tok)
            if "kl_shen" in M[0]:
                ks = [x for r in M for x in r["kl_shen"]]
                row["Shen kl()/token"] = st.mean(x for x in ks if not math.isinf(x))
                row["Shen kl(): steps = ∞ %"] = 100 * sum(math.isinf(x) for x in ks) / len(ks)
            elif "avg_kl_shen" in M[0] and impl == "official (uncut)":
                row["Shen kl()/token"] = st.mean(r["avg_kl_shen"] for r in M)
            dec = unigram(r["text"] for r in M)
            ref = unigram(s for d in DATASETS for s in real[d]) if ds == "pooled" else unigram(real[ds])
            a, b = kl_uni(dec, ref), kl_uni(ref, dec)
            row.update({"uni D(decoy‖data) nats": a, "uni D(decoy‖data) bits": a / math.log(2),
                        "uni D(data‖decoy) nats": b, "uni D(data‖decoy) bits": b / math.log(2)})
            rows.append(row)
    for ds in DATASETS + ["pooled"]:
        R = [r for r in real_sc if ds == "pooled" or r["dataset"] == ds]
        m, md_, c = ppl_block([r["nll"] for r in R])
        rows.append({"impl": "real sentences (reference)", "dataset": NAMES[ds], "n": len(R),
                     "tokens/msg": st.mean(len(r["nll"]) for r in R), "PPL mean": m, "PPL median": md_, "PPL corpus": c})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "partB.csv", index=False)

    ppl_cols = [c for c in df.columns if c.startswith("PPL")]
    ppl_extra = [c for c in df.columns if c.startswith("Shen-style:")]
    kl_cols = [c for c in df.columns if "Z_K" in c and "%" not in c or c == "Shen kl()/token" or c.startswith("uni ")]
    kl_extra = [c for c in df.columns if c.startswith("Shen kl(): steps")]
    out = ["### B.1 Datasets (as released, `plaintext.txt`, non-empty stripped lines as in run_batch_encode.py)", "",
           md(pd.DataFrame(ds_rows)), ""]

    def fmt(v):
        return "–" if pd.isna(v) else (f"{v:.4f}" if abs(v) < 10 else f"{v:.2f}")

    sub = df[df["impl"] != "real sentences (reference)"]
    best_ppl = min(((abs(r[c] - LIU_PPL), r["impl"], r["dataset"], c, r[c]) for _, r in df.iterrows() for c in ppl_cols
                    if not pd.isna(r[c]) and r["impl"] != "real sentences (reference)"))
    best_kl = min(((abs(r[c] - LIU_KL), r["impl"], r["dataset"], c, r[c]) for _, r in sub.iterrows() for c in kl_cols
                   if not pd.isna(r[c])))
    pooled = sub[sub["dataset"] == "Pooled"]
    best_ppl_p = min(((abs(r[c] - LIU_PPL), r["impl"], r["dataset"], c, r[c]) for _, r in pooled.iterrows()
                      for c in ppl_cols if not pd.isna(r[c])))
    best_kl_p = min(((abs(r[c] - LIU_KL), r["impl"], r["dataset"], c, r[c]) for _, r in pooled.iterrows()
                     for c in kl_cols if not pd.isna(r[c])))
    out += ["### B.3 Perplexity under gpt2-medium (decoy ids as generated, conditioned on <|endoftext|>; full softmax "
            "unless noted)", "",
            f"Liu Table I (SAAC): **PPL {LIU_PPL}**. Liu's example decoys are multi-sentence, so the uncut official "
            "decoys (encode_saac runs until all 1024 bits are consumed, max 256 tokens) are the closest comparison to "
            "Liu's PPL; B2 and the cut official decoys are single lines.", ""]
    t = sub[["impl", "dataset", "n", "tokens/msg", "excluded (≤1 token/empty)"] + ppl_cols + ppl_extra].copy()
    for c in ppl_extra:
        t[c] = t[c].map(lambda v: "–" if pd.isna(v) else int(v))
    for c in ppl_cols:
        t[c] = [("**" + fmt(v) + "** ◀" if (r["impl"], r["dataset"], c) == best_ppl[1:4] else fmt(v))
                for v, (_, r) in zip(t[c], t.iterrows())]
    t["tokens/msg"] = t["tokens/msg"].map(lambda v: f"{v:.1f}")
    t["excluded (≤1 token/empty)"] = t["excluded (≤1 token/empty)"].map(lambda v: "–" if pd.isna(v) else int(v))
    out += [md(t), "", "Reference, real sentences (raw tokenization, given <|endoftext|>):", ""]
    rr = df[df["impl"] == "real sentences (reference)"][["dataset", "n", "tokens/msg", "PPL mean", "PPL median", "PPL corpus"]].copy()
    for c in ("tokens/msg", "PPL mean", "PPL median", "PPL corpus"):
        rr[c] = rr[c].map(fmt)
    out += [md(rr), "",
            f"Closest PPL variant to Liu's {LIU_PPL}: {best_ppl[1]}, {best_ppl[2]}, {best_ppl[3]} = {best_ppl[4]:.2f} "
            f"(|Δ| = {best_ppl[0]:.2f}); among pooled rows: {best_ppl_p[1]}, {best_ppl_p[3]} = {best_ppl_p[4]:.2f} "
            f"(|Δ| = {best_ppl_p[0]:.2f}). 'excl' = decoys with ≤ 1 token or empty text removed. 'Shen-style' = "
            "per-message exp(mean NLL) with <|endoftext|> and \"\\n\\n\" masked, as saac.py computes its ppl; messages "
            "containing a token with P = 0 under that masking (B2 can emit <|endoftext|>) are left out and "
            "counted.", ""]

    out += ["### B.4 KL variants", "",
            f"Liu Table I (SAAC): **D_KL {LIU_KL}** (unit and definition not stated).", "",
            "- −log2 Z_K: Shen's D_KL(Q‖P_LM) of the truncated distribution, per step = −log2 of the LM mass kept. "
            "/token = mean over all steps; /msg = mean over messages of the per-message sum (bits). Three P_LM: raw "
            "GPT-2 softmax; GPT-2 with <|endoftext|> and \"\\n\\n\" masked (the official P); and for B2 the "
            "distribution renormalized over B2's message grammar (the distribution B2's nucleus is computed on). "
            "Official kept sets are rebuilt from its returned topk_list on this venv's logits.",
            "- Shen kl()/token: saac.py's own kl(q, logq, logp) with the quantized q (official: returned avg_KL, mean "
            "over messages; B2: same formula with B2's 2^32 quantization).",
            "- Unigram: word unigrams (lowercase, \\w+|punct), add-one smoothing over the joint vocabulary; decoys of "
            "each dataset block vs that dataset's sentences, pooled vs the union.", ""]
    t = sub[["impl", "dataset", "n"] + kl_cols + kl_extra].copy()
    for c in kl_extra:
        t[c] = t[c].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    for c in kl_cols:
        t[c] = [("**" + fmt(v) + "** ◀" if (r["impl"], r["dataset"], c) == best_kl[1:4] else fmt(v))
                for v, (_, r) in zip(t[c], t.iterrows())]
    out += [md(t), "",
            f"Closest KL variant to Liu's {LIU_KL}: {best_kl[1]}, {best_kl[2]}, {best_kl[3]} = {best_kl[4]:.4f} "
            f"(|Δ| = {best_kl[0]:.4f}); among pooled rows: {best_kl_p[1]}, {best_kl_p[3]} = {best_kl_p[4]:.4f} "
            f"(|Δ| = {best_kl_p[0]:.4f}). B2's Shen kl() is the mean over finite steps (B2's kept set can contain "
            "<|endoftext|> or \"\n\n\", which the official P assigns 0; share of such steps in the last column).", ""]
    gt = [c for c in df.columns if "%" in c]
    if gt:
        t = sub[["impl", "dataset"] + gt].copy()
        for c in gt:
            t[c] = t[c].map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
        out += ["Share of steps where the kept set violates the bound (−log2 Z_K > δ = 0.01):", "", md(t), ""]
    return out


HEADER = """# B2 (Liu et al. 2025) vs the official SAAC code (Shen et al. 2020)

Numbers only. Scripts: `scripts/b2val_convert_weights.py`, `b2val_official.py` (official code, .venv-stegatext),
`b2val_oldlogits.py` (all coders on the official logits, .venv-stegatext), `b2val_coders.py` (coders, shared),
`b2val_ours.py` (.venv), `b2val_report.py` (this file's tables). Raw outputs: `outputs/b2_validation/{official,
official_logits,ours}/`, logs in `logs/`.

## Provenance

- Official code and data: https://github.com/mickeysjm/StegaText, commit `125f1b23b2ff0316320ad5aa3a7db1f029129a1d`
  (2020-10-01, "add dataset and update code"), cloned to `data/processed/stegatext/StegaText` (unmodified; `git status`
  clean after all runs). Files used: `saac.py` (sha256 89f411f1…), `utils.py` (3bb22de3…); settings taken from
  `run_batch_encode.py` / `run_single_end2end.py` / `run_all.sh` (`-encode saac -delta 0.01`, precision 26 default).
- Datasets: `datasets/drug/plaintext.txt` (57f0c276…), `datasets/cnn_dm/plaintext.txt` (a371a216…),
  `datasets/covid_19/plaintext.txt` (b9e751ee…); lines stripped, empty lines dropped, as `run_batch_encode.py` does.
  `message_bits.txt` (Shen's cached encryptions) is not used: decoys come from uniformly random seeds.
- Model: gpt2-medium, HF snapshot `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` (`model.safetensors`), written as
  `pytorch_model.bin` for transformers 2.8 (`data/processed/stegatext/gpt2-medium/`, tensor sha256 in
  `weights_check.json`); both venvs load the same tensors.

## Environments

- `.venv` (project, unchanged): Python 3.12.2, torch 2.8.0+cu126, transformers 4.57.6 (`pip_freeze_venv_before.txt`,
  `pip_freeze_venv_after.txt`).
- `.venv-stegatext` (new, gitignored by its own `.gitignore`): Python 3.8.20 (uv-managed, in
  `data/processed/stegatext/python/`), **torch 1.8.1+cu111 instead of the pinned 1.4.0** (the one deviation: torch 1.4
  has no build for Python ≥ 3.9 or for the RTX 3060's sm_86), transformers 2.8.0 as pinned, tokenizers 0.5.2,
  bitarray 2.9.3 (`pip_freeze_venv_stegatext.txt`). TF32 disabled in this venv so fp32 matmuls match torch 1.4.
- GPU: NVIDIA GeForce RTX 3060 (12 GB), driver 610.88.

## Settings

Official: `encode_saac` (bits → text) and `decode_saac` (text → bits) with `context = encode_context("") =
[<|endoftext|>]`, temp 1, precision 26, topk 50, nucleus 2^-0.01 = 0.99309. B2: `src/dte.py` with DTEConfig(seed_bits
1024, saac_delta 0.01, saac_topk 50; precision 32, min_range_bits 16, max_tokens 256), prompt `[<|endoftext|>]`
(`context.py` variant B2). Seeds: Part A 200 × 1024 bits from `random.Random(42).randbytes(128)`; Part B 12,409 × 1024
bits from `random.Random(43)` in dataset order (Drug 3,972, News 6,437, COVID-19 2,000); the official Part B decoder
runs on the first 1,000 of each dataset block. Seed bit order: the 1024-bit seed as a big-endian integer is the MSB-first
bit list the official code consumes, so both decoders get the same bit string.

## Differences between the two implementations (from reading the code)

The official function names are reversed relative to ours: `encode_saac` = our `DTE.decode`, `decode_saac` = our
`DTE.encode`.

| # | Aspect | Official (`saac.py`) | Our B2 (`src/dte.py`) |
|---|---|---|---|
| 1 | Prompt | `[<\\|endoftext\\|>] + encode(context)`; the batch script's default context is a Washington paragraph | `[<\\|endoftext\\|>]`; identical with `context=""` (used here) |
| 2 | Masked tokens | only `<\\|endoftext\\|>` and `"\\n\\n"` (628) | MessageVocab: no `\\n`, `\\r`, `\\t` or double space inside a token, terminal token = one final `\\n`, first token starts with a space |
| 3 | Distribution for the nucleus | softmax over the full vocabulary (2 tokens masked) | softmax renormalized over the allowed tokens |
| 4 | Nucleus size | `k = max(50, i)`, i = first index with cumulative mass ≥ 2^-δ: **excludes** the crossing token, so the kept mass can be < 2^-δ | `searchsorted(...) + 1`: **includes** it, kept mass ≥ 2^-δ |
| 5 | Low-probability cap | `k = min(max(2, first p < 1/range), ...)`, range = current 26-bit window | none; every kept token gets ≥ 1 slot |
| 6 | Arithmetic | sliding 26-bit window, `round()`, overfill trimmed, remainder to the **last** kept token | exact big-integer interval, 2^32 quantization `floor(p(2^32−k))+1`, remainder to the **argmax** token |
| 7 | Stopping | until all message bits are consumed, max 256 steps; no end-of-message token | first terminal (`\\n`) token |
| 8 | Ties | `torch.sort` on GPU | stable, by token id |
| 9 | Text → bits | never raises: out-of-set token → BPE fix, else prints "Unable to fix BPE error" and uses rank 0 | raises OutOfSupportError / ValueError |
| 10 | Message format | raw sentence | `" {text}\\n"` |
| 11 | Bit order | MSB first | big-endian integer (same bit string) |
| 12 | CDF order | tokens in descending probability | tokens in token-id order |

Difference #12 was found while implementing N1 (not listed at Step 0). It does not change the distribution, only which
seed maps to which token.

**#4 vs the paper's definition.** The paper defines the truncation as the smallest k with D_KL = −log2 Z_K ≤ δ, i.e.
the smallest k with Z_K ≥ 2^-δ. Our B2 (`searchsorted + 1`, the crossing token included) matches that definition; the
official code (`k = i`, crossing token excluded) keeps one token fewer whenever the nucleus term binds, which gives
Z_K < 2^-δ. How often the official kept set violates the bound is measured below (A.1 and B.4, "−log2 Z_K > δ").

## Coders used for the equivalence tests

- **B2**: our scheme unchanged (src/dte.py).
- **N1**: our exact coder and quantization (dte.quantize, dte.saac_mask) with the official conventions that are not part
  of SAAC itself neutralized: mask only `<|endoftext|>` and `"\\n\\n"` (#2, which also makes #3 the same distribution),
  probability-ordered CDF (#12), the 1024 seed bits followed by 64 zero bits, stop when 1024 leading bits are fixed or
  after 256 tokens (#7).
- **N2**: N1 + the official nucleus size rule (#4).
- **N2_id**: N2 with our token-id CDF order (#12 alone).
- **N3**: line-by-line port of the saac.py arithmetic (#5, #6, its `num_same_from_beg`) on the given logits. On the
  official logits it checks the port; on .venv logits it isolates the effect of the logits.

Arithmetic decoding expands an offset ε in the CDF by 2^(bits consumed). Two coders whose quantizations are not
bit-identical (#5, #6), or that see logits differing in the last float32 bits, select the same tokens only until about
log2(1/ε) bits are fixed; the "bits fixed at divergence" column reports this.

## Assumptions

- PPL: decoy token ids as generated, conditioned on `<|endoftext|>`, full gpt2-medium softmax, in .venv. B2 decoys:
  NLL from the logits the decoder used. Official decoys: one batched forward pass in .venv. "Shen-style" = saac.py's
  ppl (exp of mean NLL with `<|endoftext|>` and `"\\n\\n"` masked), per message, averaged.
- −log2 Z_K for the official decoys: kept set = top-k of P (2 tokens masked) with k from `encode_saac`'s `topk_list`
  (k before the overfill trim), on .venv logits.
- Unigram KL: lowercase, tokens `\\w+|[^\\w\\s]`, add-one smoothing over the joint vocabulary. Decoys of a dataset block
  vs that dataset's sentences; pooled vs the union of the three.
- Official rejections: see A.2. B2 rejections: `DTE.encode` with a seed wide enough for 256 tokens.
- A.2 sentence sample: shuffled with `random.Random(42)` among sentences accepted by the official code (no out-of-set
  step, round trip ok) and by B2; the first 200 also accepted by N2 and N3 on .venv logits; the same ids are re-run on
  the official logits.

## Results

"""


def part_b2():
    """Decoys of both decoders: lengths, stop reasons, and side-by-side examples on the same seeds."""
    ours = {r["id"]: r for r in jl(OURS / "decoys_B.jsonl")}
    off = {r["id"]: r for r in jl(OURS / "official_B_scored.jsonl")}
    offd = {r["id"]: r for r in jl(OFF / "decode_B.jsonl")}
    rows = []
    for ds in DATASETS + ["pooled"]:
        O = [r for r in ours.values() if ds == "pooled" or r["dataset"] == ds]
        F = [r for r in off.values() if ds == "pooled" or r["dataset"] == ds]
        st_ = Counter(r["status"] for r in O)
        rows.append({"dataset": NAMES[ds],
                     "B2 n": len(O), "B2 tokens: mean / median": f"{st.mean(len(r['ids']) for r in O):.1f} / "
                     f"{st.median(len(r['ids']) for r in O):.0f}",
                     "B2 stop: eom / seed exhausted / 256 tokens": f"{st_['eom']} / {st_['exhausted']} / {st_['max_tokens']}",
                     "official n": len(F), "official tokens: mean / median": f"{st.mean(len(r['ids']) for r in F):.1f} / "
                     f"{st.median(len(r['ids']) for r in F):.0f}",
                     "official stopped at 256 tokens": pct(sum(len(r["ids"]) == 256 for r in F), len(F)),
                     "official max_step warning": pct(sum(bool(offd[r["id"]].get("max_step_warning")) for r in F), len(F)),
                     "official containing \\n": pct(sum("\n" in r["text"].strip() for r in F), len(F)),
                     "official tokens up to first \\n: mean": f"{st.mean(r['cut'] for r in F):.1f}"})
    out = ["### B.2 Decoys of both decoders (Part B seeds; the official decoder on the first 1,000 seeds of each dataset "
           "block)", "", md(pd.DataFrame(rows)), "",
           "Examples (same seed for both decoders; texts cut at 400 characters, newlines shown as ⏎):", ""]
    for ds in DATASETS:
        for i in range(2):
            k = f"B:{ds}:{i}"
            out += [f"- **{k}** B2 ({ours[k]['status']}, {len(ours[k]['ids'])} tokens): "
                    f"`{ours[k]['text'][:400].replace(chr(10), '⏎').replace('`', chr(39))}`",
                    f"  official ({len(off[k]['ids'])} tokens): "
                    f"`{off[k]['text'][:400].replace(chr(10), '⏎').replace('`', chr(39))}`"]
    return out + [""]


def main():
    lines = (part_a_floor()
             + part_a(OUT / "official_logits" / "analyze_A.json",
                      "### A.1 Decoding (seed → text) on the official logits (main result): 200 random 1024-bit seeds "
                      "(seed 42), every coder run in .venv-stegatext with the official model object and forward loop; "
                      "official = `encode_saac`")
             + part_a(OURS / "analyze_A.json",
                      "### A.1' Same comparison with this venv's logits (.venv: torch 2.8, transformers 4.57; "
                      "official outputs from .venv-stegatext)")
             + part_a2())
    pb = part_b()
    i = next(j for j, l in enumerate(pb) if l.startswith("### B.3"))
    lines += pb[:i] + part_b2() + pb[i:]
    body = "\n".join(lines) + "\n"
    (OUT / "summary_tables.md").write_text(body, encoding="utf-8")
    reg = OUT / "regression.md"
    tail = ("\n## Regression check\n\n" + reg.read_text(encoding="utf-8")) if reg.exists() else ""
    (OUT / "summary.md").write_text(HEADER + body + tail, encoding="utf-8")
    print(body)


if __name__ == "__main__":
    main()
