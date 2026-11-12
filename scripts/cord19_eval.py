"""CORD-19 evaluation: Part 1 (Liu et al.'s PPL and DKL) and Part 2 (the attack suite of scripts/eval_security.py).

Part 1, per scheme on its wrong-key decoy messages of the sequence setting (478 x 8, messages pooled) and on the real
test messages (3,824):
- PPL under gpt2-medium (Liu's GPT-2 345M) and gpt2-large: each message scored alone as "<|endoftext|>" + text (no
  trailing newline), NLL over the text tokens; mean of per-message PPL and corpus PPL exp(sum NLL / sum tokens).
- DKL between the unigram word distribution (lowercase [a-z']+, lexical_longrange.tokens) of the messages and the
  reference corpus = CORD-19 train sentences, add-one smoothing over the joint vocabulary, both directions, in nats and
  bits. Real test messages vs the reference give the floor.

Part 2, the eval_security.py functions unchanged (S1 = A_stat, S2 = A_PPL under gpt2-large, S3 = A_KL with the
permutation null, S4 = A_DTE under the attacked scheme at its temperature, logistic regression with 5-fold CV, key
guessing N = 100, adversarial advantage), with eval_security.SCHEMES pointed at the CORD-19 adapter:
- sequence setting (8 sentences): real = all 478 test sequences; A1, A2, A4, B2 with 478 decoy sequences each;
- single-message setting: real = the 1,000 single test messages; A1 and B2 with 1,000 one-message decoys each;
  sensitivity row "B2 (encodable real)": real side restricted to the B2-encodable single messages (SAAC support,
  outputs/cord19/capacity/b2_test.csv), the same number of B2 decoys (the first ones).
Model-free rejection (truncated / non-canonical / non-normalized) from the decoy runs' decoy.csv.

    python scripts/cord19_eval.py

Writes outputs/cord19/eval/{features.csv (cache), part1.csv, scores.csv, kg.csv, distinguish.csv, divergence.csv}
and outputs/cord19/summary.md.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_security as ES
import sft
from cord19 import DATA_DIR, OUT_DIR, check_disk, use_cord19
from lexical_longrange import tokens

ADAPTER = "outputs/cord19/runs/lora_r16_lr0.0001"
OUT = OUT_DIR / "eval"
SEQ, SINGLE = 8, 1  # setting keys (number of turns), as eval_security's length keys
SOURCES = {SEQ: ["A1", "A2", "A4", "B2"], SINGLE: ["A1", "B2"]}
SENS = "B2 (encodable real)"
LIU = {"ppl": 71.82, "dkl": 2.6955}
DD_SAAC = {"messages": 212, "rejected_pct": 100 - 96.69811320754717, "source": "outputs/runs/eval_b2_saac (validation)"}
LN2 = math.log(2)


def decoy_dir(setting, s):
    return OUT_DIR / ("decoys" if setting == SEQ else "decoys_single") / s


def load_sets(limit=None):
    with open(DATA_DIR / "single_test.jsonl", encoding="utf-8") as f:
        single = [json.loads(l) for l in f]
    sets = {SEQ: {"real": [(d["id"], d["utterances"]) for d in sft.load_dialogs("test")]},
            SINGLE: {"real": [(r["id"], [r["text"]]) for r in single]}}
    for t, srcs in SOURCES.items():
        for s in srcs:
            with open(decoy_dir(t, s) / "decoys.jsonl", encoding="utf-8") as f:
                sets[t][s] = [(str(r["dialog"]), r["utterances"]) for r in map(json.loads, f) if r["variant"] == s]
            if limit is None and len(sets[t][s]) != len(sets[t]["real"]) or any(len(u) != t for _, u in sets[t][s]):
                sys.exit(f"{s} decoys for the {t}-turn setting: {len(sets[t][s])} sets, expected {len(sets[t]['real'])} of {t} turns")
    return {t: {k: v[:limit] for k, v in d.items()} for t, d in sets.items()}


# ---------------------------------------------------------------- Part 1

@torch.no_grad()
def nll_per_message(model, tok, texts, device, batch=32):
    """(summed NLL in nats, tokens) of each text after <|endoftext|>; (0, 0) for an empty text."""
    out = [(0.0, 0)] * len(texts)
    enc = [tok.encode(t) for t in texts]
    order = sorted((j for j in range(len(texts)) if enc[j]), key=lambda j: len(enc[j]))
    for c in range(0, len(order), batch):
        idx = order[c:c + batch]
        seqs = [[tok.eos_token_id] + enc[j][:1023] for j in idx]
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), tok.eos_token_id, dtype=torch.long)
        attn = torch.zeros((len(seqs), T), dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, :len(s)] = torch.tensor(s)
            attn[b, :len(s)] = 1
        ids, attn = ids.to(device), attn.to(device)
        logits = model(input_ids=ids, attention_mask=attn).logits.float()
        nll = torch.nn.functional.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
        nll = (nll * attn[:, 1:]).sum(1)
        for b, j in enumerate(idx):
            out[j] = (float(nll[b]), len(seqs[b]) - 1)
    return out


def ppl_stats(nll):
    x = [(s, n) for s, n in nll if n > 0]
    per = np.exp([s / n for s, n in x])
    return {"ppl_mean": float(per.mean()), "ppl_median": float(np.median(per)),
            "ppl_corpus": float(math.exp(sum(s for s, _ in x) / sum(n for _, n in x))), "scored": len(x),
            "empty": len(nll) - len(x)}


def kl_both(texts, ref_counts):
    c = pd.Series([w for t in texts for w in tokens(t)]).value_counts()
    vocab = sorted(set(c.index) | set(ref_counts.index))
    p, q = c.reindex(vocab, fill_value=0).to_numpy(float), ref_counts.reindex(vocab, fill_value=0).to_numpy(float)
    fwd, rev = ES.kl_bits(p, q), ES.kl_bits(q, p)
    return {"dkl_ref_bits": fwd, "dkl_ref_nats": fwd * LN2, "dkl_rev_bits": rev, "dkl_rev_nats": rev * LN2}


def part1(sets, device):
    msgs = {"real": [u for _, us in sets[SEQ]["real"] for u in us],
            **{s: [u for _, us in sets[SEQ][s] for u in us] for s in SOURCES[SEQ]}}
    ref = pd.Series([w for d in sft.load_dialogs("train") for u in d["utterances"] for w in tokens(u)]).value_counts()
    rows = {k: {"messages": len(v), **kl_both(v, ref)} for k, v in msgs.items()}
    for name, label in (("gpt2-medium", "medium"), ("gpt2-large", "large")):
        tok = AutoTokenizer.from_pretrained(name)
        lm = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
        for k, v in msgs.items():
            rows[k] |= {f"{label}_{m}": x for m, x in ppl_stats(nll_per_message(lm, tok, v, device)).items()}
        del lm
        torch.cuda.empty_cache()
        print(f"Part 1 PPL {name} done", flush=True)
    df = pd.DataFrame(rows).T
    df.index.name = "source"
    return df


# ---------------------------------------------------------------- Part 2

def attacks(g, setting_key, s_index, seed, rng):
    """eval_security.main's per-(length, source) block: S1, S2, S4 distinguishing, advantage and key guessing."""
    y = (g["kind"] == "decoy").to_numpy(int)
    sc, res, kg = g[["turns", "scheme", "kind", "dialog"]].copy(), {}, []
    for att, cols in ES.FEATURES.items():
        pr = ES.oof_proba(g[cols].to_numpy(float), y, seed)
        sc[att] = pr
        res[att] = ES.distinguish(y, pr, rng)
        res[att] |= ES.advantage_ci(y, pr, np.random.default_rng([seed, setting_key, s_index, list(ES.FEATURES).index(att)]))
        ranks = ES.key_guessing(1 - pr[y == 0], 1 - pr[y == 1], seed)
        res[att] |= {"s1": float(np.mean(ranks == 1)), "s10": float(np.mean(ranks <= 10)), "mrr": float(np.mean(1 / ranks))}
        kg += [{"turns": setting_key, "scheme": g["scheme"].iloc[0], "attacker": att, "dialog": d, "rank": int(r)}
               for d, r in zip(g.loc[y == 0, "dialog"], ranks)]
    return res, sc, kg


def encodable_single():
    b2 = pd.read_csv(OUT_DIR / "capacity" / "b2_test.csv")
    return {f"{d}|{t}" for d, t, s in zip(b2["dialog"], b2["turn"], b2["status"]) if s == "ok"}


def level0(setting, s):
    d = pd.read_csv(decoy_dir(setting, s) / "decoy.csv")
    return {"messages": len(d), **{f"{c}_pct": 100 * d[c].mean() for c in ("truncated", "non_canonical", "non_normalized",
                                                                           "empty", "rejectable")},
            "sequence_rejectable_pct": 100 * d.groupby("dialog")["rejectable"].any().mean()}


# ---------------------------------------------------------------- summary

def fmt(x, ci):
    return f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def summary(p1, res, kl, feats, sources, n_class, lv, temps, seed_bits):
    rec = {s: json.loads((OUT_DIR / "recovery" / s / "report.json").read_text(encoding="utf-8")) for s in SOURCES[SEQ]}
    b2v = json.loads((OUT_DIR / "capacity" / "b2.json").read_text(encoding="utf-8"))
    b2t = json.loads((OUT_DIR / "capacity" / "b2_test.json").read_text(encoding="utf-8"))
    data = json.loads((OUT_DIR / "data_report.json").read_text(encoding="utf-8"))
    h = sum(1 / i for i in range(1, ES.N_CAND + 1)) / ES.N_CAND
    names = {"S1": "A_stat (S1)", "S2": "A_PPL (S2)", "S4": "A_DTE (S4)"}
    L = ["# CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite", "",
         "Dataset of Liu et al. (NaNA 2025, baseline B2). Choices where Liu is silent: docs/cord19_assumptions.md.", "",
         f"- Data: {data['splits']['test']['abstracts']} test abstracts × 8 sentences (sequence setting) and "
         f"{data['single_test']['messages']} single test sentences; reference corpus for DKL = the "
         f"{data['splits']['train']['sentences']:,} CORD-19 train sentences.",
         f"- Schemes: A1, A2, A4 = Qwen2.5-0.5B + {ADAPTER} (CORD-19 train, r = 16, lr 1e-4), k = 2, G = 10, spaCy; "
         "B2 = gpt2-medium, SAAC δ = 0.01, no context.",
         "- DTE temperature: " + ", ".join(f"{s} {temps[s]:.4f}" for s in SOURCES[SEQ]) +
         f" (T* on CORD-19 validation; B2 at T = 1). Seed length {seed_bits} bits for all schemes.",
         "- Not applicable: FED and the lexical long-range measure (they measure dialogue, not abstract sentences).", "",
         "## Exact recovery (test)", "",
         "100 test sequences per scheme (seed 42); B2 encodes each message on its own; A1 and B2 also 100 single "
         "messages; fresh-process decode of 20 sequences.", "",
         "| Scheme | Messages | Encoded | Exact recovery % | Rejected (SAAC) | Single: encoded / exact % | Fresh process identical |",
         "|---|---|---|---|---|---|---|"]
    for s, r in rec.items():
        q, si = r["parts"]["sequence"], r["parts"].get("single")
        L.append(f"| {s} | {q['messages']} | {q['encoded']} | {q['exact_recovery_pct']:.1f} | "
                 f"{q['rejected_out_of_support']} ({q['rejected_out_of_support_pct']:.1f}%) | "
                 + (f"{si['encoded']} / {si['exact_recovery_pct']:.1f}" if si else "–") +
                 f" | {r['cross_process']['identical']}/{r['cross_process']['sequences']} |")
    L += ["", "## SAAC rejection rate (B2)", "",
          "Share of real messages outside the SAAC-truncated distribution (gpt2-medium, δ = 0.01): no seed encodes them.", "",
          "| Data | Messages | Rejected | Rejected % | Sequences fully encodable % |", "|---|---|---|---|---|",
          f"| DailyDialog validation ({DD_SAAC['source']}) | {DD_SAAC['messages']} | "
          f"{round(DD_SAAC['messages'] * DD_SAAC['rejected_pct'] / 100)} | {DD_SAAC['rejected_pct']:.1f} | 80.0 |"]
    for name, b in (("CORD-19 validation", b2v), ("CORD-19 test", b2t)):
        rej = b["status"].get("out_of_support", 0)
        L.append(f"| {name} | {b['messages']} | {rej} | {100 * rej / b['messages']:.1f} | {b['dialog_in_support_pct']:.1f} |")

    L += ["", "## Part 1: Liu et al.'s metrics", "",
          "Messages: wrong-key decoys of the sequence setting (478 × 8, pooled) per scheme; real = the 3,824 test "
          "messages. PPL: each message alone after <|endoftext|>; mean and median of per-message PPL, and corpus PPL exp(sum NLL / sum tokens) (one-token decoys such as \"=\" have very high per-message PPL). DKL: unigram "
          "words vs the CORD-19 train sentences, add-one smoothing; ‖ ref = D_KL(messages ‖ reference), ref ‖ = "
          "D_KL(reference ‖ messages).", "",
          "| Source | PPL gpt2-medium (mean / median / corpus) | PPL gpt2-large (mean / median / corpus) | DKL ‖ ref (nats / bits) | DKL ref ‖ (nats / bits) |",
          "|---|---|---|---|---|",
          f"| Liu et al. 2025, SAAC (reported) | {LIU['ppl']:.2f} | – | {LIU['dkl']:.4f} (unit and direction not stated) | |"]
    for k in ["B2", "A1", "A2", "A4", "real"]:
        r = p1.loc[k]
        L.append(f"| {'real test (floor)' if k == 'real' else k + (' (ours)' if k == 'B2' else '')} | "
                 f"{r['medium_ppl_mean']:.2f} / {r['medium_ppl_median']:.2f} / {r['medium_ppl_corpus']:.2f} | "
                 f"{r['large_ppl_mean']:.2f} / {r['large_ppl_median']:.2f} / {r['large_ppl_corpus']:.2f} | "
                 f"{r['dkl_ref_nats']:.4f} / {r['dkl_ref_bits']:.4f} | "
                 f"{r['dkl_rev_nats']:.4f} / {r['dkl_rev_bits']:.4f} |")
    b = p1.loc["B2"]
    cands = {"D_KL(decoy ‖ ref), nats": b["dkl_ref_nats"], "D_KL(decoy ‖ ref), bits": b["dkl_ref_bits"],
             "D_KL(ref ‖ decoy), nats": b["dkl_rev_nats"], "D_KL(ref ‖ decoy), bits": b["dkl_rev_bits"]}
    close = min(cands, key=lambda k: abs(cands[k] - LIU["dkl"]))
    L += ["", f"Comparable to Liu's PPL 71.82: the gpt2-medium column (Liu's GPT-2 345M is gpt2-medium); Liu does not "
          "state whether the PPL is per message or corpus-level. Of the four DKL variants for B2, the closest to Liu's "
          f"2.6955 is {close} ({cands[close]:.4f}).",
          "Empty decoy messages (not scored for PPL): " + ", ".join(f"{k} {int(p1.loc[k, 'medium_empty'])}" for k in
                                                                    ["B2", "A1", "A2", "A4"]) + "."]

    L += ["", "## Part 2: attack suite", "",
          "Label 1 = decoy, 0 = real, balanced classes. A_stat, A_PPL, A_DTE: logistic regression on standardized "
          "features, 5-fold stratified CV (seed 42), out-of-fold scores; 95% bootstrap CIs (1000 resamples). Ideal: "
          "AUC = accuracy = 0.5.",
          "- A_stat (S1): " + ", ".join(ES.FEATURES["S1"]),
          f"- A_PPL (S2): log-perplexity of the message tokens under {ES.FLUENCY_LM}, transcript \"A: ...\\nB: ...\"",
          "- A_KL (S3): corpus-level unigram KL (bits) between real and decoy, against a permutation null",
          "- A_DTE (S4): bits per message and per token under the attacked scheme's model, context and temperature; B2 "
          "scored under gpt2-medium without SAAC truncation (as in eval_security.py)",
          f"Key guessing: each real item plus {ES.N_CAND - 1} decoys of the same source, ranked by out-of-fold P(real); "
          f"ties count against the attacker. Random: S@1 = {1 / ES.N_CAND:.2f}, S@10 = {10 / ES.N_CAND:.2f}, MRR = {h:.3f}.", ""]
    for t, title in ((SINGLE, "Single-message setting"), (SEQ, "Sequence setting (8 sentences)")):
        srcs = sources[t]
        L += [f"## {title}", "", "Items per class: " + ", ".join(f"{s} {n_class[t, s]}" for s in srcs), "",
              "### Distinguishing", "",
              "| Source | " + " | ".join(f"{names[x]} AUC | {names[x]} accuracy" for x in ES.FEATURES) + " |",
              "|---|" + "---|---|" * len(ES.FEATURES)]
        L += [f"| {s} | " + " | ".join(f"{fmt(res[t, s, x]['auc'], res[t, s, x]['auc_ci'])} | "
                                       f"{fmt(res[t, s, x]['acc'], res[t, s, x]['acc_ci'])}" for x in ES.FEATURES) + " |"
              for s in srcs]
        L += ["", "### Adversarial advantage", "",
              "Balanced accuracy and advantage = TPR - FPR at threshold 0.5 (= 2 × balanced accuracy - 1); maximum "
              "advantage = max over thresholds (Youden, an upper bound). 95% bootstrap CIs. Ideal: 0.5, 0, 0.", "",
              "| Source | " + " | ".join(f"{names[x]} balanced acc. | {names[x]} advantage | {names[x]} max advantage"
                                       for x in ES.FEATURES) + " |",
              "|---|" + "---|---|---|" * len(ES.FEATURES)]
        L += [f"| {s} | " + " | ".join(" | ".join(fmt(res[t, s, x][k], res[t, s, x][k + "_ci"]) for k in ("ba", "adv", "adv_max"))
                                       for x in ES.FEATURES) + " |" for s in srcs]
        L += ["", "### A_KL (S3) divergence (bits)", "",
              "Observed D_KL vs its null (real and decoy items pooled, labels permuted 1000 times, group sizes fixed; "
              "p = (1 + #null ≥ observed) / 1001). Noise floor: D_KL between two random halves of the real items.", "",
              "| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {s} | {kl[t, s]['rd']:.3f} | {kl[t, s]['rd_null95']:.3f} | {kl[t, s]['rd_p']:.4f} | {kl[t, s]['dr']:.3f} | "
              f"{kl[t, s]['dr_null95']:.3f} | {kl[t, s]['dr_p']:.4f} | {kl[t, s]['floor']:.3f} |" for s in srcs]
        L += ["", f"### Key guessing (N = {ES.N_CAND})", "",
              "| Source | " + " | ".join(f"{names[x]} S@1 | {names[x]} S@10 | {names[x]} MRR" for x in ES.FEATURES) + " |",
              "|---|" + "---|---|---|" * len(ES.FEATURES),
              "| random | " + " | ".join(f"{1 / ES.N_CAND:.3f} | {10 / ES.N_CAND:.3f} | {h:.3f}" for _ in ES.FEATURES) + " |"]
        L += [f"| {s} | " + " | ".join(f"{res[t, s, x]['s1']:.3f} | {res[t, s, x]['s10']:.3f} | {res[t, s, x]['mrr']:.3f}"
                                       for x in ES.FEATURES) + " |" for s in srcs]
        L += ["", "### Model-free rejection of decoys (%)", "",
              "| Source | Messages | Truncated | Non-canonical | Non-normalized | Empty | Rejectable messages | Rejectable "
              + ("sequences" if t == SEQ else "items") + " |", "|---|---|---|---|---|---|---|---|"]
        L += [f"| {s} | {lv[t, s]['messages']} | {lv[t, s]['truncated_pct']:.1f} | {lv[t, s]['non_canonical_pct']:.1f} | "
              f"{lv[t, s]['non_normalized_pct']:.1f} | {lv[t, s]['empty_pct']:.1f} | {lv[t, s]['rejectable_pct']:.1f} | "
              f"{lv[t, s]['sequence_rejectable_pct']:.1f} |" for s in SOURCES[t]]
        L += ["", "### A_DTE inputs: mean bits per message (real / decoy) and fallback tokens", "",
              "| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |",
              "|---|---|---|---|---|---|"]
        for s in srcs:
            g = feats[t, s].groupby("kind")
            m, fb = g[["bits_per_msg", "bits_per_token"]].mean(), g["fallback_tokens"].sum()
            L.append(f"| {s} | {m.loc['real', 'bits_per_msg']:.2f} | {m.loc['decoy', 'bits_per_msg']:.2f} | "
                     f"{m.loc['real', 'bits_per_token']:.3f} | {m.loc['decoy', 'bits_per_token']:.3f} | "
                     f"{int(fb['real'])} / {int(fb['decoy'])} |")
        if t == SINGLE:
            L += ["", f"Sensitivity row \"{SENS}\": real side restricted to the {n_class[t, SENS]} single test messages "
                  "inside the SAAC support, against the same number of B2 decoys (the first ones of the pool)."]
        L.append("")
    L += ["## Assumptions (details in docs/cord19_assumptions.md)", "",
          "- Subset: CORD-19 2022-06-02 metadata.csv abstracts, ≥ 2020, COVID-19 / SARS-CoV-2 / 2019-nCoV in title or "
          "abstract, English by heuristic, deduplicated by abstract.",
          "- Messages: spaCy sentences, section labels removed, DailyDialog normalization, 8–40 words; sequences = 8 "
          "consecutive kept sentences of one abstract; splits by abstract in the DailyDialog proportions.",
          "- Transcript format unchanged from DailyDialog (conversation header, A:/B: tags), which does not match "
          "abstract sentences.",
          "- PPL: gpt2-medium is Liu's model; scored per message after <|endoftext|>. DKL: unigram words, add-one "
          "smoothing, reference = CORD-19 train sentences. Liu states neither.",
          "- B2: SAAC-rejected messages cannot be encoded; the attacks use all real messages (as on DailyDialog), plus "
          "the encodable-only sensitivity row in the single-message setting.",
          f"- T* chosen on CORD-19 validation with 100 decoys per T; seed length {seed_bits} bits (every validation "
          "message fits for every scheme).", ""]
    (OUT_DIR / "summary.md").write_text("\n".join(L), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None, help="items per set (smoke tests)")
    a = p.parse_args()
    check_disk()
    use_cord19()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    sb = json.loads((OUT_DIR / "seed_bits.json").read_text(encoding="utf-8"))
    temps = {k: float(v) for k, v in (x.split("=") for x in sb["tstar"].split(","))} | {"B2": 1.0}
    ES.SCHEMES = {**{v: {"model": "Qwen/Qwen2.5-0.5B", "adapter": ADAPTER, "variant": v} for v in ("A1", "A2", "A4")},
                  "B2": {"model": "gpt2-medium", "adapter": None, "variant": "B2"}}
    sets = load_sets(a.limit)

    if (OUT / "part1.csv").exists():
        p1 = pd.read_csv(OUT / "part1.csv", index_col="source")
    else:
        p1 = part1(sets, a.device)
        p1.to_csv(OUT / "part1.csv")

    cache = OUT / "features.csv"
    if cache.exists():
        feats_all = pd.read_csv(cache, dtype={"dialog": str})
    else:
        parts = []
        for t, srcs in SOURCES.items():
            ns = argparse.Namespace(sources=srcs, temperature=temps)
            parts.append(ES.compute_features(ns, {t: sets[t]}, a.device))
        feats_all = pd.concat(parts, ignore_index=True)
        feats_all.to_csv(cache, index=False)
    print(f"features ready ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    rng = np.random.default_rng(a.seed)
    res, kl, score_rows, kg_rows, feats, n_class, lv = {}, {}, [], [], {}, {}, {}
    enc = encodable_single()
    sources = {SINGLE: SOURCES[SINGLE] + [SENS], SEQ: SOURCES[SEQ]}
    for t in (SINGLE, SEQ):
        for i, s in enumerate(sources[t]):
            if s == SENS:
                g = feats_all[(feats_all["turns"] == t) & (feats_all["scheme"] == "B2")]
                real = g[(g["kind"] == "real") & g["dialog"].isin(enc)]
                n = len(real)
                dec = g[g["kind"] == "decoy"].iloc[:n]
                g = pd.concat([real, dec]).assign(scheme=SENS)
                real_set = [x for x in sets[t]["real"] if x[0] in enc]
                dec_set = sets[t]["B2"][:n]
            else:
                g = feats_all[(feats_all["turns"] == t) & (feats_all["scheme"] == s)]
                real_set, dec_set = sets[t]["real"], sets[t][s]
            g = g.reset_index(drop=True)
            feats[t, s], n_class[t, s] = g, int((g["kind"] == "real").sum())
            r, sc, kg = attacks(g, t, i, a.seed, rng)
            for att, v in r.items():
                res[t, s, att] = v
            score_rows.append(sc)
            kg_rows += kg
            kl[t, s] = ES.divergence(real_set, dec_set, np.random.default_rng([a.seed, t, i]))
        for s in SOURCES[t]:
            lv[t, s] = level0(t, s)

    pd.concat(score_rows).to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(kg_rows).to_csv(OUT / "kg.csv", index=False)
    dist = []
    for (t, s, att), r in res.items():
        row = {"setting": "single" if t == SINGLE else "sequence", "scheme": s, "attacker": att}
        for k, v in r.items():
            if k.endswith("_ci"):
                row[k[:-3] + "_lo"], row[k[:-3] + "_hi"] = v
            else:
                row[k] = v
        dist.append(row)
    pd.DataFrame(dist).to_csv(OUT / "distinguish.csv", index=False)
    pd.DataFrame([{"setting": "single" if t == SINGLE else "sequence", "scheme": s, **v} for (t, s), v in kl.items()]
                 ).to_csv(OUT / "divergence.csv", index=False)
    summary(p1, res, kl, feats, sources, n_class, lv, temps, sb["seed_bits"])
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
