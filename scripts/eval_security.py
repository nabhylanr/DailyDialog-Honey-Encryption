"""Security evaluation (RQ2, security part of RQ3): distinguishing and key-guessing attacks on wrong-key decoys.

Attackers follow the three strategies of Liu et al. (2025) plus one that knows the scheme (Kerckhoffs; Juels &
Ristenpart 2014). Every attacker sees one candidate dialog at a time; label 1 = decoy, 0 = real, balanced classes.

- S1 statistics: words per turn, distinct-1, distinct-2, share of turns ending in "?", mean word length (characters),
  punctuation share of non-space characters.
- S2 fluency: log-perplexity under gpt2-large (independent LM) of the transcript "A: ...\\nB: ...", NLL averaged over
  the message tokens only (speaker tags and newlines excluded).
- S3 divergence: KL between the unigram distributions (lowercase [a-z']+) of real and decoy dialogs per source,
  add-one smoothing over the joint vocabulary, both directions, 95% CI from 1000 bootstrap resamples of dialogs. Not a
  per-candidate attacker, so it is not used for key guessing.
- S4 DTE likelihood: mean bits per message and per token of the candidate under the attacked scheme's model and
  context, the context built from the candidate's own earlier turns (what an attacker can do). Bits use the DTE's
  message mask and 2^-32 quantization (src/dte.py) on logits from one forward pass per message instead of the
  token-by-token cache loop; on sample real and decoy dialogs (A4, B2) they match DTE.encode bits within 0.001 bit. A token the mask excludes
  (possible only in decoys) is scored under the unmasked distribution and counted in fallback_tokens. B2 is scored
  under gpt2-medium without SAAC truncation, which approximates its true DTE distribution.

S1, S2 and S4 are logistic regressions on standardized features with 5-fold stratified CV (seed 42); scaler and model
are fit on the training folds only, and every reported score is out-of-fold. Distinguishing: ROC-AUC and accuracy
(threshold 0.5) with 95% bootstrap CIs (1000 resamples); ideal 0.5. Adversarial advantage: TPR - FPR at threshold 0.5
(= 2 x balanced accuracy - 1; ideal 0) and its maximum over thresholds (Youden, an upper bound). Key guessing: for each real dialog, the candidates
are it and 99 decoys of the same source drawn from the pool (seed 42 + index); decoys do not depend on the plaintext
since wrong-key seeds are uniform, so a shared pool is valid. Candidates are ranked by out-of-fold P(real), ties
counted against the attacker, assuming all candidate keys are equally likely.

Real dialogs are exactly the ones FED scored at that length (scores_conditional.csv, source real), cut to that length.

    python scripts/eval_security.py                      # all sources, 8 and 10 turns
    python scripts/eval_security.py --limit 20 --out outputs/security_smoke

Writes <out>/features.csv (cache of per-dialog features; delete it to recompute), scores.csv, kg.csv,
distinguish.csv (AUC, accuracy, balanced accuracy, advantage TPR - FPR at 0.5 and maximum advantage, with CIs) and
summary.md.
"""
import argparse
import json
import math
import random
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForCausalLM, AutoTokenizer

from context import DialogueState, variants
from dailydialog import PROCESSED_DIR, message_text
from dte import MessageVocab
from graph import EXTRACTORS
from lexical_longrange import RUNS, tokens
from lora import load_model
from sft import batches, collate

ADAPTER = "outputs/runs/lora_base_r16_lr0.0001"
# Attacked scheme -> model, adapter and DialogueState variant used by S4. B1 is added here once it exists.
SCHEMES = {
    **{v: {"model": "Qwen/Qwen2.5-0.5B", "adapter": ADAPTER, "variant": v} for v in ("A1", "A2", "A3", "A4")},
    "B2": {"model": "gpt2-medium", "adapter": None, "variant": "B2"},
}
FEATURES = {
    "S1": ["words", "distinct_1", "distinct_2", "question", "word_len", "punct"],
    "S2": ["logppl"],
    "S4": ["bits_per_msg", "bits_per_token"],
}
PRECISION = 32
N_CAND = 100
FLUENCY_LM = "gpt2-large"


# ---------------------------------------------------------------- data

def load_sets(turns, sources, limit, decoys=None):
    """{"real": [(id, utterances)], source: [(id, utterances)]} for one length; `decoys` maps a source to its own file."""
    run, files = RUNS[turns]
    ids = pd.read_csv(ROOT / run / "scores_conditional.csv", dtype={"dialog": str})
    ids = ids.loc[ids["source"] == "real", "dialog"].tolist()
    with open(PROCESSED_DIR / "dialogs_test.jsonl", encoding="utf-8") as f:
        real = {d["id"]: d["utterances"] for d in map(json.loads, f)}
    out = {"real": [(i, real[i][:turns]) for i in ids]}
    decoys = decoys or {}
    paths = [(ROOT / run / name, [s for s in sources if s not in decoys]) for name in files]
    paths += [(ROOT / path, [s]) for s, path in decoys.items() if s in sources]
    for path, want in paths:
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                if r["variant"] in want:
                    out.setdefault(r["variant"], []).append((str(r["dialog"]), r["utterances"]))
    for k, v in out.items():
        if any(len(u) != turns for _, u in v):
            sys.exit(f"{run}: a {k} dialog does not have {turns} turns")
    return {k: v[:limit] for k, v in out.items()}


# ---------------------------------------------------------------- S1

def s1(utterances):
    toks = [tokens(u) for u in utterances]
    words = [w for t in toks for w in t]
    bigrams = [b for t in toks for b in zip(t, t[1:])]
    chars = [c for u in utterances for c in u if not c.isspace()]
    return {"words": len(words) / len(toks), "distinct_1": len(set(words)) / max(len(words), 1),
            "distinct_2": len(set(bigrams)) / max(len(bigrams), 1),
            "question": float(np.mean([u.rstrip().endswith("?") for u in utterances])),
            "word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
            "punct": sum(c in string.punctuation for c in chars) / max(len(chars), 1)}


# ---------------------------------------------------------------- S2

@torch.no_grad()
def s2_logppl(model, tok, utterances, device, window=1024, stride=512):
    """Mean NLL (nats) of the message tokens of "A: t1\\nB: t2\\n..." under a causal LM, sliding window if too long."""
    ids, target = [tok.eos_token_id], [False]
    for i, u in enumerate(utterances):
        for seg, is_msg in ((f"{'AB'[i % 2]}:", False), (f" {u}", True), ("\n", False)):
            t = tok.encode(seg)
            ids += t
            target += [is_msg] * len(t)
    ids, target = torch.tensor(ids, device=device), torch.tensor(target, device=device)
    total, n, start = 0.0, 0, 1  # positions [start, end) are scored in this window
    while start < len(ids):
        end = min(start + stride if len(ids) > window else len(ids), len(ids))
        lo = max(0, end - window)
        logits = model(input_ids=ids[lo:end][None]).logits[0].float()
        pos = torch.arange(start, end, device=device)
        nll = torch.nn.functional.cross_entropy(logits[pos - 1 - lo], ids[pos], reduction="none")
        keep = target[pos]
        total += float(nll[keep].sum())
        n += int(keep.sum())
        start = end
    return total / max(n, 1)


# ---------------------------------------------------------------- S4

class Memo:
    """Graph extractor with a cache: the same texts recur across variants."""

    def __init__(self, ext):
        self.ext, self.cache = ext, {}

    def __call__(self, text):
        if text not in self.cache:
            self.cache[text] = self.ext(text)
        return self.cache[text]


def s4_examples(dialogs, tok, variant, extractor):
    """One (prompt, canonical message ids) example per turn, the prompt built from the candidate's own history."""
    out = []
    for key, utts in dialogs:
        st = DialogueState(variant, tok, extractor, max_entities=10)
        for i, text in enumerate(utts):
            out.append({"key": key, "turn": i, "prompt": st.prompt_ids(), "msg": tok.encode(message_text(text))})
            st.append(text)
    return out


def s4_bits(model, tok, examples, device, temperature=1.0, max_tokens=8192, chunk=256):
    """(bits, fallback tokens) per example: quantized DTE frequencies of the message tokens given the prompt."""
    per_token = s4_token_bits(model, tok, examples, device, temperature, max_tokens, chunk)
    bits, fallback = [0.0] * len(examples), [0] * len(examples)
    for j, toks in enumerate(per_token):
        for bi, ok in toks:  # summed in message order, as before
            bits[j] += bi
            fallback[j] += not ok
    return bits, fallback


@torch.no_grad()
def s4_token_bits(model, tok, examples, device, temperature=1.0, max_tokens=8192, chunk=256):
    """Per example, [(bits, inside the mask)] for each message token in order (see s4_bits)."""
    vocab = MessageVocab(tok, model.get_output_embeddings().weight.shape[0])
    first = torch.tensor(vocab.first, device=device)
    allowed = torch.tensor(vocab.allowed, device=device)
    base = model.model if hasattr(model, "model") else model.transformer
    total = 1 << PRECISION
    out = [[] for _ in examples]
    for idx in batches(examples, max_tokens):
        ids, attn, target = collate(examples, idx, tok.eos_token_id, device)
        hidden = base(input_ids=ids, attention_mask=attn).last_hidden_state
        pred = target[:, 1:]
        h, tgt = hidden[:, :-1][pred], ids[:, 1:][pred]
        row = pred.nonzero()[:, 0]
        # message position of each predicted token: 0 for the first message token of its sequence
        starts = torch.tensor([len(examples[j]["prompt"]) - 1 for j in idx], device=device)
        pos = pred.nonzero()[:, 1] - starts[row]
        for c in range(0, len(tgt), chunk):  # float64 over the vocabulary is large; a few hundred positions at a time
            sl = slice(c, c + chunk)
            logits, t = model.lm_head(h[sl]).float(), tgt[sl]
            if temperature != 1.0:  # same order as DTE._code: float32 logits / T, then float64
                logits = logits / temperature
            logits = logits.double()
            mask = torch.where((pos[sl] == 0)[:, None], first[None], allowed[None])
            inside = mask.gather(1, t[:, None])[:, 0]
            mask = torch.where(inside[:, None], mask, torch.ones_like(mask))  # fallback: unmasked distribution
            p = torch.softmax(logits.masked_fill(~mask, -math.inf), 1)
            m = mask.sum(1, keepdim=True)
            f = torch.where(mask, torch.floor(p * (total - m)) + 1, torch.zeros_like(p))
            top = f.argmax(1)
            ft = f.gather(1, t[:, None])[:, 0] + torch.where(top == t, total - f.sum(1), torch.zeros_like(f[:, 0]))
            for r, bi, ok in zip(row[sl].tolist(), (PRECISION - torch.log2(ft)).tolist(), inside.tolist()):
                out[idx[r]].append((bi, ok))
    return out


# ---------------------------------------------------------------- features

def compute_features(a, sets_by_len, device):
    rows = []  # one per (turns, scheme, kind, dialog); real dialogs repeat under each scheme for S4
    for t, sets in sets_by_len.items():
        for s in a.sources:
            for kind, data in (("real", sets["real"]), ("decoy", sets[s])):
                for key, utts in data:
                    rows.append({"turns": t, "scheme": s, "kind": kind, "dialog": key, **s1(utts)})
    df = pd.DataFrame(rows)

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(FLUENCY_LM)
    lm = AutoModelForCausalLM.from_pretrained(FLUENCY_LM).to(device).eval()
    ppl = {}
    for t, sets in sets_by_len.items():
        for name, data in sets.items():
            for key, utts in data:
                ppl[t, name, key] = s2_logppl(lm, tok, utts, device)
    df["logppl"] = [ppl[r.turns, "real" if r.kind == "real" else r.scheme, r.dialog] for r in df.itertuples()]
    del lm
    torch.cuda.empty_cache()
    print(f"S2 done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    vs, ext = variants(2), Memo(EXTRACTORS["spacy"]())
    by_model = {}
    for s in a.sources:
        by_model.setdefault((SCHEMES[s]["model"], SCHEMES[s]["adapter"]), []).append(s)
    for (model_name, adapter), group in by_model.items():
        tok = AutoTokenizer.from_pretrained(model_name)
        model = load_model(model_name, None if adapter is None else str(ROOT / adapter), device=device)
        for s in group:
            for t, sets in sets_by_len.items():
                t1 = time.perf_counter()
                for kind, data in (("real", sets["real"]), ("decoy", sets[s])):
                    ex = s4_examples(data, tok, vs[SCHEMES[s]["variant"]], ext)
                    bits, fb = s4_bits(model, tok, ex, device, a.temperature.get(s, 1.0))
                    agg = {}
                    for e, b, f in zip(ex, bits, fb):
                        x = agg.setdefault(e["key"], [0.0, 0, 0, 0])
                        x[0] += b
                        x[1] += 1
                        x[2] += len(e["msg"])
                        x[3] += f
                    sel = (df["turns"] == t) & (df["scheme"] == s) & (df["kind"] == kind)
                    df.loc[sel, "bits_per_msg"] = [agg[k][0] / agg[k][1] for k in df.loc[sel, "dialog"]]
                    df.loc[sel, "bits_per_token"] = [agg[k][0] / agg[k][2] for k in df.loc[sel, "dialog"]]
                    df.loc[sel, "fallback_tokens"] = [agg[k][3] for k in df.loc[sel, "dialog"]]
                print(f"S4 {s} {t} turns done ({(time.perf_counter() - t1) / 60:.1f} min)", flush=True)
        del model
        torch.cuda.empty_cache()
    return df


# ---------------------------------------------------------------- attacks

def oof_proba(X, y, seed):
    """Out-of-fold P(decoy); scaler and model are fit on the training folds only."""
    p = np.full(len(y), np.nan)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        assert not set(tr) & set(te)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def boot_ci(fn, n, rng, B=1000):
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        try:
            vals.append(fn(i))
        except ValueError:  # one class only
            pass
    return [float(np.quantile(vals, .025)), float(np.quantile(vals, .975))]


def distinguish(y, p, rng):
    auc = roc_auc_score(y, p)
    acc = float(np.mean((p >= .5) == y))
    return {"auc": auc, "auc_ci": boot_ci(lambda i: roc_auc_score(y[i], p[i]), len(y), rng),
            "acc": acc, "acc_ci": boot_ci(lambda i: float(np.mean((p[i] >= .5) == y[i])), len(y), rng)}


def advantage(y, p):
    """Balanced accuracy and advantage TPR - FPR at threshold 0.5, and the maximum advantage over thresholds (Youden)."""
    tpr, fpr = np.mean(p[y == 1] >= .5), np.mean(p[y == 0] >= .5)
    f, t, _ = roc_curve(y, p)
    return [float((tpr + 1 - fpr) / 2), float(tpr - fpr), float(np.max(t - f))]


def advantage_ci(y, p, rng, B=1000):
    """advantage() with 95% bootstrap CIs (candidates resampled as in boot_ci, one draw for all three values)."""
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(advantage(y[i], p[i]))
    lo, hi = np.quantile(vals, [.025, .975], axis=0)
    return {k: v for j, n in enumerate(("ba", "adv", "adv_max"))
            for k, v in ((n, advantage(y, p)[j]), (n + "_ci", [float(lo[j]), float(hi[j])]))}


def key_guessing(real_score, decoy_score, seed):
    """Rank of each real dialog among itself and N_CAND - 1 pool decoys, by P(real); ties count against the attacker."""
    ranks = []
    for j, r in enumerate(real_score):
        pool = random.Random(seed + j).sample(range(len(decoy_score)), min(N_CAND - 1, len(decoy_score)))
        ranks.append(1 + int(np.sum(decoy_score[pool] >= r)))
    return np.array(ranks)


def kl_bits(p_counts, q_counts):
    p = (p_counts + 1) / (p_counts + 1).sum()
    q = (q_counts + 1) / (q_counts + 1).sum()
    return float(np.sum(p * np.log2(p / q)))


def divergence(real, decoy, rng, B=1000):
    """Corpus-level KL(real || decoy) and KL(decoy || real) of unigram distributions, against a null distribution.

    Null: real and decoy dialogs pooled and relabeled at random B times with the group sizes fixed; p = (1 + #null >=
    observed) / (1 + B). Noise floor: KL between two random equal halves of the real dialogs, mean over B splits.
    """
    cr = [pd.Series(tokens(" ".join(u))).value_counts() for _, u in real]
    cd = [pd.Series(tokens(" ".join(u))).value_counts() for _, u in decoy]
    vocab = sorted(set().union(*[c.index for c in cr + cd]))
    M = lambda cs: np.stack([c.reindex(vocab, fill_value=0).to_numpy(float) for c in cs])
    R, D = M(cr), M(cd)
    pool, nr = np.vstack([R, D]), len(R)
    out = {}
    for k, (a, b) in {"rd": (R, D), "dr": (D, R)}.items():
        out[k] = kl_bits(a.sum(0), b.sum(0))
    null = {"rd": [], "dr": []}
    for _ in range(B):
        perm = rng.permutation(len(pool))
        r, d = pool[perm[:nr]].sum(0), pool[perm[nr:]].sum(0)
        null["rd"].append(kl_bits(r, d))
        null["dr"].append(kl_bits(d, r))
    for k, v in null.items():
        v = np.array(v)
        out[k + "_null95"] = float(np.quantile(v, .95))
        out[k + "_p"] = float((1 + np.sum(v >= out[k])) / (1 + B))
    halves = []  # same joint vocabulary as the observed KL, so the smoothing is comparable
    for _ in range(B):
        perm = rng.permutation(nr)
        halves.append(kl_bits(R[perm[:nr // 2]].sum(0), R[perm[nr // 2:2 * (nr // 2)]].sum(0)))
    out["floor"] = float(np.mean(halves))
    return out


def level0(turns, sources, decoys=None):
    """dialog_rejectable_pct per source from the decoy reports, weighted by dialogs when a set was merged."""
    dirs = {8: [("outputs/fed_final/decoys_a", 300), ("outputs/fed_final/decoys_a_extra", 178),
                ("outputs/fed_final/decoys_b2", 300), ("outputs/fed_final/decoys_b2_extra", 178)],
            10: [("outputs/fed_t10/decoys_a", 322), ("outputs/fed_t10/decoys_b2", 322)]}[turns]
    decoys = decoys or {}
    dirs = [(d, n, [s for s in sources if s not in decoys]) for d, n in dirs]
    dirs += [(Path(path).parent, 1, [s]) for s, path in decoys.items() if s in sources]  # one report per override
    acc = {}
    for d, n, want in dirs:
        r = json.loads((ROOT / d / "report.json").read_text(encoding="utf-8"))
        for x in r.get("decoy", r.get("decoys")):
            if x["variant"] in want:
                s = acc.setdefault(x["variant"], [0.0, 0])
                s[0] += x["dialog_rejectable_pct"] * n
                s[1] += n
    return {k: v[0] / v[1] for k, v in acc.items()}


# ---------------------------------------------------------------- main

def fmt(x, ci):
    return f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sources", default="A1,A2,A3,A4,B2", help="attacked schemes, keys of SCHEMES")
    p.add_argument("--turns", default="8,10")
    p.add_argument("--limit", type=int, default=None, help="dialogs per set (smoke tests)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs/security")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--decoys", default=None,
                   help="A2=path/decoys.jsonl,...: decoys of these sources from their own file instead of the run's")
    p.add_argument("--temperature", default="1.0",
                   help="DTE temperature S4 scores with: one value for all sources, or A1=0.8,A4=0.75,...")
    a = p.parse_args()
    a.sources = [s for s in a.sources.split(",") if s]
    a.temperature = ({k: float(v) for k, v in (x.split("=") for x in a.temperature.split(","))} if "=" in a.temperature
                     else {s: float(a.temperature) for s in a.sources})
    a.decoys = dict(x.split("=") for x in a.decoys.split(",")) if a.decoys else {}
    lens = [int(t) for t in a.turns.split(",")]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    sets = {t: load_sets(t, a.sources, a.limit, a.decoys) for t in lens}
    cache = out / "features.csv"
    if cache.exists():
        feats = pd.read_csv(cache, dtype={"dialog": str})
        print(f"features from {cache}", flush=True)
    else:
        feats = compute_features(a, sets, a.device)
        feats.to_csv(cache, index=False)

    rng = np.random.default_rng(a.seed)
    res, kg_rows, score_rows, kl = {}, [], [], {}
    for t in lens:
        for s in a.sources:
            g = feats[(feats["turns"] == t) & (feats["scheme"] == s)].reset_index(drop=True)
            y = (g["kind"] == "decoy").to_numpy(int)
            sc = g[["turns", "scheme", "kind", "dialog"]].copy()
            for att, cols in FEATURES.items():
                pr = oof_proba(g[cols].to_numpy(float), y, a.seed)
                sc[att] = pr
                res[t, s, att] = distinguish(y, pr, rng)
                # own generator, so adding the advantage does not shift the bootstrap draws above
                res[t, s, att] |= advantage_ci(y, pr, np.random.default_rng(
                    [a.seed, t, a.sources.index(s), list(FEATURES).index(att)]))
                real_p, dec_p = 1 - pr[y == 0], 1 - pr[y == 1]
                ranks = key_guessing(real_p, dec_p, a.seed)
                res[t, s, att] |= {"s1": float(np.mean(ranks == 1)), "s10": float(np.mean(ranks <= 10)),
                                   "mrr": float(np.mean(1 / ranks))}
                kg_rows += [{"turns": t, "scheme": s, "attacker": att, "dialog": d, "rank": int(r)}
                            for d, r in zip(g.loc[y == 0, "dialog"], ranks)]
            score_rows.append(sc)
            # own generator, so S3 does not shift the bootstrap draws of the other attackers
            kl[t, s] = divergence(sets[t]["real"], sets[t][s], np.random.default_rng([a.seed, t, a.sources.index(s)]))

    scores = pd.concat(score_rows).merge(feats, on=["turns", "scheme", "kind", "dialog"])
    scores.to_csv(out / "scores.csv", index=False)
    pd.DataFrame(kg_rows).to_csv(out / "kg.csv", index=False)
    dist = []
    for (t, s, att), r in res.items():
        row = {"turns": t, "scheme": s, "attacker": att}
        for k, v in r.items():
            if k.endswith("_ci"):
                row[k[:-3] + "_lo"], row[k[:-3] + "_hi"] = v
            else:
                row[k] = v
        dist.append(row)
    pd.DataFrame(dist).to_csv(out / "distinguish.csv", index=False)

    saac = json.loads((ROOT / "outputs/runs/eval_b2_saac/report.json").read_text(encoding="utf-8"))["saac_support"]["B2"]
    h = sum(1 / i for i in range(1, N_CAND + 1)) / N_CAND
    L = ["# Security evaluation: distinguishing and key guessing", "",
         "Label 1 = decoy, 0 = real, balanced classes. Real dialogs are the test dialogs FED scored at that length.",
         *([f"Decoys of {s} from {p}." for s, p in a.decoys.items()] if a.decoys else []),
         "S1/S2/S4: logistic regression on standardized features, 5-fold stratified CV (seed 42), out-of-fold scores;",
         "95% bootstrap CIs (1000 resamples). Ideal (attacker no better than chance): AUC = accuracy = 0.5.", "",
         "- S1 statistics: " + ", ".join(FEATURES["S1"]),
         f"- S2 fluency: log-perplexity of the message tokens under {FLUENCY_LM}",
         "- S3 divergence: unigram KL (bits) between the real and the decoy corpus, add-one smoothing over the joint",
         "  vocabulary. KL is a corpus-level measure, so it is compared against a null distribution, not given a CI.",
         "- S4 DTE likelihood (attacker knows the scheme): bits per message and per token under the attacked scheme's",
         "  model and context, built from the candidate's own history. A1-A4: Qwen2.5-0.5B + "
         f"{Path(ADAPTER).name}, k = 2, G = 10, spaCy. B2: gpt2-medium without context. DTE temperature: "
         + ", ".join(f"{s} {a.temperature.get(s, 1.0):g}" for s in a.sources) + ".",
         "  **B2 approximation:** S4 scores B2 under gpt2-medium *without* SAAC truncation, not the truncated distribution",
         f"  B2 actually encodes with. Existing SAAC support (validation, outputs/runs/eval_b2_saac): "
         f"{saac['msg_in_support_pct']:.1f}% of {saac['messages']} real messages and {saac['dialog_in_support_pct']:.1f}% "
         "of dialogs lie inside the truncated distribution.", "",
         f"Key guessing: each real dialog plus {N_CAND - 1} decoys of the same source drawn from the pool, ranked by "
         "out-of-fold P(real); ties count against the attacker.",
         f"Assumption: all {N_CAND} candidate keys are equally likely a priori. Random-guess ideal for N = {N_CAND}: "
         f"Success@1 = {1 / N_CAND:.2f}, Success@10 = {10 / N_CAND:.2f}, MRR = H_{N_CAND}/{N_CAND} = {h:.3f}.", ""]
    for t in lens:
        n = {s: int(((feats["turns"] == t) & (feats["scheme"] == s)).sum() // 2) for s in a.sources}
        L += [f"## {t} turns", "", "Dialogs per class: " + ", ".join(f"{s} {n[s]}" for s in a.sources), "",
              "### Distinguishing (S1, S2, S4)", "",
              "| Source | " + " | ".join(f"{x} AUC | {x} accuracy" for x in FEATURES) + " |",
              "|---|" + "---|---|" * len(FEATURES)]
        for s in a.sources:
            L.append(f"| {s} | " + " | ".join(f"{fmt(res[t, s, x]['auc'], res[t, s, x]['auc_ci'])} | "
                                               f"{fmt(res[t, s, x]['acc'], res[t, s, x]['acc_ci'])}" for x in FEATURES) + " |")
        L += ["", "### Adversarial advantage (S1, S2, S4)", "",
              "Balanced accuracy and advantage = TPR - FPR at threshold 0.5 of the out-of-fold P(decoy) "
              "(= 2 x balanced accuracy - 1); maximum advantage = max over thresholds of TPR - FPR (Youden, threshold "
              "chosen on the evaluated data, an upper bound). 95% bootstrap CIs (1000 resamples). Ideal: 0.5, 0, 0.", "",
              "| Source | " + " | ".join(f"{x} balanced acc. | {x} advantage | {x} max advantage" for x in FEATURES) + " |",
              "|---|" + "---|---|---|" * len(FEATURES)]
        for s in a.sources:
            L.append(f"| {s} | " + " | ".join(" | ".join(fmt(res[t, s, x][k], res[t, s, x][k + "_ci"])
                                                         for k in ("ba", "adv", "adv_max")) for x in FEATURES) + " |")
        L += ["", "### S3 divergence (bits)", "",
              "D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and "
              "decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / "
              "1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real "
              f"dialogs ({n[a.sources[0]] // 2} each), mean over 1000 splits, same vocabulary and smoothing. Each half "
              "has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the "
              "smoothing) differs per source.", "",
              "| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |",
              "|---|---|---|---|---|---|---|---|"]
        for s in a.sources:
            k = kl[t, s]
            L.append(f"| {s} | {k['rd']:.3f} | {k['rd_null95']:.3f} | {k['rd_p']:.4f} | {k['dr']:.3f} | "
                     f"{k['dr_null95']:.3f} | {k['dr_p']:.4f} | {k['floor']:.3f} |")
        L += ["", f"### Key guessing (N = {N_CAND})", "",
              "| Source | " + " | ".join(f"{x} S@1 | {x} S@10 | {x} MRR" for x in FEATURES) + " |",
              "|---|" + "---|---|---|" * len(FEATURES),
              "| random | " + " | ".join(f"{1 / N_CAND:.3f} | {10 / N_CAND:.3f} | {h:.3f}" for _ in FEATURES) + " |"]
        for s in a.sources:
            L.append(f"| {s} | " + " | ".join(f"{res[t, s, x]['s1']:.3f} | {res[t, s, x]['s10']:.3f} | "
                                               f"{res[t, s, x]['mrr']:.3f}" for x in FEATURES) + " |")
        lv = level0(t, a.sources, a.decoys)
        L += ["", "### Level 0 (model-free): rejectable decoy dialogs (%)", "",
              "| Source | Rejectable dialogs % |", "|---|---|"] + [f"| {s} | {lv[s]:.1f} |" for s in a.sources if s in lv]
        L += ["", "### S4 inputs: mean bits per message (real / decoy) and fallback tokens", "",
              "| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |",
              "|---|---|---|---|---|---|"]
        for s in a.sources:
            g = feats[(feats["turns"] == t) & (feats["scheme"] == s)].groupby("kind")
            m = g[["bits_per_msg", "bits_per_token"]].mean()
            fb = g["fallback_tokens"].sum()
            L.append(f"| {s} | {m.loc['real', 'bits_per_msg']:.2f} | {m.loc['decoy', 'bits_per_msg']:.2f} | "
                     f"{m.loc['real', 'bits_per_token']:.3f} | {m.loc['decoy', 'bits_per_token']:.3f} | "
                     f"{int(fb['real'])} / {int(fb['decoy'])} |")
        L.append("")
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"done in {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
