"""Coders for the B2 validation, shared by both venvs (Python 3.8 compatible; numpy, torch and src/dte.py only).

`Coders(lm, tok)` takes an incremental LM with start(ids)/step(token) -> float32 numpy logits (HFCausalLM in .venv, OldLM
in .venv-stegatext) and a GPT-2 tokenizer. Coders (GPT-2 medium, prompt [<|endoftext|>], delta 0.01, min top-k 50, T = 1):

  B2    our scheme as used in the experiments: dte.DTE.decode, 1024-bit seed, MessageVocab grammar, nucleus incl. the
        threshold-crossing token, token-id-ordered CDF, 2^32 quantization, stops at the first terminal "\\n".
  N1    our exact big-integer coder and quantization (dte.quantize, dte.saac_mask) with the official conventions that are
        not part of SAAC itself: only <|endoftext|> and "\\n\\n" masked (so the nucleus is computed over the same
        distribution), probability-descending CDF order, the 1024 seed bits followed by 64 zero bits, stop once 1024
        leading bits are fixed or after 256 tokens.
  N2    N1 + the official nucleus size k = max(50, i), i = first index with cumulative mass >= 2^-delta (excludes the
        crossing token).
  N2_id N2 with our token-id CDF order (effect of the order convention alone).
  N3    line-by-line port of the saac.py arithmetic (26-bit window, 1/range cap, round, overfill trim, mass to the last
        token, utils.num_same_from_beg) on the given logits.
"""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from dte import DTE, DTEConfig, quantize, saac_mask

DELTA, TOPK, NUCLEUS = 0.01, 50, 2 ** (-1.0 * 0.01)
EOT, NN = 50256, 628
SEED_BITS, PAD, MAX_STEPS = 1024, 64, 256
LN2 = math.log(2)


class Recorder:
    """Wraps an LM and keeps the logits of every step (index j predicts token j)."""

    def __init__(self, lm):
        self.lm, self.vocab_size, self.log = lm, lm.vocab_size, []

    def start(self, ids):
        self.log = [self.lm.start(ids)]
        return self.log[-1]

    def step(self, t):
        self.log.append(self.lm.step(t))
        return self.log[-1]


class Coders:
    def __init__(self, lm, tok, device="cuda"):
        self.lm, self.tok, self.device = lm, tok, device
        self.rec = Recorder(lm)
        self.b2 = DTE(self.rec, tok, DTEConfig(seed_bits=SEED_BITS, saac_delta=DELTA, saac_topk=TOPK))
        self.prompt = [EOT]
        self.V = lm.vocab_size
        self.off_mask = np.ones(self.V, bool)
        self.off_mask[[EOT, NN]] = False

    def text(self, ids):
        return self.tok.decode(ids, clean_up_tokenization_spaces=False)

    def decode_all(self, seed_hex):
        d = self.b2.decode(self.prompt, bytes.fromhex(seed_hex))
        r = {"B2": {"ids": d.ids, "status": d.status}}
        for rule, ordered, name in (("N1", True, "N1"), ("N2", True, "N2"), ("N2", False, "N2_id")):
            r[name] = n_decode(self, seed_hex, rule, ordered)
        r["N3"] = n3_decode(self, seed_hex)
        return r


# ---------------------------------------------------------------- truncation rules

def probs_over(logits, mask):
    idx = np.flatnonzero(mask)
    x = logits[idx].astype(np.float64)
    p = np.exp(x - x.max())
    return idx, p / p.sum()


def official_k_mask(logits, mask):
    """k = max(topk, i), i = first sorted index with cumulative mass >= nucleus (as saac.py, without the 1/range cap)."""
    idx, p = probs_over(logits, mask)
    order = np.argsort(-p, kind="stable")
    i = int(np.argmax(np.cumsum(p[order]) >= NUCLEUS))
    out = np.zeros_like(mask)
    out[idx[order[:max(TOPK, i)]]] = True
    return out


def prob_order(logits):
    return np.argsort(-logits.astype(np.float64), kind="stable")


# ---------------------------------------------------------------- neutralized exact coder (N1, N2, N2_id)

def common_prefix(a, b, n):
    return n - (a ^ b).bit_length()


def n_cdf(c, logits, rule, ordered):
    kept = saac_mask(logits, c.off_mask, DELTA, TOPK) if rule == "N1" else official_k_mask(logits, c.off_mask)
    _, freq = quantize(logits, kept, 32)
    order = prob_order(logits) if ordered else np.arange(len(logits))
    order = order[freq[order] > 0]
    return order, np.cumsum(freq[order]), freq, int(kept.sum())


def n_decode(c, seed_hex, rule, ordered=True):
    n, total = SEED_BITS + PAD, 1 << 32
    s = int(seed_hex, 16) << PAD
    L, R, ids, sizes, fixed = 0, 1 << n, [], [], []
    logits = c.lm.start(c.prompt)
    for _ in range(MAX_STEPS):
        f = common_prefix(L, L + R - 1, n)
        if f >= SEED_BITS or R < total:
            break
        fixed.append(f)
        order, cum, freq, size = n_cdf(c, logits, rule, ordered)
        x = ((s - L + 1) * total - 1) // R
        j = int(np.searchsorted(cum, x, side="right"))
        t = int(order[j])
        lo, hi = (R * int(cum[j] - freq[t])) >> 32, (R * int(cum[j])) >> 32
        L, R = L + lo, hi - lo
        ids.append(t)
        sizes.append(size)
        logits = c.lm.step(t)
    return {"ids": ids, "sizes": sizes, "fixed": fixed}


def n_encode(c, ids, rule, n=4096):
    """Exact interval (L, R, n) of the raw token ids under rule; (None, pos) if a token is outside the truncated set."""
    L, R = 0, 1 << n
    logits = c.lm.start(c.prompt)
    for pos, t in enumerate(ids):
        order, cum, freq, _ = n_cdf(c, logits, rule, True)
        if freq[t] == 0:
            return None, pos
        j = int(np.flatnonzero(order == t)[0])
        lo, hi = (R * int(cum[j] - freq[t])) >> 32, (R * int(cum[j])) >> 32
        L, R = L + lo, hi - lo
        if pos + 1 < len(ids):
            logits = c.lm.step(t)
    return (L, R, n), None


# ---------------------------------------------------------------- N3: port of saac.py arithmetic

def _same_from_beg(a, b):  # utils.num_same_from_beg, including its len-1 result when all bits agree
    for i in range(len(a)):
        if a[i] != b[i]:
            break
    return i


def _n3_cdf(c, logits_np, cur):
    logits = torch.from_numpy(logits_np.copy()).to(c.device)
    logits[-1] = -1e20
    logits[NN] = -1e20
    logits, indices = logits.sort(descending=True)
    logits = logits.double()
    probs = F.softmax(logits, dim=0)
    adaptive = (probs.cumsum(0) >= NUCLEUS).nonzero()[0].item()
    rng = cur[1] - cur[0]
    tmp = (probs < 1 / rng).nonzero()
    k = max(TOPK, adaptive) if len(tmp) == 0 else min(max(2, tmp[0].item()), max(TOPK, adaptive))
    k_pre = k  # encode_saac logs k before the overfill trim; decode_saac checks rank against k after it
    pi = (probs[:k] / probs[:k].sum() * rng).round().long()
    cum = pi.cumsum(0)
    over = (cum > rng).nonzero()
    if len(over) > 0:
        cum = cum[:over[0]]
        k = over[0].item()
    cum[-1] += rng - cum[-1]
    cum += cur[0]
    return indices, cum.tolist(), k_pre, k


def _n3_update(cur, cum, sel, precision=26):
    bottom = cum[sel - 1] if sel > 0 else cur[0]
    top = cum[sel]
    bb, tb = format(bottom, "0%db" % precision), format(top - 1, "0%db" % precision)
    m = _same_from_beg(bb, tb)
    return m, bb, tb, [int(bb[m:] + "0" * m, 2), int(tb[m:] + "1" * m, 2) + 1]


def n3_decode(c, seed_hex, precision=26):
    bits = format(int(seed_hex, 16), "0%db" % SEED_BITS)
    cur, i, ids, ks, fixed = [0, 2 ** precision], 0, [], [], []
    logits = c.lm.start(c.prompt)
    for _ in range(MAX_STEPS):
        if i >= len(bits):
            break
        fixed.append(i)
        indices, cum, k, _ = _n3_cdf(c, logits, cur)
        idx = int(bits[i:i + precision].ljust(precision, "0"), 2)
        sel = next(j for j, x in enumerate(cum) if x > idx)
        m, _, _, cur = _n3_update(cur, cum, sel, precision)
        i += m
        t = indices[sel].item()
        ids.append(t)
        ks.append(k)
        logits = c.lm.step(t)
    return {"ids": ids, "ks": ks, "fixed": fixed}


def n3_encode(c, ids, precision=26):
    """Port of decode_saac without its BPE-fix branch: (None, pos) if a token is outside the truncated set."""
    cur, msg = [0, 2 ** precision], ""
    logits = c.lm.start(c.prompt)
    for pos, t in enumerate(ids):
        indices, cum, _, k = _n3_cdf(c, logits, cur)
        rank = (indices == t).nonzero().item()
        if rank >= k:
            return None, pos
        m, bb, tb, cur = _n3_update(cur, cum, rank, precision)
        msg += bb if pos == len(ids) - 1 else tb[:m]
        if pos + 1 < len(ids):
            logits = c.lm.step(t)
    return msg, None


def encode_compare(c, ids, off_bits):
    """N2 exact interval vs the official bit string, and N3 bits vs official (raw token ids of one sentence)."""
    iv, pos2 = n_encode(c, ids, "N2")
    n3, pos3 = n3_encode(c, ids)
    if iv is None or n3 is None:
        return None, {"n2_out_pos": pos2, "n3_out_pos": pos3}
    L, R, n = iv
    point = int(off_bits.ljust(n, "0")[:n], 2)
    lbits = format(L, "0%db" % n)
    return {"n_tokens": len(ids), "off_bits": len(off_bits), "n2_bits": n - math.log2(R),
            "off_in_n2_interval": L <= point < L + R,
            "prefix_off_vs_n2L": next((j for j, (a, b) in enumerate(zip(off_bits, lbits)) if a != b), len(off_bits)),
            "n3_equals_off": n3 == off_bits,
            "prefix_off_vs_n3": next((j for j, (a, b) in enumerate(zip(off_bits, n3)) if a != b),
                                     min(len(off_bits), len(n3)))}, None


# ---------------------------------------------------------------- statistics

def lse(x):
    m = x.max()
    return m + math.log(np.exp(x - m).sum())


def tv(a, b):
    return 0.5 * float(np.abs(a - b).sum())


def official_kept(c, logits, k):
    x = logits.astype(np.float64).copy()
    x[[EOT, NN]] = -np.inf
    kept = np.zeros(c.V, bool)
    kept[np.argsort(-x, kind="stable")[:k]] = True
    return kept, np.exp(x - lse(x))


def dist_along(c, oi, ok):
    """Per-step truncated distributions along the official token path.

    off: top-k_official (k from its topk_list) of P (EOT, \\n\\n masked), renormalized. For N1, N2 and B2: kept-set size
    and equality with off, TV distance to off (N1/N2/B2 quantized at 2^32 as in our coder; B2 over its grammar mask).
    """
    steps = []
    lg = c.lm.start(c.prompt)
    for pos, t in enumerate(oi):
        kept_off, po = official_kept(c, lg, ok[pos])
        q_off = np.where(kept_off, po, 0.0)
        q_off /= q_off.sum()
        r = {"k_off": int(kept_off.sum())}
        for name, kept in (("N1", saac_mask(lg, c.off_mask, DELTA, TOPK)), ("N2", official_k_mask(lg, c.off_mask)),
                           ("B2", saac_mask(lg, c.b2.vocab.mask(pos), DELTA, TOPK))):
            _, freq = quantize(lg, kept, 32)
            r[name] = {"k": int(kept.sum()), "set_equal": bool((kept == kept_off).all()),
                       "tv": tv(freq / 2.0 ** 32, q_off), "off_tok_kept": bool(kept[t])}
        r["off_mass_outside_grammar"] = float(q_off[~c.b2.vocab.mask(pos)].sum())
        r["kl_off_bits"] = -math.log2(po[kept_off].sum())
        steps.append(r)
        if pos + 1 < len(oi):
            lg = c.lm.step(t)
    return steps


def first_div(a, b):
    """First index where the two sequences differ, or None if one is a prefix of the other."""
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)


def cause(c, name, o, oi, ok, ids, p, d3, seed_hex, same_logits):
    if name == "N3":
        return "port differs from saac.py" if same_logits else "logits (torch 1.8 vs 2.8; same algorithm)"
    if name in ("N1", "N2", "N2_id"):
        if d3 is not None and d3 <= p:
            return ("N3 diverges at the same or an earlier step (port)" if same_logits else
                    "logits (N3 diverges from official at the same or an earlier step)")
        if name == "N2_id":
            return "#12 CDF order (token id vs probability)"
        n3k, size = o["N3"]["ks"][p], o[name]["sizes"][p]
        if name == "N1" and size != n3k:
            return "#4/#5 truncation size (N1 k=%d vs official k=%d)" % (size, n3k)
        if size != n3k:
            return "#5 1/range cap or overfill trim (N2 k=%d vs official k=%d)" % (size, n3k)
        return "#6 quantization / interval boundary (same k)"
    c.b2.decode(c.prompt, bytes.fromhex(seed_hex))  # replay B2 to get its logits at step p
    lg = c.rec.log[p]
    vocab, to, tb = c.b2.vocab, oi[p], ids[p]
    kept_b2 = saac_mask(lg, vocab.mask(p), DELTA, TOPK)
    kept_off, _ = official_kept(c, lg, ok[p])
    if p == 0 and not vocab.first[to]:
        return "#2 grammar: first token must start with a space"
    if not vocab.allowed[to]:
        return "#2 grammar: official token not allowed in a message (newline/tab/double space)"
    if vocab.terminal[tb] and not vocab.terminal[to]:
        return "#7 B2 emits its end-of-message token"
    if not kept_b2[to]:
        return "#3/#4 official token outside B2's truncated set"
    if not kept_off[tb]:
        return "#4/#5 B2 token outside official truncated set"
    return "#12/#3/#6 CDF order, renormalization over a different support, quantization"


def analyze(c, off_rows, our_rows, seeds, same_logits):
    """First divergence of each coder vs the official decoder with a cause label, plus dist_along."""
    off = {r["id"]: r for r in off_rows}
    seed_of = {s["id"]: s["seed"] for s in seeds}
    out = []
    for o in our_rows:
        sid = o["id"]
        oi, ok = off[sid]["ids"], off[sid]["topk_list"]
        row = {"id": sid, "off_len": len(oi)}
        d3 = first_div(oi, o["N3"]["ids"])
        for name in ("B2", "N1", "N2", "N2_id", "N3"):
            ids = o[name]["ids"]
            p = first_div(oi, ids)
            r = {"len": len(ids), "first_div": p, "identical": p is None and len(ids) == len(oi),
                 "prefix_match": p is None}
            if p is not None:
                if "fixed" in o[name]:
                    r["bits_fixed_at_div"] = o[name]["fixed"][p]
                r.update(off_tok=oi[p], our_tok=ids[p], off_str=c.text([oi[p]]), our_str=c.text([ids[p]]))
                r["cause"] = cause(c, name, o, oi, ok, ids, p, d3, seed_of[sid], same_logits)
            row[name] = r
        row["dist"] = dist_along(c, oi, ok)
        out.append(row)
    return out


def jl_read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]
