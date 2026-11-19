"""B2-ref: B2 with the reference SAAC truncation and arithmetic (StegaText saac.py, as ported in scripts/b2val_coders.py N3).

Same as B2 (dte.DTE with GPT-2 medium, bare prompt [<|endoftext|>], T = 1, delta 0.01, min top-k 50, 1024-bit seed,
max 256 tokens, MessageVocab grammar of the fixed src/dte.py: first token at position 0, body/terminal after, special
ids excluded, stop at the first terminal "...\\n" token). Different: each step uses the N3 functions of b2val_coders
(imported, not copied):
  _n3_cdf    rule #4 nucleus size k = max(50, adaptive), adaptive = first sorted index with cumulative mass >= 2^-delta
             (the threshold-crossing token is dropped); rule #5 cap: if some p < 1/range, k = min(max(2, that index),
             max(50, adaptive)); rule #6: round(p / sum * range), overfill trimmed, residual mass to the last kept token.
  _n3_update rule #6 26-bit window narrowed by utils.num_same_from_beg; the seed is consumed bit by bit.
Deliberate deviation from the reference code: the B2 grammar mask is applied to the logits (disallowed -> -1e20) before
_n3_cdf, and decoding stops at the first terminal token (the reference masks only <|endoftext|> and "\\n\\n" and stops
when the seed bits are consumed).

Decoded status: "eom" (terminal), "exhausted" (all seed bits consumed before a terminal), "max_tokens" (256 steps).
Encoding (port of n3_encode = decode_saac without its BPE-fix branch): rank >= k -> OutOfSupportError; > 256 tokens or
> seed_bits bits -> CapacityError; the seed = the encoded bits + uniform random fill from `rng` to seed_bits.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from dte import DTE, CapacityError, Decoded, Encoded, OutOfSupportError  # noqa: E402

from b2val_coders import MAX_STEPS, _n3_cdf, _n3_update  # noqa: E402

PRECISION = 26


class ReferenceArithmeticError(ValueError):
    """The reference arithmetic produced an unusable interval while encoding (e.g. a zero-width token)."""


class B2Ref(DTE):
    def __init__(self, lm, tokenizer, config, device="cuda"):
        super().__init__(lm, tokenizer, config)
        self.device = device  # read by b2val_coders._n3_cdf

    def _cdf(self, logits, pos, cur, grammar):
        x = logits.copy()
        if grammar:
            x[~self.vocab.mask(pos)] = -1e20
        return _n3_cdf(self, x, cur)

    def decode_ids(self, prompt_ids, seed, grammar=True, stop_terminal=True, max_steps=None):
        """Token ids and status; grammar=False, stop_terminal=False, max_steps=MAX_STEPS is n3_decode's loop."""
        bits = format(int.from_bytes(seed, "big"), "0%db" % (len(seed) * 8))
        cur, i, ids = [0, 2 ** PRECISION], 0, []
        logits = self.lm.start(prompt_ids)
        for pos in range(max_steps or self.cfg.max_tokens):
            if i >= len(bits):
                return ids, "exhausted"
            indices, cum, _, _ = self._cdf(logits, pos, cur, grammar)
            idx = int(bits[i:i + PRECISION].ljust(PRECISION, "0"), 2)
            sel = next(j for j, x in enumerate(cum) if x > idx)
            m, _, _, cur = _n3_update(cur, cum, sel, PRECISION)
            i += m
            t = indices[sel].item()
            ids.append(t)
            if grammar:
                assert self.vocab.mask(pos)[t], "masked token selected"
            if stop_terminal and self.vocab.terminal[t]:
                return ids, "eom"
            logits = self.lm.step(t)
        return ids, "max_tokens"

    def decode(self, prompt_ids, seed):
        if len(seed) * 8 != self.cfg.seed_bits:
            raise ValueError(f"seed must be {self.cfg.seed_bits // 8} bytes")
        ids, status = self.decode_ids(prompt_ids, seed)
        return Decoded(self.text_of(ids), ids, status)

    def encode_bits(self, prompt_ids, text):
        msg_ids = self.message_ids(text)
        if len(msg_ids) > self.cfg.max_tokens:
            raise CapacityError(f"{len(msg_ids)} tokens > max_tokens={self.cfg.max_tokens}")
        cur, msg = [0, 2 ** PRECISION], ""
        logits = self.lm.start(prompt_ids)
        for pos, t in enumerate(msg_ids):
            indices, cum, _, k = self._cdf(logits, pos, cur, True)
            rank = (indices == t).nonzero().item()
            if rank >= k:
                raise OutOfSupportError(f"token {pos} is outside the truncated distribution (rank {rank} >= k {k})")
            try:
                m, bb, tb, cur = _n3_update(cur, cum, rank, PRECISION)
            except ValueError as e:
                raise ReferenceArithmeticError(f"token {pos}: {e}") from e
            msg += bb if pos == len(msg_ids) - 1 else tb[:m]
            if pos + 1 < len(msg_ids):
                logits = self.lm.step(t)
        return msg, len(msg_ids)

    def encode(self, prompt_ids, text, rng=None):
        return self.seed_from_bits(*self.encode_bits(prompt_ids, text), rng)

    def seed_from_bits(self, msg, n_tok, rng):
        n = self.cfg.seed_bits
        if len(msg) > n:
            raise CapacityError(f"seed exhausted: needs {len(msg)} bits > seed_bits={n}")
        fill = format(rng.getrandbits(n - len(msg)), "0%db" % (n - len(msg))) if n > len(msg) else ""
        seed = int(msg + fill, 2).to_bytes(n // 8, "big")
        return Encoded(seed, n_tok, float(len(msg)), float(len(msg)))


class ReplayLM:
    """start()/step() returning recorded logits (b2val_coders.Recorder.log), for the N3 match check."""

    def __init__(self, log, vocab_size):
        self.log, self.vocab_size, self.j = log, vocab_size, 0

    def start(self, ids):
        self.j = 0
        return self.log[0]

    def step(self, t):
        self.j += 1
        return self.log[self.j]
