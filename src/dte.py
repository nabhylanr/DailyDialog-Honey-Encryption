"""Arithmetic-coding DTE over a causal LM: message <-> fixed-length seed.

Seed: an n-bit unsigned integer, serialized as n/8 big-endian bytes. It has no header, length, padding or checksum, so
every n-bit string is a valid seed and decodes to some message.

Coding works on the exact integer interval [L, L+R) inside [0, 2^n). At each step the LM distribution over the allowed
tokens is quantized to integer frequencies summing to 2^precision, and token t owns the sub-interval
[L + R*lo_t >> precision, L + R*hi_t >> precision). These sub-intervals partition [L, L+R), so every seed selects exactly
one token. A message ends with a terminal token (one whose bytes end in a single newline, see MessageVocab). Encoding
picks the seed uniformly inside the final interval of the message.

Capacity: a step is only taken while R >= 2^min_range_bits, and a message has at most max_tokens tokens. A message that
does not fit raises CapacityError; a seed that runs out while decoding returns the truncated text with a status.

SAAC truncation (baseline B2, Shen et al. 2020 as used by Liu et al. 2025): with saac_delta set, each step keeps only the
top max(saac_topk, nucleus) allowed tokens, where nucleus is the smallest prefix whose mass is >= 2^-delta, so the
truncated distribution is within delta bits KL of the LM's. A message token outside that set raises OutOfSupportError.
The original also drops tokens below 1/R; here the integer quantization gives every kept token a nonempty slot instead.

Temperature: with temperature T != 1 the logits are divided by T before masking and quantization, in encode and decode
alike. T < 1 sharpens the distribution without removing any token: quantize still gives every allowed token frequency
>= 1, so the support is unchanged (unlike SAAC).

Exact recovery requires the encoder and the decoder to see bit-identical logits. Both run the same incremental loop
(prefill, then one cached forward per token, batch 1) and quantize on the CPU in float64, so the requirement reduces to
running the same model on the same software and hardware.
"""
import math
import os
import secrets
from dataclasses import dataclass

import numpy as np
import torch
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from dailydialog import message_text


class CapacityError(ValueError):
    """The message does not fit in the seed under the configured limits."""


class OutOfSupportError(CapacityError):
    """A message token falls outside the SAAC-truncated distribution, so no seed encodes the message."""


@dataclass(frozen=True)
class DTEConfig:
    seed_bits: int = 256
    precision: int = 32       # CDF total is 2^precision
    min_range_bits: int = 16  # stop when the interval is narrower than 2^min_range_bits
    max_tokens: int = 256
    saac_delta: float = None  # None: full distribution; else SAAC truncation with this KL bound (bits)
    saac_topk: int = 50       # SAAC keeps at least this many tokens
    temperature: float = 1.0  # logits / temperature before masking and quantization; every allowed token keeps >= 1


@dataclass
class Encoded:
    seed: bytes
    n_tokens: int
    bits: float              # -log2 of the final interval share: information actually used
    bits_before_end: float   # same, before the terminal token; fits iff <= seed_bits - min_range_bits (approx.)


@dataclass
class Decoded:
    text: str
    ids: list
    status: str  # "eom" (terminal token), "exhausted" (seed ran out) or "max_tokens"


def set_deterministic():
    """Call before the first CUDA op."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


class HFCausalLM:
    """Incremental next-token logits from a Hugging Face causal LM with a KV cache."""

    def __init__(self, model):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.vocab_size = model.get_output_embeddings().weight.shape[0]
        self._past = None

    def start(self, ids):
        self._past = None
        return self._forward(ids)

    def step(self, token):
        return self._forward([token])

    @torch.no_grad()
    def _forward(self, ids):
        out = self.model(input_ids=torch.tensor([ids], device=self.device), past_key_values=self._past, use_cache=True)
        self._past = out.past_key_values
        return out.logits[0, -1].float().cpu().numpy()


class MessageVocab:
    """Which tokens may appear in an encoded message `" {text}\\n"`, from the byte-level BPE vocabulary.

    Only tokens that can never occur in the canonical tokenization of a normalized message are excluded, so every
    normalized message stays encodable while decoys avoid strings no real message has:
    - body: no newline, carriage return, tab or double space; special and padding ids are excluded
    - terminal: body bytes followed by exactly one final newline, without whitespace right before it (bare "\\n" allowed)
    - first token: starts with a space (whitespace-only terminals are already excluded, so the text is never empty)
    """

    def __init__(self, tokenizer, size):
        byte_of = {c: b for b, c in bytes_to_unicode().items()}
        self.body = np.zeros(size, bool)
        self.terminal = np.zeros(size, bool)
        first = np.zeros(size, bool)
        # special and added tokens (e.g. GPT-2's <|endoftext|> = 50256, which lies inside tokenizer.vocab_size)
        special = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_decoder)
        for i, t in enumerate(tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size)))):
            if i in special:
                continue
            b = bytes(byte_of[c] for c in t)
            core = b[:-1] if b.endswith(b"\n") else b
            if any(x in core for x in (b"\n", b"\r", b"\t", b"  ")):
                continue
            if b.endswith(b"\n"):
                if core[-1:].isspace():
                    continue
                self.terminal[i] = True
            else:
                self.body[i] = True
            first[i] = b.startswith(b" ")
        self.allowed = self.body | self.terminal
        self.first = first & self.allowed

    def mask(self, pos):
        return self.first if pos == 0 else self.allowed


def quantize(logits, mask, precision):
    """Cumulative integer frequencies (upper bounds) over the full vocabulary; masked tokens get frequency 0."""
    total = 1 << precision
    idx = np.flatnonzero(mask)
    x = logits[idx].astype(np.float64)
    p = np.exp(x - x.max())
    p /= p.sum()
    f = np.floor(p * (total - len(idx))).astype(np.int64) + 1
    f[np.argmax(f)] += total - f.sum()
    freq = np.zeros(len(logits), np.int64)
    freq[idx] = f
    return np.cumsum(freq), freq


def saac_mask(logits, mask, delta, topk):
    """Allowed tokens restricted to the top max(topk, nucleus) by probability; ties broken by token id."""
    idx = np.flatnonzero(mask)
    x = logits[idx].astype(np.float64)
    p = np.exp(x - x.max())
    p /= p.sum()
    order = np.argsort(-p, kind="stable")
    nucleus = int(np.searchsorted(np.cumsum(p[order]), 2.0 ** -delta)) + 1
    out = np.zeros_like(mask)
    out[idx[order[:max(topk, nucleus)]]] = True
    return out


class DTE:
    def __init__(self, lm, tokenizer, config=DTEConfig()):
        if config.seed_bits % 8:
            raise ValueError("seed_bits must be a multiple of 8")
        self.lm, self.tok, self.cfg = lm, tokenizer, config
        self.vocab = MessageVocab(tokenizer, lm.vocab_size)

    def message_ids(self, text):
        """Canonical tokenization of the encoded part of a turn, checked against the message grammar."""
        ids = self.tok.encode(message_text(text))
        if self.tok.decode(ids, clean_up_tokenization_spaces=False) != message_text(text):
            raise ValueError(f"tokenization does not round-trip: {text!r}")
        ok = [self.vocab.mask(i)[t] for i, t in enumerate(ids)]
        if not (all(ok) and self.vocab.terminal[ids[-1]] and not self.vocab.terminal[ids[:-1]].any()):
            raise ValueError(f"message violates the token grammar: {text!r}")
        return ids

    def text_of(self, ids):
        s = self.tok.decode(ids, clean_up_tokenization_spaces=False)
        s = s[:-1] if s.endswith("\n") else s
        return s[1:] if s.startswith(" ") else s

    def _code(self, prompt_ids, pick):
        """Shared encode/decode loop. pick(pos, cum, freq, L, R) returns the next token."""
        cfg = self.cfg
        L, R, ids = 0, 1 << cfg.seed_bits, []
        r_min, shift = 1 << cfg.min_range_bits, cfg.precision
        logits = self.lm.start(prompt_ids)
        for pos in range(cfg.max_tokens):
            if R < r_min:
                return ids, L, R, "exhausted"
            mask = self.vocab.mask(pos)
            if cfg.temperature != 1.0:  # skipped at 1.0 so the default stays bit-identical to the untempered code
                logits = logits / cfg.temperature
            if cfg.saac_delta is not None:
                mask = saac_mask(logits, mask, cfg.saac_delta, cfg.saac_topk)
            cum, freq = quantize(logits, mask, cfg.precision)
            t = pick(pos, cum, freq, L, R)
            lo, hi = (R * int(cum[t] - freq[t])) >> shift, (R * int(cum[t])) >> shift
            L, R = L + lo, hi - lo
            ids.append(t)
            if self.vocab.terminal[t]:
                return ids, L, R, "eom"
            logits = self.lm.step(t)
        return ids, L, R, "max_tokens"

    def encode(self, prompt_ids, text, rng=None):
        msg = self.message_ids(text)
        if len(msg) > self.cfg.max_tokens:
            raise CapacityError(f"{len(msg)} tokens > max_tokens={self.cfg.max_tokens}")
        before_end = []

        def pick(pos, cum, freq, L, R):
            t = msg[pos]
            if freq[t] == 0:
                raise OutOfSupportError(f"token {pos} is outside the truncated distribution")
            if (R * int(cum[t])) >> self.cfg.precision == (R * int(cum[t] - freq[t])) >> self.cfg.precision:
                raise CapacityError(f"token {pos} has an empty interval")
            if pos == len(msg) - 1:
                before_end.append(R)
            return t

        ids, L, R, status = self._code(prompt_ids, pick)
        if status != "eom":
            raise CapacityError(f"seed {status} after {len(ids)} of {len(msg)} tokens")
        s = L + (rng.randrange(R) if rng is not None else secrets.randbelow(R))
        n = self.cfg.seed_bits
        return Encoded(s.to_bytes(n // 8, "big"), len(ids), n - math.log2(R), n - math.log2(before_end[0]))

    def decode(self, prompt_ids, seed):
        s = int.from_bytes(seed, "big")
        if len(seed) * 8 != self.cfg.seed_bits:
            raise ValueError(f"seed must be {self.cfg.seed_bits // 8} bytes")
        total = 1 << self.cfg.precision

        def pick(pos, cum, freq, L, R):
            c = ((s - L + 1) * total - 1) // R  # largest cumulative point whose boundary is <= s
            return int(np.searchsorted(cum, c, side="right"))

        ids, _, _, status = self._code(prompt_ids, pick)
        return Decoded(self.text_of(ids), ids, status)


def encode_dialog(dte, state, texts, rng=None):
    """Seeds for each turn; `state` is a fresh DialogueState and is advanced with the plaintext."""
    out = []
    for i, text in enumerate(texts):
        try:
            out.append(dte.encode(state.prompt_ids(), text, rng))
        except CapacityError as e:
            raise type(e)(f"turn {i}: {e}") from e
        state.append(text)
    return out


def decode_dialog(dte, state, seeds):
    """Decoded turns; `state` is a fresh DialogueState and is advanced with the decoded text."""
    out = []
    for seed in seeds:
        d = dte.decode(state.prompt_ids(), seed)
        out.append(d)
        state.append(d.text)
    return out
