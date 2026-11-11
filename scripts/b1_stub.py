"""Model-free stand-ins for ELECTRA and KeyBERT, for scripts/test_b1.py and `b1_decoys.py --stub` (no downloads).

StubMLM has the same interface as b1.ElectraMLM. Its logits are a deterministic function of the whole input sequence
and the predicted position (hash-seeded noise plus a bonus for frequent words), so they are batch-invariant and every
code path of B1 (in-table tokens, out-of-table forcing, multi-piece forcing) is exercised. `jitter` adds batch-size
dependent noise of that magnitude, to emulate GPU batching differences.
"""
import hashlib
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from b1 import CLITICS, NT_HOSTS, PRONOUNS, UNAMBIGUOUS_CASE, YES_NO, keyword_top_n, table_token, tokenize


class StubMLM:
    def __init__(self, corpus_tokens, vocab_size=3000, jitter=0.0):
        freq = Counter(t for toks in corpus_tokens for t in toks)
        must = (set(YES_NO) | {p for ps in PRONOUNS.values() for p in ps} | set(".,!?;:'-$%") | set(NT_HOSTS[:-2])
                | set(CLITICS) | {"it", "that", "what", "there", "let", "fuck", "café"})
        words = sorted(must | {w for w, _ in freq.most_common(vocab_size)})
        self.vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "##ing", "##ed"] + words
        self.pad_id, self.unk_id, self.cls_id, self.sep_id, self.mask_id = 0, 1, 2, 3, 4
        self._index = {v: i for i, v in enumerate(self.vocab)}
        self.allowed = np.array([not (v.startswith("[") or v.startswith("##")) and table_token(v)
                                 for v in self.vocab])
        rank = {w: r for r, (w, _) in enumerate(freq.most_common())}
        self.bonus = np.array([3.0 / (1 + rank.get(v, 10 ** 6) / 40) for v in self.vocab])
        self.jitter = jitter

    def pieces(self, word):
        i = self._index.get(word)
        return [i] if i is not None else [self.unk_id, self._index["##ing"]]  # out-of-vocab: two pieces

    def single_id(self, word):
        i = self._index.get(word)
        return i if i is not None and self.allowed[i] else None

    def logits(self, seqs, positions):
        out = []
        for s, p in zip(seqs, positions):
            h = hashlib.sha256(np.asarray(s, np.int64).tobytes() + p.to_bytes(4, "big")).digest()
            rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
            row = rng.normal(0, 1, len(self.vocab)) + self.bonus
            if self.jitter:
                row += np.random.default_rng(len(seqs)).normal(0, self.jitter, len(self.vocab))
            out.append(row.astype(np.float32))
        return np.stack(out)


class StubCaser:
    """Heuristic stand-in for b1.SpacyCaser: "you" is a subject at the start of a clause, "her" is possessive before a
    word that is not a pronoun or function word."""

    CLAUSE = set(YES_NO) | set(".,!?;:") | {"and", "but", "if", "what", "how", "when", "why", "that", "so", "because"}

    def __call__(self, token_lists):
        out = []
        for toks in token_lists:
            cases = [UNAMBIGUOUS_CASE.get(t) for t in toks]
            for i, t in enumerate(toks):
                nxt = toks[i + 1] if i + 1 < len(toks) else "."
                if t == "you":
                    cases[i] = "subject" if i == 0 or toks[i - 1] in self.CLAUSE else "object"
                elif t == "her":
                    cases[i] = ("possessive" if nxt.isalpha() and nxt not in ENGLISH_STOP_WORDS
                                and nxt not in UNAMBIGUOUS_CASE else "object")
            out.append(cases)
        return out


class StubKeywords:
    """Longest content words first (ties: alphabetical), top_n as in A2."""

    stop_words = ENGLISH_STOP_WORDS

    def __call__(self, token_lists):
        out = []
        for toks in token_lists:
            n = keyword_top_n(toks, self.stop_words)
            cands = sorted({t for t in toks if len(t) >= 2 and t.isalnum() and t not in self.stop_words},
                           key=lambda w: (-len(w), w))[:n]
            out.append({i for i, t in enumerate(toks) if t in cands})
        return out

