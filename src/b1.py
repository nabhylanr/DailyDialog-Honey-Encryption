"""Baseline B1: Firza & Barmawi (JOIN 11(2):256-268, 2026), context relation-based decoy chat messages.

Reimplementation under documented assumptions; every choice the paper leaves open is listed in docs/b1_assumptions.md
(A1-A11 and D1-D4), and the code refers to them by those labels.

Per message, the sender publishes an identifier in clear and a ciphertext:
- identifier (clear): keyword code (one bit per token, 1 = keyword), Yes/No status, per token pronoun presence, per
  pronoun its case (subject / object / possessive) and a consistency bit, and the clitics (D6: position and type of
  every 't 's 've 're 'll 'm 'd, copied in clear).
- ciphertext: nonce (16 B) || AES-256-CTR(key, nonce, word seeds || keyword IDs), 16 bits per non-clitic token and
  16 bits per keyword. Keyword tokens have word seed 0; their value is carried by the keyword ID (index in the
  conversation's context set). Per conversation, a 32-bit context ID (index in the public context list C) is sent
  once, encrypted with its own nonce.

Decryption under any key: context' = C[ID' mod |C|]; keyword j = context'[kwID'_j mod |context'|]; a Yes/No message
starts with YN[seed' mod 20]; a pronoun is P_case[seed' mod |P_case|], replaced by pairmap(reference pronoun of the
previous decoded message) when its consistency bit is 1; clitic tokens are copied; every other token is filled left to
right by the ELECTRA generator, table = top-K allowed wordpieces given the tokens filled so far (restricted to the
valid hosts of the clitic when the token hosts one, D6), token = table[seed' mod |table|] (Eq. 18).

The masked LM and the keyword extractor are interfaces (ElectraMLM / KeyBERTExtractor for the real run, stubs for the
model-free tests in scripts/test_b1.py), so this module imports torch, transformers and keybert only when the real
classes are built.
"""
import functools
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cipher import NONCE_BYTES, _ctr

# ---------------------------------------------------------------- A1 tokenization

_TOKEN = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")
_WORD = re.compile(r"[a-z0-9]+")
NO_SPACE_BEFORE = set(".,!?;:%)]}'-/")
NO_SPACE_AFTER = set("([{$'-/")


def tokenize(text):
    """A1: lowercase; runs of [a-z0-9] are words, every other non-space character is its own token."""
    return _TOKEN.findall(text.lower())


def detokenize(tokens):
    """A1: join with spaces, except no space before NO_SPACE_BEFORE, none after NO_SPACE_AFTER, and none inside a
    number ("5 . 50" -> "5.50", "10 , 000" -> "10,000", "3 : 30" -> "3:30").

    Two word tokens are always separated by a space, so tokenize(detokenize(t)) == t for every token list t made of
    valid tokens (words never merge, punctuation is one character per token).
    """
    out = ""
    for i, t in enumerate(tokens):
        number = i >= 2 and t.isdigit() and tokens[i - 1] in ".,:" and tokens[i - 2].isdigit()
        if i and not (t in NO_SPACE_BEFORE or tokens[i - 1] in NO_SPACE_AFTER or number):
            out += " "
        out += t
    return out


def b1_normalize(text):
    """A1/A10: the text B1 can represent; the real side of every comparison is this, not the original casing."""
    return detokenize(tokenize(text))


# ---------------------------------------------------------------- D5 seed-table vocabulary

BAD_WORDS_FILE = Path(__file__).with_name("b1_bad_words_en.txt")


@functools.lru_cache(maxsize=None)
def bad_words():
    """D5: single-token entries of the LDNOOBW English list (multi-word entries cannot be one wordpiece)."""
    lines = BAD_WORDS_FILE.read_text(encoding="utf-8").splitlines()
    return frozenset(w for w in (l.strip().lower() for l in lines if not l.startswith("#")) if tokenize(w) == [w])


def table_token(v):
    """D5: a wordpiece may enter a general seed table iff it is one A1 token, ASCII, not a bad word, and not the
    apostrophe (apostrophes in real text are clitics, D6, or forced keywords)."""
    return tokenize(v) == [v] and v.isascii() and v != "'" and v not in bad_words()


# ---------------------------------------------------------------- D6 clitics

CLITICS = ("t", "s", "ve", "re", "ll", "m", "d")
# Valid hosts of n't, in A1 tokenization ("don't" = don ' t): do does did is are was were have has had can could would
# should won must need. mustn / needn are two ELECTRA wordpieces, so they never enter a table (a real one is forced).
NT_HOSTS = ("don", "doesn", "didn", "isn", "aren", "wasn", "weren", "haven", "hasn", "hadn", "can", "couldn", "wouldn",
            "shouldn", "won", "mustn", "needn")
HOST_MIN_COUNT = 2


def clitics_of(tokens):
    """D6: clitics of a message as [(position of the apostrophe, clitic)]: "'" followed by one of CLITICS and preceded
    by a word token (the host)."""
    return [(i, tokens[i + 1]) for i in range(1, len(tokens) - 1)
            if tokens[i] == "'" and tokens[i + 1] in CLITICS and _WORD.fullmatch(tokens[i - 1])]


@functools.lru_cache(maxsize=None)
def clitic_hosts():
    """D6: valid hosts per clitic. n't: NT_HOSTS. Others: the words that host that clitic at least HOST_MIN_COUNT
    times in the train corpus (pronouns, nouns, and the that / what / there / let / how words DailyDialog uses)."""
    from dailydialog import PROCESSED_DIR
    counts = {c: Counter() for c in CLITICS}
    with open(PROCESSED_DIR / "dialogs_train.jsonl", encoding="utf-8") as f:
        for d in map(json.loads, f):
            for u in d["utterances"]:
                toks = tokenize(u)
                for i, c in clitics_of(toks):
                    counts[c][toks[i - 1]] += 1
    out = {c: frozenset(w for w, n in counts[c].items() if n >= HOST_MIN_COUNT) for c in CLITICS}
    return out | {"t": frozenset(NT_HOSTS)}


def host_mask(mlm, clitic):
    """Allowed-vocabulary mask restricted to the valid hosts of `clitic` (cached on the MLM object)."""
    cache = mlm.__dict__.setdefault("_host_masks", {})
    if clitic not in cache:
        m = np.zeros_like(mlm.allowed)
        for w in clitic_hosts()[clitic]:
            i = mlm.single_id(w)
            if i is not None:
                m[i] = True
        cache[clitic] = m
    return cache[clitic]


# ---------------------------------------------------------------- A6/A7 fixed tables

YES_NO = ["am", "is", "are", "was", "were", "do", "does", "did", "have", "has", "had", "can", "could", "will", "would",
          "shall", "should", "may", "might", "must"]
# D7: three cases; a pronoun is resampled within its own case. "you" is subject or object, "her" object or possessive
# (decided on the plaintext by the case tagger and sent in the identifier).
PRONOUNS = {
    "subject": ["i", "you", "we", "he", "she", "they"],
    "object": ["me", "you", "us", "him", "her", "them"],
    "possessive": ["my", "your", "our", "his", "her", "their", "mine", "yours", "ours", "theirs"],
}
TYPES = list(PRONOUNS)
# D3 pair map applied to the previous message's reference pronoun (the speaker always changes between turns), per case
# so that it stays inside the case table: i/we -> you, you -> i (subject); me/us -> you, you -> me (object);
# my/our -> your, your -> my, mine <-> yours (possessive); every other pronoun to itself.
PAIRMAP = {"subject": {"i": "you", "we": "you", "you": "i"},
           "object": {"me": "you", "us": "you", "you": "me"},
           "possessive": {"my": "your", "our": "your", "your": "my", "mine": "yours", "yours": "mine"}}
UNAMBIGUOUS_CASE = {p: c for c, ps in PRONOUNS.items() for p in ps if p not in ("you", "her")}


def pairmap(p, case):
    return PAIRMAP[case].get(p, p)


def pronoun_table(case, clitic=None):
    """D6/D7: pronoun table of a case; for a clitic host only the pronouns that are valid hosts of that clitic."""
    if clitic is None:
        return PRONOUNS[case]
    hosts = clitic_hosts()[clitic]
    return [p for p in PRONOUNS[case] if p in hosts]


def pronoun_case(token, tag, dep):
    """D7: case of a pronoun token from the tagger's fine tag and dependency label (None if not a pronoun)."""
    if token in UNAMBIGUOUS_CASE:
        return UNAMBIGUOUS_CASE[token]
    if token == "you":
        return "subject" if dep in ("nsubj", "nsubjpass", "csubj", "csubjpass", "expl") else "object"
    if token == "her":
        return "possessive" if tag == "PRP$" else "object"
    return None


def is_yes_no(tokens):
    """A6: Yes/No status = first token in the Yes/No table and a "?" in the message."""
    return bool(tokens) and tokens[0] in YES_NO and "?" in tokens


K_DEFAULT = 50  # A4: top-K per mask (calibrated per run, D8)

# ---------------------------------------------------------------- A8 seed codec

SEED_BYTES = 2      # word seeds and keyword IDs
CONTEXT_BYTES = 4   # D4: the context ID is 32 bits


def encode_index(i, n, rng, nbytes=SEED_BYTES):
    """A8: index i of a table of size n as i + n*r, r uniform, so a uniform seed decodes almost uniformly (mod n)."""
    if not 0 <= i < n:
        raise ValueError(f"index {i} outside table of size {n}")
    space = 1 << (8 * nbytes)
    if n > space:
        raise ValueError(f"table of size {n} does not fit in {nbytes} bytes")
    return i + n * rng.randrange(space // n)


def decode_index(s, n):
    return s % n


def u16s(values):
    return b"".join(int(v).to_bytes(SEED_BYTES, "big") for v in values)


def from_u16s(b):
    return [int.from_bytes(b[i:i + SEED_BYTES], "big") for i in range(0, len(b), SEED_BYTES)]


# ---------------------------------------------------------------- identifier

@dataclass
class Identifier:
    """Clear part of one message (A9: structural leakage)."""
    n_tokens: int
    keyword: list            # 0/1 per token
    yes_no: int              # 1: token 0 comes from the Yes/No table
    pronouns: list           # [(position, case, consistency)] in position order
    clitics: list = field(default_factory=list)   # D6: [(position of the apostrophe, clitic)]

    def bits(self):
        """Identifier size: keyword code + Yes/No bit + pronoun presence bit per token + (case: 2 bits, consistency)
        per pronoun + clitic presence bit per token + 3 bits (clitic type) per clitic."""
        return self.n_tokens + 1 + self.n_tokens + 3 * len(self.pronouns) + self.n_tokens + 3 * len(self.clitics)

    def to_dict(self):
        return {"n_tokens": self.n_tokens, "keyword": self.keyword, "yes_no": self.yes_no,
                "pronouns": [list(p) for p in self.pronouns], "clitics": [list(c) for c in self.clitics]}

    @classmethod
    def from_dict(cls, d):
        return cls(d["n_tokens"], d["keyword"], d["yes_no"], [tuple(p) for p in d["pronouns"]],
                   [tuple(c) for c in d["clitics"]])

    def signature(self):
        """Everything an observer learns from the identifier (anonymity-set diagnostic)."""
        return (self.n_tokens, tuple(self.keyword), self.yes_no, tuple(map(tuple, self.pronouns)),
                tuple(map(tuple, self.clitics)))

    def roles(self):
        """Role per token: "kw", "yn", ("pron", case, c), "c" (clitic, copied) or "gen" (filled by the masked LM)."""
        r = ["kw" if k else "gen" for k in self.keyword]
        if self.yes_no:
            r[0] = "yn"
        for pos, t, c in self.pronouns:
            r[pos] = ("pron", t, c)
        for pos, _ in self.clitics:
            r[pos] = r[pos + 1] = "c"
        return r

    def clitic_tokens(self):
        """Position -> copied token of every clitic position."""
        out = {}
        for pos, c in self.clitics:
            out[pos], out[pos + 1] = "'", c
        return out

    def hosts(self):
        """Position -> clitic for every host that is not itself a clitic token (its table is host-filtered)."""
        ct = self.clitic_tokens()
        return {pos - 1: c for pos, c in self.clitics if pos - 1 not in ct}


def reference_pronoun(prev_tokens, prev_id, ptype):
    """D3: reference for a consistency bit = first pronoun of the same case in the previous (decoded) message."""
    if prev_id is None:
        return None
    for pos, t, _ in prev_id.pronouns:
        if t == ptype:
            return prev_tokens[pos]
    return None


# ---------------------------------------------------------------- masked-LM filling (A4)

@dataclass
class FillItem:
    """One sequence for left-to-right filling. pieces: ids with MASK at the positions to fill (in fill order)."""
    pieces: list
    slots: list              # piece index of each general token, in token order (= fill order, left to right)
    masks: list = None       # per slot an allowed-vocabulary mask (D6 host filter) or None (mlm.allowed)
    tables: list = field(default_factory=list)
    chosen: list = field(default_factory=list)
    rank: list = field(default_factory=list)       # strict-greater count of the chosen id's logit inside its table
    logprob: list = field(default_factory=list)    # log-softmax over the allowed vocabulary of the chosen id
    aborted: int = None      # slot index at which `choose` returned None


def fill(mlm, items, choose, k):
    """Left-to-right filling of every item, batched across items: one forward per slot index.

    At step t, slot t of each active item is predicted with the tokens chosen at slots < t in place and slots > t still
    [MASK]. The table is the top-k allowed ids, *ordered by id*, so its order does not depend on near-tied logits (only
    membership at the rank-k boundary does). choose(item_index, step, table, logits) returns the chosen id or None
    (abort this item).
    """
    for t in range(max((len(x.slots) for x in items), default=0)):
        active = [j for j, x in enumerate(items) if t < len(x.slots) and x.aborted is None]
        if not active:
            continue
        logits = mlm.logits([items[j].pieces for j in active], [items[j].slots[t] for j in active])
        for row, j in zip(logits, active):
            x = items[j]
            allowed = mlm.allowed if x.masks is None or x.masks[t] is None else x.masks[t]
            table = topk_table(row, allowed, k)
            c = choose(j, t, table, row)
            if c is None:
                x.aborted = t
                continue
            x.tables.append(table)
            x.chosen.append(c)
            x.rank.append(int(np.sum(row[table] > row[c])))
            x.logprob.append(float(log_softmax_at(row, allowed, c)))
            x.pieces[x.slots[t]] = c
    return items


def topk_table(row, allowed, k):
    """Top-k allowed ids by logit (ties broken by lower id), returned sorted by id."""
    ids = np.flatnonzero(allowed)
    v = row[ids]
    order = np.lexsort((ids, -v))[:k]  # primary: logit descending, secondary: id ascending
    return np.sort(ids[order])


def log_softmax_at(row, allowed, c):
    v = row[allowed].astype(np.float64)
    m = v.max()
    return float(row[c] - m - math.log(np.exp(v - m).sum()))


# ---------------------------------------------------------------- message structure (phase 1, plaintext side)

@dataclass
class Structure:
    """Plaintext side of one message: tokens, identifier, and the index of every general token in its table."""
    tokens: list
    identifier: Identifier
    gen_index: list          # per general token (left to right), its index in the id-ordered table
    forced: list             # positions forced to keyword status (A5)
    kb_keywords: list        # positions that are KeyBERT keywords (A2), after the D6 exclusions
    rank: list = None        # MLM rank / log-prob of the real general tokens (S4r on the real side)
    logprob: list = None
    gen_size: list = None    # per general token, its table size (K, or fewer for a host-filtered table, D6)


def n_content(tokens, stop_words):
    """A2: content tokens = words of >= 2 characters (CountVectorizer's default pattern) not in the stop list."""
    return sum(1 for t in tokens if re.fullmatch(r"[a-z0-9]{2,}", t) and t not in stop_words)


def keyword_top_n(tokens, stop_words):
    """A2: top_n = max(1, round(0.4 x content tokens)), round half up; 0 when there is no content token."""
    n = n_content(tokens, stop_words)
    return 0 if n == 0 else max(1, int(0.4 * n + 0.5))


def clitic_layout(tokens):
    """D6: (clitics, clitic token positions, host position -> clitic) of a plaintext message."""
    cl = clitics_of(tokens)
    cpos = {p for i, _ in cl for p in (i, i + 1)}
    return cl, cpos, {i - 1: c for i, c in cl if i - 1 not in cpos}


def keybert_positions(tokens, kws):
    """D6: KeyBERT keyword positions minus clitic tokens and n't hosts (a keyword from another context in front of
    n't would always be ungrammatical)."""
    _, cpos, hosts = clitic_layout(tokens)
    return {i for i in kws if i not in cpos and hosts.get(i) != "t"}


def base_identifier(tokens, kw_positions, prev_tokens, prev_id, cases):
    """Identifier given the keyword positions; pronoun/Yes-No roles go to non-keyword, non-clitic tokens only (D3, A6,
    D6). cases: per token the pronoun case from the tagger (D7) or None. A pronoun that hosts a clitic is a subject
    pronoun with the host-filtered table; if it is not in that table it is left to the general table (and forced if
    it is not in there either)."""
    cl, cpos, hosts = clitic_layout(tokens)
    kw = [1 if i in kw_positions and i not in cpos else 0 for i in range(len(tokens))]
    yn = int(is_yes_no(tokens) and not kw[0] and 0 not in hosts)
    prons = []
    for i, tok in enumerate(tokens):
        if kw[i] or (yn and i == 0) or i in cpos or cases[i] is None:
            continue
        case = "subject" if i in hosts and tok in PRONOUNS["subject"] else cases[i]
        if tok not in pronoun_table(case, hosts.get(i)):
            continue
        ref = reference_pronoun(prev_tokens, prev_id, case)
        prons.append((i, case, int(ref is not None and pairmap(ref, case) == tok)))
    return Identifier(len(tokens), kw, yn, prons, cl)


def build_structures(mlm, messages, k):
    """Phase 1 for many messages at once: forced keywords (A5) and table indices of the real general tokens.

    messages: [(tokens, keyword positions from KeyBERT, previous tokens or None, previous Identifier or None,
    pronoun case per token)]. The previous message's identifier must be final, so the caller passes conversations one
    turn index at a time (or one message at a time). A real general token that is not a single allowed wordpiece is
    forced up front; one that is outside its top-k table forces a restart of that message with the token as a
    keyword, until no token is forced. The final pass is exactly what decryption under the correct key recomputes, as
    long as `mlm` gives the same logits for the same sequence (run encryption and correct-key decryption with the same
    batch shape, see b1_decoys.py).
    """
    state = []
    messages = [(tokens, keybert_positions(tokens, kws), *rest) for tokens, kws, *rest in messages]
    for tokens, kws, *_ in messages:
        _, cpos, _ = clitic_layout(tokens)
        forced = {i for i, t in enumerate(tokens) if i not in kws and i not in cpos and mlm.single_id(t) is None}
        state.append({"forced": forced, "done": None})
    # The forced set only grows (one token per message per round), so this ends within len(tokens) + 1 rounds.
    for _ in range(max(len(m[0]) for m in messages) + 1):
        todo = [j for j, s in enumerate(state) if s["done"] is None]
        if not todo:
            break
        items, ids, targets = [], {}, {}
        for j in todo:
            tokens, kws, prev_tokens, prev_id, cases = messages[j]
            ident = base_identifier(tokens, set(kws) | state[j]["forced"], prev_tokens, prev_id, cases)
            pieces, slots, tg, masks = sequence_pieces(mlm, tokens, ident)
            ids[len(items)] = (j, ident)
            targets[len(items)] = tg
            items.append(FillItem(pieces, slots, masks))

        def choose(i, t, table, row):
            c = targets[i][t]
            return c if c in set(table.tolist()) else None
        fill(mlm, items, choose, k)
        for i, x in enumerate(items):
            j, ident = ids[i]
            gen_pos = [p for p, r in enumerate(ident.roles()) if r == "gen"]
            if x.aborted is not None:
                state[j]["forced"].add(gen_pos[x.aborted])
                continue
            tokens, kws = messages[j][:2]
            gi = [int(np.searchsorted(tb, c)) for tb, c in zip(x.tables, x.chosen)]
            state[j]["done"] = Structure(tokens, ident, gi, sorted(state[j]["forced"]), sorted(kws), x.rank, x.logprob,
                                         [len(tb) for tb in x.tables])
    if any(s["done"] is None for s in state):
        raise RuntimeError("forced-keyword iteration did not converge")
    return [s["done"] for s in state]


def sequence_pieces(mlm, tokens, ident):
    """Wordpieces of a message for the MLM: known tokens as their pieces, general tokens as one [MASK] each.

    Returns (pieces with [CLS]/[SEP], piece index of each general token, target id of each general token, per general
    token its host-filtered allowed mask or None, D6).
    """
    hosts = ident.hosts()
    pieces, slots, targets, masks = [mlm.cls_id], [], [], []
    for p, (tok, r) in enumerate(zip(tokens, ident.roles())):
        if r == "gen":
            slots.append(len(pieces))
            pieces.append(mlm.mask_id)
            targets.append(mlm.single_id(tok) if tok is not None else None)
            masks.append(host_mask(mlm, hosts[p]) if p in hosts else None)
        else:
            pieces += mlm.pieces(tok)
    pieces.append(mlm.sep_id)
    return pieces, slots, targets, masks


# ---------------------------------------------------------------- context list (A3)

def conversation_context(structures):
    """A3: ordered set (first appearance) of the keyword tokens (KeyBERT + forced) of a conversation."""
    seen = []
    for s in structures:
        for tok, k in zip(s.tokens, s.identifier.keyword):
            if k and tok not in seen:
                seen.append(tok)
    return tuple(seen)


def build_context_list(contexts):
    """Public list C: non-empty context sets, deduplicated, first occurrence wins."""
    out, index = [], {}
    for c in contexts:
        c = tuple(c)
        if c and c not in index:
            index[c] = len(out)
            out.append(c)
    return out, index


# ---------------------------------------------------------------- encryption (A8, A9)

@dataclass
class Ciphertext:
    context: bytes       # nonce || CTR(32-bit context ID)
    messages: list       # [(Identifier, nonce || CTR(word seeds || keyword IDs))]

    def message_bytes(self):
        """Bytes per message on the wire: ciphertext + identifier (rounded up to bytes)."""
        return [len(c) + -(-ident.bits() // 8) for ident, c in self.messages]


def encrypt_conversation(key, structures, context, C, C_index, rng, k=None):
    """Encrypt a conversation whose phase-1 structures are known. rng: random.Random for r values and nonces."""
    k = K_DEFAULT if k is None else k
    if context:
        cid = encode_index(C_index[context], len(C), rng, CONTEXT_BYTES)
    else:  # no keyword anywhere: the context ID is never used, send a uniform one
        cid = rng.randrange(1 << (8 * CONTEXT_BYTES))
    nonce = rng.randbytes(NONCE_BYTES)
    head = nonce + _ctr(key, nonce, cid.to_bytes(CONTEXT_BYTES, "big"))
    msgs = []
    for s in structures:
        ident, roles = s.identifier, s.identifier.roles()
        hosts = ident.hosts()
        words, kwids, gi, gs = [], [], iter(s.gen_index), iter(s.gen_size)
        for p, (tok, r) in enumerate(zip(s.tokens, roles)):
            if r == "c":    # D6: copied in the identifier, no seed
                continue
            if r == "kw":
                words.append(0)
                kwids.append(encode_index(context.index(tok), len(context), rng))
            elif r == "yn":
                words.append(encode_index(YES_NO.index(tok), len(YES_NO), rng))
            elif r == "gen":
                words.append(encode_index(next(gi), next(gs), rng))
            else:
                table = pronoun_table(r[1], hosts.get(p))
                words.append(encode_index(table.index(tok), len(table), rng))
        nonce = rng.randbytes(NONCE_BYTES)
        msgs.append((ident, nonce + _ctr(key, nonce, u16s(words) + u16s(kwids))))
    return Ciphertext(head, msgs)




# ---------------------------------------------------------------- decryption (batched over keys)

@dataclass
class Decryption:
    tokens: list         # per message
    rank: list           # per message, per general token
    logprob: list
    context: tuple       # decoded context set (context')
    sizes: list = field(default_factory=list)   # per message, per general token: table size

    @property
    def context_size(self):
        return len(self.context)


def decrypt_conversation(mlm, keys, ct, C, k=K_DEFAULT):
    """Decrypt one conversation under every key in `keys`, the keys batched through the MLM. Returns [Decryption]."""
    n = len(keys)
    contexts = []
    for key in keys:
        cid = int.from_bytes(_ctr(key, ct.context[:NONCE_BYTES], ct.context[NONCE_BYTES:]), "big")
        contexts.append(C[decode_index(cid, len(C))])
    out = [Decryption([], [], [], c) for c in contexts]
    prev_tokens, prev_id = [None] * n, None
    for ident, c in ct.messages:
        roles = ident.roles()
        hosts, copied = ident.hosts(), ident.clitic_tokens()
        seeded = [p for p, r in enumerate(roles) if r != "c"]
        n_kw = sum(ident.keyword)
        toks_all, items = [], []
        for j, key in enumerate(keys):
            stream = from_u16s(_ctr(key, c[:NONCE_BYTES], c[NONCE_BYTES:]))
            words = dict(zip(seeded, stream[:len(seeded)]))
            kwids = stream[len(seeded):len(seeded) + n_kw]
            toks, kw_iter = [], iter(kwids)
            for p, r in enumerate(roles):
                if r == "c":
                    toks.append(copied[p])
                elif r == "kw":
                    toks.append(contexts[j][decode_index(next(kw_iter), len(contexts[j]))])
                elif r == "yn":
                    toks.append(YES_NO[decode_index(words[p], len(YES_NO))])
                elif r == "gen":
                    toks.append(None)
                else:
                    _, t, cons = r
                    table = pronoun_table(t, hosts.get(p))
                    tok = table[decode_index(words[p], len(table))]
                    if cons:
                        ref = reference_pronoun(prev_tokens[j], prev_id, t)
                        # D6: under a wrong key the paired pronoun may not fit the clitic; then the table pick stays
                        if ref is not None and pairmap(ref, t) in table:
                            tok = pairmap(ref, t)
                    toks.append(tok)
            toks_all.append((toks, words))
            pieces, slots, _, masks = sequence_pieces(mlm, toks, ident)
            items.append(FillItem(pieces, slots, masks))
        gen_pos = [p for p, r in enumerate(roles) if r == "gen"]

        def choose(i, t, table, row):
            return int(table[decode_index(toks_all[i][1][gen_pos[t]], len(table))])
        fill(mlm, items, choose, k)
        for j, x in enumerate(items):
            toks = toks_all[j][0]
            for p, cid in zip(gen_pos, x.chosen):
                toks[p] = mlm.vocab[cid]
            out[j].tokens.append(toks)
            out[j].rank.append(x.rank)
            out[j].logprob.append(x.logprob)
            out[j].sizes.append([len(tb) for tb in x.tables])
            prev_tokens[j] = toks
        prev_id = ident
    return out


# ---------------------------------------------------------------- B1 DTE likelihood (A_DTE, D1)

def dte_bits(identifiers, context_size, n_context_list, gen_sizes):
    """-log2 P(candidate) under B1's decoding with a uniform seed (D1), split per message.

    Per conversation log2|C| for the context ID (counted in the first message); per message: log2|context'| per
    keyword slot, log2 20 for a Yes/No first word, log2 |P_case| (host-filtered, D6) per pronoun with consistency 0
    (consistency 1 is deterministic given the previous message), log2 |table| per general token (gen_sizes: per
    message the table sizes, K or fewer for a host, fixed by the identifier), 0 for a copied clitic token. Only
    |context'| differs between the candidates of one ciphertext, which is why A_DTE is degenerate for B1.
    """
    out = []
    for i, (ident, sizes) in enumerate(zip(identifiers, gen_sizes)):
        b = math.log2(n_context_list) if i == 0 else 0.0
        hosts, gs = ident.hosts(), iter(sizes)
        for p, r in enumerate(ident.roles()):
            if r == "kw":
                b += math.log2(context_size)
            elif r == "yn":
                b += math.log2(len(YES_NO))
            elif r == "gen":
                b += math.log2(next(gs))
            elif r != "c" and r[2] == 0:
                b += math.log2(len(pronoun_table(r[1], hosts.get(p))))
        out.append(b)
    return out


# ---------------------------------------------------------------- deterministic per-dialog randomness

def dialog_seed(seed, dialog_id, purpose):
    """Stable 64-bit seed per (run seed, dialog, purpose); independent of iteration order, so resuming is exact."""
    h = hashlib.sha256(f"{seed}|{dialog_id}|{purpose}".encode()).digest()
    return int.from_bytes(h[:8], "big")


# ---------------------------------------------------------------- real models

class ElectraMLM:
    """ELECTRA generator as the masked LM (A4). Allowed table entries: single wordpieces that are valid A1 tokens."""

    def __init__(self, name="google/electra-base-generator", device="cpu"):
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForMaskedLM.from_pretrained(name).to(device).eval()
        self.device = device
        self.vocab = self.tok.convert_ids_to_tokens(list(range(len(self.tok))))
        special = set(self.tok.all_special_ids)
        self.allowed = np.array([i not in special and not v.startswith("##") and not v.startswith("[")
                                 and table_token(v) for i, v in enumerate(self.vocab)])
        self.cls_id, self.sep_id, self.mask_id = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.mask_token_id
        self.pad_id = self.tok.pad_token_id
        self._index = {v: i for i, v in enumerate(self.vocab)}
        self._pieces = {}

    def pieces(self, word):
        if word not in self._pieces:
            self._pieces[word] = self.tok.convert_tokens_to_ids(self.tok.tokenize(word)) or [self.tok.unk_token_id]
        return self._pieces[word]

    def single_id(self, word):
        i = self._index.get(word)
        return i if i is not None and self.allowed[i] and self.pieces(word) == [i] else None

    def logits(self, seqs, positions):
        torch = self.torch
        n = max(map(len, seqs))
        ids = torch.full((len(seqs), n), self.pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), n), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, :len(s)] = 1
        with torch.no_grad():
            out = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits
        rows = out[torch.arange(len(seqs)), torch.tensor(positions)]
        return rows.float().cpu().numpy()


class SpacyCaser:
    """D7: pronoun case per token from spaCy en_core_web_sm (tagger + parser) run on the A1 tokens as given, CPU.
    Only messages with an ambiguous pronoun ("you", "her") are parsed; every other case is fixed by the word."""

    def __init__(self, model="en_core_web_sm"):
        import spacy
        from spacy.tokens import Doc
        self.nlp = spacy.load(model, disable=["ner", "lemmatizer"])
        self.Doc = Doc

    def __call__(self, token_lists):
        out = [[UNAMBIGUOUS_CASE.get(t) for t in toks] for toks in token_lists]
        amb = [j for j, toks in enumerate(token_lists) if "you" in toks or "her" in toks]
        docs = self.nlp.pipe((self.Doc(self.nlp.vocab, words=token_lists[j]) for j in amb), batch_size=256)
        for j, doc in zip(amb, docs):
            out[j] = [pronoun_case(t.text, t.tag_, t.dep_) for t in doc]
        return out


class KeyBERTExtractor:
    """A2: KeyBERT with all-MiniLM-L6-v2, unigrams, English stop words, top_n per message from keyword_top_n."""

    def __init__(self, model="all-MiniLM-L6-v2", device="cpu"):
        from keybert import KeyBERT
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        self.kb = KeyBERT(SentenceTransformer(model, device=device))
        self.stop_words = ENGLISH_STOP_WORDS

    def __call__(self, token_lists):
        """Keyword positions per message (all occurrences of each returned keyword)."""
        out = [set() for _ in token_lists]
        by_n = {}
        for j, toks in enumerate(token_lists):
            n = keyword_top_n(toks, self.stop_words)
            if n:
                by_n.setdefault(n, []).append(j)
        for n, js in by_n.items():
            docs = [detokenize(token_lists[j]) for j in js]
            res = self.kb.extract_keywords(docs, keyphrase_ngram_range=(1, 1), stop_words="english", top_n=n)
            if len(docs) == 1 and (not res or isinstance(res[0], tuple)):
                res = [res]
            for j, kws in zip(js, res):
                words = {w for w, _ in kws}
                out[j] = {i for i, t in enumerate(token_lists[j]) if t in words}
        return out
