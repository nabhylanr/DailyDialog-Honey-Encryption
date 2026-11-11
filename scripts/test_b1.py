"""Model-free tests of src/b1.py with the stub MLM and keyword extractor (no downloads, CPU, ~1 min).

    python scripts/test_b1.py
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import chisquare

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from b1 import (PRONOUNS, YES_NO, b1_normalize, bad_words, build_context_list, build_structures, clitic_hosts,
                clitics_of, conversation_context, decode_index, decrypt_conversation, detokenize, dte_bits,
                encode_index, encrypt_conversation, pairmap, pronoun_case, pronoun_table, reference_pronoun,
                table_token, tokenize)
from b1_stub import StubCaser, StubKeywords, StubMLM
from cipher import KDFParams, derive_key
from dailydialog import PROCESSED_DIR

with open(PROCESSED_DIR / "dialogs_test.jsonl", encoding="utf-8") as f:
    TEST = [json.loads(l) for l in f]
CORPUS = [tokenize(u) for d in TEST for u in d["utterances"]]


def check(name, cond):
    print(f"{'ok  ' if cond else 'FAIL'} {name}")
    if not cond:
        sys.exit(1)


def test_tokenization():
    utts = [u for d in TEST for u in d["utterances"]]
    check(f"A1 tokenize(detokenize(t)) == t on all {len(utts)} test messages",
          all(tokenize(detokenize(tokenize(u))) == tokenize(u) for u in utts))
    check("A1 b1_normalize is idempotent", all(b1_normalize(b1_normalize(u)) == b1_normalize(u) for u in utts))
    check("A1 example", detokenize(tokenize("I don't know, Mr. Smith ($5.50)!")) == "i don't know, mr. smith ($5.50)!")


def test_codec():
    rng = random.Random(0)
    check("A8 decode(encode(i)) == i", all(decode_index(encode_index(i, n, rng), n) == i
                                           for n in (2, 19, 50, 11, 9301) for i in range(n)))
    check("A8 seeds fit 16 bits", all(encode_index(49, 50, rng) < 65536 for _ in range(1000)))
    # a uniform 16-bit seed decodes near-uniformly mod 50 (bias at most 1/1310)
    counts = Counter(decode_index(s, 50) for s in range(65536))
    check("A8 modulo bias mod 50 <= 1/1310", max(counts.values()) / min(counts.values()) - 1 <= 1 / 1310 + 1e-12)
    counts = Counter(decode_index(s, 9301) for s in range(0, 1 << 32, 4099))
    check("D4 32-bit context ID: near-uniform mod |C|", chisquare(list(counts.values())).pvalue > 1e-3)


def test_pairmap():
    check("D3/D7 pairmap i->you, you->i (subject), you->me (object), my->your, ours->ours",
          (pairmap("i", "subject"), pairmap("you", "subject"), pairmap("you", "object"), pairmap("my", "possessive"),
           pairmap("ours", "possessive")) == ("you", "i", "me", "your", "ours"))
    check("D3/D7 pairmap stays inside the case table",
          all(pairmap(p, t) in PRONOUNS[t] for t in PRONOUNS for p in PRONOUNS[t]))
    check("D7 cases: you nsubj -> subject, you dobj -> object, her PRP$ -> possessive, her PRP -> object, him -> object",
          (pronoun_case("you", "PRP", "nsubj"), pronoun_case("you", "PRP", "dobj"), pronoun_case("her", "PRP$", "poss"),
           pronoun_case("her", "PRP", "dobj"), pronoun_case("him", "PRP", "nsubj"), pronoun_case("the", "DT", "det"))
          == ("subject", "object", "possessive", "object", "object", None))


def test_tables_and_clitics():
    check("D5 table vocabulary: no non-ASCII, no bad word, no apostrophe",
          not table_token("\u2019") and not table_token("caf\u00e9") and not table_token("fuck")
          and not table_token("'") and table_token("house") and table_token("."))
    check(f"D5 bad-word list loaded ({len(bad_words())} single tokens)", len(bad_words()) > 200 and "pussy" in bad_words())
    toks = tokenize("I don't know, it's what I'm saying. Shouldn't've. 'Hello' o'clock")
    check("D6 clitics_of finds n't 's 'm and stacked 've, not quotes or o'clock",
          [(toks[i - 1], c) for i, c in clitics_of(toks)]
          == [("don", "t"), ("it", "s"), ("i", "m"), ("shouldn", "t"), ("t", "ve")])
    h = clitic_hosts()
    check("D6 hosts: n't = the given list; 'm hosts include i; 's hosts include it/that/let",
          "don" in h["t"] and "can" in h["t"] and "the" not in h["t"] and "i" in h["m"]
          and {"it", "that", "let"} <= h["s"])
    check("D6/D7 host-filtered pronoun tables: 'm -> [i], 're excludes he", pronoun_table("subject", "m") == ["i"]
          and "he" not in pronoun_table("subject", "re") and "you" in pronoun_table("subject", "re"))


CRAFTED = ("crafted-0", [tokenize(u) for u in [
    "I'm sure you're right, but can't you see it's late?", "Don't worry, I'll call her when she's home.",
    "Thank you! You've been great; we'd love to see her house.", "Isn't it nice? It's what I've said.",
    "You shouldn't've told him that.", "I'd say they'll come, won't they?"]])


def structures_of(mlm, kwx, caser, ms):
    kws, cases, ss = kwx(ms), caser(ms), []
    for m, kw, cs in zip(ms, kws, cases):
        prev = ss[-1] if ss else None
        ss += build_structures(mlm, [(m, kw, prev.tokens if prev else None, prev.identifier if prev else None, cs)], 50)
    return ss


def setup(n_dialogs=6, turns=8, train=150, jitter=0.0):
    mlm, kwx, caser = StubMLM(CORPUS, jitter=jitter), StubKeywords(), StubCaser()
    ds = [d for d in TEST if len(d["utterances"]) >= turns][:n_dialogs]
    dialogs = [(d["id"], [tokenize(u) for u in d["utterances"][:turns]]) for d in ds] + [CRAFTED]
    ss_all = [structures_of(mlm, kwx, caser, ms) for _, ms in dialogs]
    train_ctx = []
    with open(PROCESSED_DIR / "dialogs_train.jsonl", encoding="utf-8") as f:
        for l, _ in zip(f, range(train)):
            ms = [t for t in (tokenize(u) for u in json.loads(l)["utterances"]) if t]
            train_ctx.append(conversation_context(structures_of(mlm, kwx, caser, ms)))
    C, C_index = build_context_list(train_ctx + [conversation_context(ss) for ss in ss_all])
    return mlm, dialogs, ss_all, C, C_index


def test_round_trip_and_decoys():
    mlm, dialogs, ss_all, C, C_index = setup()
    params = KDFParams()
    n_msgs, wrong_gen, n_cl, n_case = 0, [], 0, Counter()
    for (did, ms), ss in zip(dialogs, ss_all):
        ctx = conversation_context(ss)
        check(f"{did}: real context is its own entry of C", ctx == () or C[C_index[ctx]] == ctx)
        key = derive_key("pw-" + did, b"0" * 16, params)
        ct = encrypt_conversation(key, ss, ctx, C, C_index, random.Random(1))
        dec = decrypt_conversation(mlm, [key], ct, C)[0]
        check(f"{did}: correct key recovers every message exactly", dec.tokens == ms)
        check(f"{did}: rank/log-prob of the real side recomputed identically",
              [x for m in dec.rank for x in m] == [x for s in ss for x in s.rank])
        wrong = [random.Random(j).randbytes(32) for j in range(40)]
        decs = decrypt_conversation(mlm, wrong, ct, C)
        for d in decs:
            for t, (toks, s) in enumerate(zip(d.tokens, ss)):
                ident, roles = s.identifier, s.identifier.roles()
                hosts, copied = ident.hosts(), ident.clitic_tokens()
                assert len(toks) == len(ms[t])
                for p, r in enumerate(roles):
                    if r == "kw":
                        assert toks[p] in d.context
                    elif r == "yn":
                        assert toks[p] in YES_NO
                    elif r == "c":
                        assert toks[p] == copied[p] == ms[t][p]
                    elif r != "gen":
                        table = pronoun_table(r[1], hosts.get(p))
                        assert toks[p] in table
                        ref = reference_pronoun(d.tokens[t - 1], ss[t - 1].identifier, r[1]) if t else None
                        if r[2] and ref is not None and pairmap(ref, r[1]) in table:
                            assert toks[p] == pairmap(ref, r[1])
                    else:
                        assert mlm.single_id(toks[p]) is not None and table_token(toks[p])
                        if p in hosts:
                            assert toks[p] in clitic_hosts()[hosts[p]], (toks[p], hosts[p])
        gs = [s.gen_size for s in ss]
        bits = [dte_bits([s.identifier for s in ss], d.context_size, len(C), gs) for d in decs]
        n_kw = [sum(s.identifier.keyword) for s in ss]
        for b, d in zip(bits, decs):  # D1: only the |context'| term differs between candidates
            ref = dte_bits([s.identifier for s in ss], 1, len(C), gs)
            assert d.sizes == gs and all(math.isclose(x - y, k * math.log2(d.context_size))
                                         for x, y, k in zip(b, ref, n_kw))
        n_msgs += len(ms)
        # wrong-key ranks inside full-size (K = 50) tables; host-filtered tables are smaller
        for d in decs:
            wrong_gen += [r for m, sz in zip(d.rank, d.sizes) for r, z in zip(m, sz) if z == 50]
        n_cl += sum(len(s.identifier.clitics) for s in ss)
        n_case.update(t for s in ss for _, t, _ in s.identifier.pronouns)
    check(f"round trip exact on {n_msgs} messages ({n_cl} clitics, pronoun cases {dict(n_case)}); decoys respect the "
          f"clear identifier (roles, YN, case tables, host filters, copied clitics, consistency, table vocabulary); "
          f"A_DTE differs only through |context'|", n_cl > 10 and len(n_case) == 3)
    # wrong-key tokens are uniform over their table, so their logit rank inside the table is uniform on 0..49
    c = np.bincount(wrong_gen, minlength=50)
    check(f"wrong-key general tokens: rank in table uniform on 0..49 (chi-square p = {chisquare(c).pvalue:.3f})",
          chisquare(c).pvalue > 1e-3)


def test_batch_shape():
    """With batch-dependent float noise the correct key must be decrypted with batch 1, as the driver does."""
    mlm, dialogs, ss_all, C, C_index = setup(n_dialogs=3, train=50, jitter=1e-3)
    ok1 = okb = 0
    for (did, ms), ss in zip(dialogs, ss_all):
        ctx = conversation_context(ss)
        key = derive_key("pw-" + did, b"0" * 16, KDFParams())
        ct = encrypt_conversation(key, ss, ctx, C, C_index, random.Random(1))
        ok1 += decrypt_conversation(mlm, [key], ct, C)[0].tokens == ms
        wrong = [random.Random(j).randbytes(32) for j in range(99)]
        okb += decrypt_conversation(mlm, [key] + wrong, ct, C)[0].tokens == ms
    n = len(dialogs)
    check(f"jitter 1e-3: batch-1 correct-key decryption exact on {ok1}/{n} dialogs (batch 100: {okb}/{n})", ok1 == n)


if __name__ == "__main__":
    test_tokenization()
    test_codec()
    test_pairmap()
    test_tables_and_clitics()
    test_round_trip_and_decoys()
    test_batch_shape()
    print("all B1 tests passed")
