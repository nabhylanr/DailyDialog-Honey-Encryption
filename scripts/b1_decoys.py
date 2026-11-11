"""Baseline B1 (Firza & Barmawi 2026): encrypt the evaluated test dialogs, decrypt each under the correct key and 99
wrong keys, and write the files the evaluation reads. Assumptions: docs/b1_assumptions.md.

Dialogs: exactly the real dialogs FED scored at that length (outputs/fed_478 for 8 turns, outputs/fed_t10 for 10
turns; source "real" in scores_conditional.csv), in that order, cut to that length.

Phases (each cached, so an interrupted run resumes):
1. Train contexts (shared by both lengths, <out-root>/contexts_train_v2_k<K>.jsonl): KeyBERT keywords, pronoun cases
   (spaCy, D7) and forced keywords (A5) of every message of data/processed/dialogs_train.jsonl, batched across dialogs. Gives the train part of the
   public context list C and the identifier signatures for the anonymity-set diagnostic.
2. Evaluated dialogs (<out>/structures.jsonl): the same, one message at a time (batch 1), which is the batch shape the
   correct-key decryption uses, so the round trip is exact. Then C = train contexts + evaluated contexts (D2).
3. Per dialog (<out>/progress.jsonl, one line per dialog): Argon2id key from a random password, encryption, decryption
   under the correct key (batch 1, asserted to equal the B1-normalized plaintext) and under 99 uniform wrong keys
   (batched). Candidate 0 is the correct key, candidate 1 is the decoy used by FED / lexical / distinguishing.

Outputs in <out>: decoys.jsonl (variant B1, same schema as eval_dte.py), real_b1.jsonl (variant B1_real: the real side,
A10), progress.jsonl (all 100 decryptions per dialog, key-guessing input), decoy.csv, decoy_examples.md, context_list.json, report.json.

K: from scripts/b1_calibrate_k.py (outputs/b1/k_calibration.json, D8); scripts/run_b1.sh passes it.

    python scripts/b1_decoys.py --turns 8 --k K --smoke 5    # prints plaintext / correct key / 3 wrong keys, then stops
    python scripts/b1_decoys.py --turns 8 --k K              # outputs/b1
    python scripts/b1_decoys.py --turns 10 --k K             # outputs/b1/t10
    python scripts/b1_decoys.py --turns 8 --stub --smoke 5 --train-limit 200 --out outputs/b1/stub_test   # no models
"""
import argparse
import json
import random
import statistics
import string
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from b1 import (K_DEFAULT, Identifier, Structure, b1_normalize, build_context_list, build_structures,
                conversation_context, decrypt_conversation, detokenize, dialog_seed, dte_bits, encrypt_conversation,
                tokenize)
from cipher import KDFParams, derive_key
from dailydialog import PROCESSED_DIR

RUNS = {8: "outputs/fed_478", 10: "outputs/fed_t10"}
OUT = {8: "outputs/b1", 10: "outputs/b1/t10"}
OUR_MESSAGE_BYTES = 144  # A1-A4 / B2 at 1024-bit seeds: 16-byte nonce + 128-byte seed, every message
SCHEME = "v2"  # D5-D8 (ASCII / bad-word tables, clitics, pronoun cases, calibrated K); caches are tagged with it


def log(msg, t0):
    print(f"[{(time.perf_counter() - t0) / 60:6.1f} min] {msg}", flush=True)


def eval_dialogs(turns, limit=None):
    ids = pd.read_csv(ROOT / RUNS[turns] / "scores_conditional.csv", dtype={"dialog": str})
    ids = ids.loc[ids["source"] == "real", "dialog"].tolist()
    with open(PROCESSED_DIR / "dialogs_test.jsonl", encoding="utf-8") as f:
        real = {d["id"]: d["utterances"] for d in map(json.loads, f)}
    out = [(i, [tokenize(u) for u in real[i][:turns]]) for i in ids]
    if any(len(t) != turns or any(not m for m in t) for _, t in out):
        sys.exit("an evaluated dialog is too short or has an empty message")
    return out[:limit]


def per_message(values, dialogs):
    it = iter(values)
    return [[next(it) for _ in ms] for _, ms in dialogs]


def structures_by_turn(mlm, kwx, caser, dialogs, k, batch, t0=None, label=""):
    """Phase 1 over many dialogs, one turn index at a time (the previous identifier must be final), chunked."""
    flat = [m for _, ms in dialogs for m in ms]
    kw, cases = per_message(kwx(flat), dialogs), per_message(caser(flat), dialogs)
    out = [[None] * len(ms) for _, ms in dialogs]
    for t in range(max(len(ms) for _, ms in dialogs)):
        todo = [j for j, (_, ms) in enumerate(dialogs) if t < len(ms)]
        for c in range(0, len(todo), batch):
            js = todo[c:c + batch]
            msgs = [(dialogs[j][1][t], kw[j][t], dialogs[j][1][t - 1] if t else None,
                     out[j][t - 1].identifier if t else None, cases[j][t]) for j in js]
            for j, s in zip(js, build_structures(mlm, msgs, k)):
                out[j][t] = s
        if t0 is not None:
            log(f"{label} turn {t + 1} done ({len(todo)} messages)", t0)
    return out


def s_to_dict(s):
    return {"tokens": s.tokens, "identifier": s.identifier.to_dict(), "gen_index": s.gen_index, "forced": s.forced,
            "kb_keywords": s.kb_keywords, "rank": s.rank, "logprob": s.logprob, "gen_size": s.gen_size}


def s_from_dict(d):
    return Structure(d["tokens"], Identifier.from_dict(d["identifier"]), d["gen_index"], d["forced"], d["kb_keywords"],
                     d["rank"], d["logprob"], d["gen_size"])


def train_contexts(a, mlm, kwx, caser, t0):
    lim = "" if a.train_limit is None else f"_{a.train_limit}"
    path = Path(a.out_root) / f"contexts_train_{SCHEME}_k{a.k}{lim}.jsonl"
    if path.exists():
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        log(f"train contexts from {path} ({len(rows)} dialogs)", t0)
        return rows
    with open(PROCESSED_DIR / "dialogs_train.jsonl", encoding="utf-8") as f:
        ds = [json.loads(l) for l in f]
    if a.train_limit is not None:
        ds = ds[:a.train_limit]
    dialogs = [(d["id"], [tokenize(u) for u in d["utterances"]]) for d in ds]
    dialogs = [(i, [m for m in ms if m]) for i, ms in dialogs]
    dialogs = [(i, ms) for i, ms in dialogs if ms]
    st = structures_by_turn(mlm, kwx, caser, dialogs, a.k, a.batch, t0, "train")
    rows = [{"id": i, "context": list(conversation_context(ss)),
             "signatures": [json.dumps(s.identifier.signature()) for s in ss],
             "forced": sum(len(s.forced) for s in ss), "tokens": sum(len(s.tokens) for s in ss)}
            for (i, _), ss in zip(dialogs, st)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    log(f"train contexts written to {path}", t0)
    return rows


def eval_structures(a, mlm, kwx, caser, dialogs, out, t0):
    path = out / "structures.jsonl"
    head = {"settings": {"scheme": SCHEME, "k": a.k, "turns": a.turns, "mlm": a.mlm, "keybert": a.keybert,
                         "stub": a.stub}}
    done = {}
    if path.exists():
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines and lines[0] != head:
            sys.exit(f"{path} was written with other settings; delete it or use another --out")
        for r in lines[1:]:
            done[r["dialog"]] = [s_from_dict(x) for x in r["structures"]]
    else:
        path.write_text(json.dumps(head) + "\n", encoding="utf-8")
    todo = [(i, ms) for i, ms in dialogs if i not in done]
    if todo:
        flat = [m for _, ms in todo for m in ms]
        it, it_c = iter(kwx(flat)), iter(caser(flat))
        with open(path, "a", encoding="utf-8") as f:
            for n, (i, ms) in enumerate(todo):
                ss = []
                for t, m in enumerate(ms):  # batch 1: same shape as the correct-key decryption
                    prev = ss[-1] if ss else None
                    ss += build_structures(mlm, [(m, next(it), prev.tokens if prev else None,
                                                  prev.identifier if prev else None, next(it_c))], a.k)
                f.write(json.dumps({"dialog": i, "structures": [s_to_dict(s) for s in ss]}) + "\n")
                f.flush()
                done[i] = ss
                if (n + 1) % 50 == 0:
                    log(f"structures {n + 1}/{len(todo)}", t0)
    return [done[i] for i, _ in dialogs]


def run_dialog(a, mlm, did, ss, C, C_index, KDF):
    context = conversation_context(ss)
    prng = random.Random(dialog_seed(a.seed, did, "password"))
    password = "".join(prng.choice(string.ascii_letters + string.digits) for _ in range(16))
    salt = prng.randbytes(16)
    key = derive_key(password, salt, KDF)
    ct = encrypt_conversation(key, ss, context, C, C_index, random.Random(dialog_seed(a.seed, did, "encrypt")), a.k)
    wrng = random.Random(dialog_seed(a.seed, did, "wrong-keys"))
    wrong = [wrng.randbytes(32) for _ in range(a.n_keys - 1)]  # D-default: uniform keys (KDF as random oracle)
    correct = decrypt_conversation(mlm, [key], ct, C, a.k)[0]   # batch 1, as at encryption
    ok = [d == s.tokens for d, s in zip(correct.tokens, ss)]
    decs = [correct] + decrypt_conversation(mlm, wrong, ct, C, a.k)
    idents = [s.identifier for s in ss]
    n_tok = sum(len(s.tokens) for s in ss)
    cands = []
    gen_sizes = [s.gen_size for s in ss]
    for d in decs:
        bits = dte_bits(idents, d.context_size, len(C), gen_sizes)
        rk = [x for m in d.rank for x in m]
        lp = [x for m in d.logprob for x in m]
        cands.append({"utterances": [detokenize(t) for t in d.tokens], "context_size": d.context_size,
                      "rank_mean": float(np.mean(rk)) if rk else 0.0, "logprob_mean": float(np.mean(lp)) if lp else 0.0,
                      "gen_tokens": len(rk), "bits_per_msg": sum(bits) / len(bits), "bits_per_token": sum(bits) / n_tok})
    return {"dialog": did, "round_trip": ok, "real": [detokenize(s.tokens) for s in ss],
            "message_bytes": ct.message_bytes(), "ciphertext_bytes": [len(c) for _, c in ct.messages],
            "identifier_bits": [i.bits() for i in idents], "context_header_bytes": len(ct.context),
            "context_size": len(context), "candidates": cands}


def flags(text):
    f = {"non_normalized": b1_normalize(text) != text, "empty": text.strip() == "", "unk": "[unk]" in text}
    return f | {"rejectable": any(f.values())}


def smoke_print(r, ss):
    print(f"\n=== {r['dialog']}  context |{r['context_size']}|  round trip: {all(r['round_trip'])}")
    c = r["candidates"]
    for t, s in enumerate(ss):
        idn = s.identifier
        roles = "".join("K" if x == "kw" else "Y" if x == "yn" else "g" if x == "gen" else "c" if x == "c" else
                        {"subject": "s", "object": "o", "possessive": "q"}[x[1]] + str(x[2]) for x in idn.roles())
        print(f"--- turn {t + 1}  roles {roles}  forced {s.forced}  bytes {r['message_bytes'][t]}")
        print(f"  plaintext  : {r['real'][t]}")
        print(f"  correct key: {c[0]['utterances'][t]}")
        for w in (1, 2, 3):
            print(f"  wrong key {w}: {c[w]['utterances'][t]}")


def load_models(a):
    """(masked LM, keyword extractor, pronoun-case tagger, device): stubs with --stub, else ELECTRA / KeyBERT / spaCy."""
    if a.stub:
        from b1_stub import StubCaser, StubKeywords, StubMLM
        with open(PROCESSED_DIR / "dialogs_test.jsonl", encoding="utf-8") as f:
            corpus = [tokenize(u) for d in map(json.loads, f) for u in d["utterances"]]
        return StubMLM(corpus), StubKeywords(), StubCaser(), "cpu"
    import os
    import torch
    from b1 import ElectraMLM, KeyBERTExtractor, SpacyCaser
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
    return ElectraMLM(a.mlm, dev), KeyBERTExtractor(a.keybert, dev), SpacyCaser(), dev


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows pipes default to cp1252
    p = argparse.ArgumentParser()
    p.add_argument("--turns", type=int, default=8, choices=sorted(RUNS))
    p.add_argument("--out", default=None, help="default outputs/b1 (8 turns) or outputs/b1/t10")
    p.add_argument("--out-root", default="outputs/b1", help="where the shared train-context cache lives")
    p.add_argument("--n-keys", type=int, default=100, help="1 correct + n-1 wrong keys per dialog")
    p.add_argument("--k", type=int, default=K_DEFAULT)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mlm", default="google/electra-base-generator")
    p.add_argument("--keybert", default="all-MiniLM-L6-v2")
    p.add_argument("--batch", type=int, default=256, help="messages per MLM batch in the train phase")
    p.add_argument("--train-limit", type=int, default=None, help="first N train dialogs only (smoke tests)")
    p.add_argument("--limit", type=int, default=None, help="first N evaluated dialogs, full outputs (tests)")
    p.add_argument("--smoke", type=int, default=None, help="first N dialogs: print side by side and stop")
    p.add_argument("--stub", action="store_true", help="stub MLM and keyword extractor (scripts/b1_stub.py)")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    t0 = time.perf_counter()
    a.out_root = str(ROOT / a.out_root)
    out = ROOT / (a.out or OUT[a.turns])
    if a.smoke:
        out = out / "smoke"
        if a.train_limit is None:
            a.train_limit = 500
    out.mkdir(parents=True, exist_ok=True)

    dialogs = eval_dialogs(a.turns, a.smoke or a.limit)
    mlm, kwx, caser, dev = load_models(a)
    KDF = KDFParams()
    log(f"{len(dialogs)} dialogs, {a.turns} turns, K = {a.k}, device {dev} -> {out}", t0)

    train = train_contexts(a, mlm, kwx, caser, t0)
    ss_all = eval_structures(a, mlm, kwx, caser, dialogs, out, t0)
    log("evaluated structures done", t0)
    eval_ctx = [conversation_context(ss) for ss in ss_all]
    C, C_index = build_context_list([r["context"] for r in train] + list(eval_ctx))
    if len(C) > 65535:
        sys.exit(f"|C| = {len(C)} > 65535")
    (out / "context_list.json").write_text(json.dumps({"size": len(C), "train_dialogs": len(train),
                                                       "evaluated_dialogs": len(dialogs), "C": [list(c) for c in C]}),
                                           encoding="utf-8")

    progress = out / "progress.jsonl"
    settings = {"scheme": SCHEME, "turns": a.turns, "limit": a.limit, "n_keys": a.n_keys, "k": a.k, "seed": a.seed, "mlm": a.mlm, "keybert": a.keybert,
                "stub": a.stub, "train_limit": a.train_limit, "C": len(C)}
    done = {}
    if progress.exists():
        text = progress.read_text(encoding="utf-8")
        if not text.endswith("\n"):
            text = text[:text.rfind("\n") + 1]
            progress.write_text(text, encoding="utf-8")
        lines = [json.loads(l) for l in text.splitlines() if l.strip()]
        if lines and lines[0] != {"settings": settings}:
            sys.exit(f"{progress} was written with other settings; delete it or use another --out")
        done = {r["dialog"]: r for r in lines[1:]}
        log(f"resuming: {len(done)} of {len(dialogs)} dialogs done", t0)
    else:
        progress.write_text(json.dumps({"settings": settings}) + "\n", encoding="utf-8")
    with open(progress, "a", encoding="utf-8") as f:
        for n, ((did, _), ss) in enumerate(zip(dialogs, ss_all)):
            if did in done:
                continue
            r = run_dialog(a, mlm, did, ss, C, C_index, KDF)
            if not all(r["round_trip"]):
                bad = [t for t, ok in enumerate(r["round_trip"]) if not ok]
                sys.exit(f"ROUND TRIP FAILED: {did} turns {bad}")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            done[did] = r
            if a.smoke:
                smoke_print(r, ss)
            elif (n + 1) % 25 == 0:
                log(f"dialogs {n + 1}/{len(dialogs)}", t0)
    if a.smoke:
        print(f"\nsmoke test: {len(dialogs)} dialogs, round trip exact on all "
              f"{sum(len(r['round_trip']) for r in done.values())} messages; |C| = {len(C)}"
              f" (train limited to {a.train_limit} dialogs, so decoys differ from the full run)")
        return
    write_outputs(a, out, dialogs, ss_all, done, train, C, t0)


def write_outputs(a, out, dialogs, ss_all, done, train, C, t0):
    rs = [done[i] for i, _ in dialogs]
    with open(out / "decoys.jsonl", "w", encoding="utf-8") as f:
        for r in rs:
            u = r["candidates"][1]["utterances"]
            f.write(json.dumps({"variant": "B1", "dialog": r["dialog"], "utterances": u, "status": ["eom"] * len(u)},
                               ensure_ascii=False) + "\n")
    with open(out / "real_b1.jsonl", "w", encoding="utf-8") as f:
        for r in rs:
            f.write(json.dumps({"variant": "B1_real", "dialog": r["dialog"], "utterances": r["real"],
                                "status": ["eom"] * len(r["real"])}, ensure_ascii=False) + "\n")
    drows, examples = [], []
    for j, r in enumerate(rs):
        u = r["candidates"][1]["utterances"]
        if j < 3:
            examples += [f"### B1, decoy {j} ({r['dialog']})\n"] + [f"{'AB'[i % 2]}: {x}" for i, x in enumerate(u)] + [""]
        for t, x in enumerate(u):
            drows.append({"variant": "B1", "dialog": r["dialog"], "turn": t, "n_tokens": len(tokenize(x)), **flags(x)})
    decoy = pd.DataFrame(drows)
    decoy.to_csv(out / "decoy.csv", index=False)
    (out / "decoy_examples.md").write_text("\n".join(examples), encoding="utf-8")
    dec_summary = {"variant": "B1", "messages": len(decoy),
                   **{f"{c}_pct": float(decoy[c].mean() * 100) for c in ("non_normalized", "empty", "unk", "rejectable")},
                   "dialog_rejectable_pct": float(decoy.groupby("dialog")["rejectable"].any().mean() * 100),
                   "decoy_tokens_mean": float(decoy["n_tokens"].mean())}

    # diagnostics
    ss = [s for d in ss_all for s in d]
    n_tok = sum(len(s.tokens) for s in ss)
    n_forced = sum(len(s.forced) for s in ss)
    n_kb = sum(len(s.kb_keywords) for s in ss)
    n_kw = sum(sum(s.identifier.keyword) for s in ss)
    roles = Counter(r if isinstance(r, str) else "pron" for s in ss for r in s.identifier.roles())
    n_host = sum(len(s.identifier.hosts()) for s in ss)
    host_forced = sum(1 for s in ss for p in s.identifier.hosts() if p in s.forced)
    mb = [b for r in rs for b in r["message_bytes"]]
    n_words = [len(s.tokens) for s in ss]
    train_sig = Counter(sig for r in train for sig in r["signatures"])
    anon = [train_sig.get(json.dumps(s.identifier.signature()), 0) for s in ss]
    cons = [c for s in ss for _, _, c in s.identifier.pronouns]
    diag = {
        "tokens": n_tok, "messages": len(ss),
        "forced_keyword_pct_of_tokens": 100 * n_forced / n_tok,
        "forced_keyword_pct_of_non_keybert_tokens": 100 * n_forced / max(n_tok - n_kb, 1),
        "messages_with_forced_pct": 100 * sum(bool(s.forced) for s in ss) / len(ss),
        "keybert_keyword_pct": 100 * n_kb / n_tok, "keyword_pct_total": 100 * n_kw / n_tok,
        "role_pct": {k: 100 * v / n_tok for k, v in roles.items()},
        "yes_no_messages_pct": 100 * sum(s.identifier.yes_no for s in ss) / len(ss),
        "pronouns": len(cons), "pronoun_consistency_1_pct": 100 * sum(cons) / max(len(cons), 1),
        "pronoun_case_pct": {c: 100 * v / max(len(cons), 1) for c, v in
                             Counter(t for s in ss for _, t, _ in s.identifier.pronouns).items()},
        "clitics": sum(len(s.identifier.clitics) for s in ss),
        "messages_with_clitic_pct": 100 * sum(bool(s.identifier.clitics) for s in ss) / len(ss),
        "clitic_hosts": n_host, "clitic_hosts_forced_pct": 100 * host_forced / max(n_host, 1),
        "train_forced_keyword_pct": 100 * sum(r["forced"] for r in train) / max(sum(r["tokens"] for r in train), 1),
        "message_bytes": {"mean": float(np.mean(mb)), "p50": float(np.median(mb)), "p95": float(np.quantile(mb, .95)),
                          "min": int(min(mb)), "max": int(max(mb)), "ours_fixed": OUR_MESSAGE_BYTES,
                          "share_above_ours_pct": 100 * float(np.mean(np.array(mb) > OUR_MESSAGE_BYTES))},
        "context_header_bytes": rs[0]["context_header_bytes"],
        "length_leak_spearman_bytes_vs_words": float(pd.Series(mb).corr(pd.Series(n_words), method="spearman")),
        "anonymity_set": {"train_messages": sum(train_sig.values()), "median": float(statistics.median(anon)),
                          "unique_in_train_pct": 100 * float(np.mean(np.array(anon) == 0)),
                          "le_10_pct": 100 * float(np.mean(np.array(anon) <= 10))},
        "context_list": {"size": len(C), "train_dialogs": len(train), "evaluated_dialogs": len(dialogs),
                         "evaluated_context_size_mean": float(np.mean([r["context_size"] for r in rs]))},
        "round_trip_exact_messages": sum(sum(r["round_trip"]) for r in rs),
    }
    report = {"config": vars(a) | {"C": len(C), "kdf": KDFParams().__dict__, "aes": "AES-256-CTR, 16-byte nonce, no MAC",
                                   "wrong_keys": "uniform 32-byte keys from random.Random(sha256(seed|dialog|'wrong-keys'))",
                                   "correct_key": "Argon2id(random 16-char password, random 16-byte salt)"},
              "decoy": [dec_summary], "diagnostics": diag, "minutes": (time.perf_counter() - t0) / 60}
    (out / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    log(f"done; round trip exact on {diag['round_trip_exact_messages']} messages; outputs in {out}", t0)


if __name__ == "__main__":
    main()
