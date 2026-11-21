"""B2-Liu, official side (Python 3.8, run in .venv-stegatext). The official StegaText saac.py is called unmodified through
scripts/b2val_official.py (gpt2-medium local copy, precision 26, topk 50, delta 0.01 -> nucleus 2^-0.01, temp 1,
context "" = [<|endoftext|>], TF32 off), exactly as in the Liu-faithful run (scripts/b2val_b3_official.py).

    python scripts/b2liu_official.py encode  [--root R]                 # decode_saac: genuine turn -> L bits
    python scripts/b2liu_official.py decrypt [--root R]                 # encode_saac on the AES-decrypted bits
    python scripts/b2liu_official.py decoys  --setting dd8|dd10 [--root R]
    python scripts/b2liu_official.py kg      --shard i --of n [--root R] [--limit-items N]

Inputs from scripts/b2liu_prep.py (<root>/inputs) and scripts/b2liu_aes.py (<root>/aes/aes.jsonl).
- encode: every turn (first 10) of every genuine dialogue on its own, raw normalized text (no leading space, no "\\n"),
  decode_saac with stdout captured: unable = it printed "Unable to fix BPE error", crash = exception, events = reads of
  enc.decoder (its BPE-fix branch, as b2val_official.run_encode). L = number of returned bits.
- decrypt: encode_saac (b2val_official.stego) on the correct-key bits; text = enc.decode(ids) as returned. Measurements
  only: exact (text == genuine), prefix (text starts with genuine), tail chars, tail tokens (smallest m with
  decode(ids[:m]) == genuine), newline in the tail, 256-step warning.
- decoys: wrong-key bits = random.Random(42).getrandbits(L) per turn as an L-bit string, MSB first (as b3/seeds.jsonl),
  one stream per setting, dialogues in FED order, turns in order; decoy k uses the L of genuine dialogue k, turn by turn.
  Dialogues with a crashed turn among the setting's first T turns (no L) are skipped and draw nothing (D3).
- kg: the 100 subset dialogues x wrong keys 2..99, 10 turns each, random.Random(<per-key seed from kg.json>) drawing
  getrandbits(L) per turn; shard = items[i::n] in (dialogue, key) order.
Every mode is resumable (one progress line per dialogue / per key). Bits of cached items are redrawn and checked
against the stored sha256, so seed streams stay positioned. Each process runs one warm-up decode first (A.0).
canon = Liu's own tokenization of a text: enc.encode(text) with 628 split into 198 198, as decode_saac does.
"""
import argparse
import contextlib
import hashlib
import io
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import b2val_official as bo  # noqa: E402  (imports saac/utils from the clone, disables TF32)

TURNS = {"dd8": 8, "dd10": 10}


def jl(path):
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    text = text[:text.rfind("\n") + 1]  # drop a partial last line (killed mid-write)
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def canon(enc, text):
    inp = enc.encode(text)
    i = 0
    while i < len(inp):  # decode_saac's own preprocessing of its input
        if inp[i] == 628:
            inp[i] = 198
            inp[i + 1:i + 1] = [198]
            i += 2
        else:
            i += 1
    return inp


def bitstr(rng, n):
    return format(rng.getrandbits(n), "0%db" % n) if n > 0 else ""


def digest(bits):
    return hashlib.sha256("|".join(bits).encode()).hexdigest()


class Lane:
    def __init__(self, root):
        self.root = ROOT / root
        self.enc, self.model, self.device = bo.get_model(model_name=str(bo.MODEL), device_id="0")
        self.ctx = bo.encode_context("", self.enc)
        assert self.ctx == [50256]
        bo.stego(self.model, self.enc, self.device, [0] * 128, self.ctx)  # warm-up (A.0)
        self.genuine = {r["id"]: r["utterances"] for r in jl(self.root / "inputs" / "genuine.jsonl")}
        self.order = json.loads((self.root / "inputs" / "order.json").read_text(encoding="utf-8"))
        self.t0 = time.time()

    def decode(self, bits):
        t = time.time()
        r = bo.stego(self.model, self.enc, self.device, [int(c) for c in bits], self.ctx)
        text = self.enc.decode(r["ids"])
        return {"ids": r["ids"], "text": text, "max_step_warning": r["max_step_warning"],
                "status": "max_steps" if r["max_step_warning"] else "bits_consumed", "sec": time.time() - t}

    def lengths(self):
        enc = {r["id"]: r for r in jl(self.root / "encode" / "progress.jsonl")}
        return {i: [t["L"] for t in r["turns"]] for i, r in enc.items()}, \
               {i: any(t["crash"] for t in r["turns"]) for i, r in enc.items()}

    def log(self, msg):
        print("[%6.1f min] %s" % ((time.time() - self.t0) / 60, msg), flush=True)


def encode(a):
    ln = Lane(a.root)
    enc = ln.enc
    enc.decoder = bo.CountingDict(enc.decoder)
    out = ln.root / "encode"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "progress.jsonl"
    done = {r["id"] for r in jl(path)}
    with open(path, "a", encoding="utf-8") as f:
        for n, (did, utts) in enumerate(ln.genuine.items()):
            if did in done:
                continue
            turns = []
            for i, text in enumerate(utts):
                bo.CountingDict.n = 0
                buf = io.StringIO()
                rec = {"turn": i, "text": text, "canon": canon(enc, text)}
                t = time.time()
                try:
                    with contextlib.redirect_stdout(buf):
                        bits = bo.decode_saac(ln.model, enc, text, ln.ctx, device=ln.device, temp=bo.TEMP,
                                              precision=bo.PRECISION, topk=bo.TOPK, nucleus=bo.NUCLEUS)
                    bits = "".join(str(int(b)) for b in bits)
                    rec.update(crash=None, bits=bits, L=len(bits))
                except Exception as e:  # the official BPE fix has unguarded index paths
                    rec.update(crash="%s: %s" % (type(e).__name__, e), bits=None, L=None)
                rec.update(events=bo.CountingDict.n, unable="Unable to fix" in buf.getvalue(),
                           stdout=buf.getvalue()[:500], sec=time.time() - t)
                turns.append(rec)
            f.write(json.dumps({"id": did, "turns": turns}, ensure_ascii=False) + "\n")
            f.flush()
            if (n + 1) % 25 == 0:
                ln.log("encode %d/%d" % (n + 1, len(ln.genuine)))
    ln.log("encode done")


def decrypt(a):
    ln = Lane(a.root)
    aes = {r["id"]: r for r in jl(ln.root / "aes" / "aes.jsonl")}
    out = ln.root / "decrypt"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "progress.jsonl"
    done = {r["id"] for r in jl(path)}
    with open(path, "a", encoding="utf-8") as f:
        for n, (did, utts) in enumerate(ln.genuine.items()):
            if did in done:
                continue
            turns = []
            for i, text in enumerate(utts):
                bits = aes[did]["turns"][i]["dec_bits"]
                if bits is None:  # decode_saac crashed: nothing to decrypt
                    turns.append({"turn": i, "decrypted": False})
                    continue
                x = ln.decode(bits)
                y, ids = x["text"], x["ids"]
                prefix = y.startswith(text)
                m = next((m for m in range(len(ids) + 1) if ln.enc.decode(ids[:m]) == text), None) if prefix else None
                tail = y[len(text):] if prefix else None
                x.update(turn=i, decrypted=True, exact=y == text, prefix=prefix,
                         tail_chars=len(tail) if prefix else None, tail_tokens=len(ids) - m if m is not None else None,
                         tail_newline=("\n" in tail) if prefix else None, canon=canon(ln.enc, y))
                turns.append(x)
            f.write(json.dumps({"id": did, "turns": turns}, ensure_ascii=False) + "\n")
            f.flush()
            if (n + 1) % 25 == 0:
                ln.log("decrypt %d/%d" % (n + 1, len(ln.genuine)))
    ln.log("decrypt done")


def decoys(a):
    ln = Lane(a.root)
    L, crashed = ln.lengths()
    T = TURNS[a.setting]
    out = ln.root / "decoys" / a.setting
    out.mkdir(parents=True, exist_ok=True)
    path = out / "progress.jsonl"
    cache = {r["id"]: r for r in jl(path)}
    rng = random.Random(42)
    ids = [i for i in ln.order[a.setting] if None not in L[i][:T]]  # D3, per setting: no crash in its first T turns
    with open(path, "a", encoding="utf-8") as f:
        for k, did in enumerate(ids):
            bits = [bitstr(rng, n) for n in L[did][:T]]  # drawn for every dialogue, cached or not
            dg = digest(bits)
            if did in cache:
                assert cache[did]["bits_sha256"] == dg and cache[did]["k"] == k, "cached seed bits differ: %s" % did
                continue
            turns = []
            for i, b in enumerate(bits):
                x = ln.decode(b)
                x.update(turn=i, L=len(b), canon=canon(ln.enc, x["text"]))
                turns.append(x)
            f.write(json.dumps({"id": did, "k": k, "bits_sha256": dg, "turns": turns}, ensure_ascii=False) + "\n")
            f.flush()
            if (k + 1) % 25 == 0:
                ln.log("decoys %s %d/%d" % (a.setting, k + 1, len(ids)))
    rows = {r["id"]: r for r in jl(path)}
    with open(out / "decoys.jsonl", "w", encoding="utf-8") as f:
        for k, did in enumerate(ids):
            r = rows[did]
            f.write(json.dumps({"variant": "B2", "dialog": k, "genuine": did, "utterances": [t["text"] for t in r["turns"]],
                                "status": [t["status"] for t in r["turns"]]}, ensure_ascii=False) + "\n")
    ln.log("decoys %s done" % a.setting)


def kg(a):
    ln = Lane(a.root)
    L, crashed = ln.lengths()
    k = json.loads((ln.root / "inputs" / "kg.json").read_text(encoding="utf-8"))
    items = [(did, j) for did in k["ids"] if not crashed[did] for j in sorted(map(int, k["keys"][did]))]
    mine = items[a.shard::a.of][:a.limit_items]
    out = ln.root / "kg" / ("shard%d_of%d" % (a.shard, a.of))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "progress.jsonl"
    cache = {(r["id"], r["key"]): r for r in jl(path)}
    with open(path, "a", encoding="utf-8") as f:
        for n, (did, j) in enumerate(mine):
            rng = random.Random(k["keys"][did][str(j)])  # own stream per (dialogue, key)
            bits = [bitstr(rng, m) for m in L[did][:10]]
            dg = digest(bits)
            if (did, j) in cache:
                assert cache[did, j]["bits_sha256"] == dg, "cached seed bits differ: %s key %d" % (did, j)
                continue
            turns = []
            for i, b in enumerate(bits):
                x = ln.decode(b)
                x.update(turn=i, L=len(b))
                turns.append(x)
            f.write(json.dumps({"id": did, "key": j, "bits_sha256": dg, "turns": turns}, ensure_ascii=False) + "\n")
            f.flush()
            if (n + 1) % 50 == 0:
                ln.log("kg shard %d/%d: %d/%d" % (a.shard, a.of, n + 1, len(mine)))
    ln.log("kg shard %d/%d done" % (a.shard, a.of))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["encode", "decrypt", "decoys", "kg"])
    p.add_argument("--root", default="outputs/b2_liu")
    p.add_argument("--setting", choices=sorted(TURNS))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--of", type=int, default=1)
    p.add_argument("--limit-items", type=int, default=None, help="kg: first N items of this shard (smoke/bench)")
    a = p.parse_args()
    {"encode": encode, "decrypt": decrypt, "decoys": decoys, "kg": kg}[a.mode](a)


if __name__ == "__main__":
    main()
