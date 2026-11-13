"""B2 validation, our side (project .venv, transformers 4 / torch 2.8): seeds, Part A coders on this venv's logits, B2
rejections, Part B decoys of our B2 and scoring of both decoders' decoys. Coder definitions: scripts/b2val_coders.py.

    python scripts/b2val_ours.py seeds
    python scripts/b2val_ours.py decodeA encodeAll decoysB scoreReal      # independent of the official run
    python scripts/b2val_ours.py encodeA2 scoreOfficial analyzeA          # after scripts/b2val_official.py
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from dte import DTE, CapacityError, DTEConfig, HFCausalLM, OutOfSupportError, quantize, saac_mask, set_deterministic
set_deterministic()

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import b2val_coders as bc
from b2val_coders import DELTA, EOT, MAX_STEPS, NN, SEED_BITS, TOPK, jl_read, lse
from context import DialogueState, variants

SG = ROOT / "data" / "processed" / "stegatext" / "StegaText"
OUT = ROOT / "outputs" / "b2_validation"
OURS = OUT / "ours"
OFF = OUT / "official"
DATASETS = ["drug", "cnn_dm", "covid_19"]


def sentences(ds):
    lines = (SG / "datasets" / ds / "plaintext.txt").read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() != ""]  # as run_batch_encode.py


def done_ids(path):
    return {r["id"] for r in jl_read(path)} if Path(path).exists() else set()


def make_seeds():
    rng = random.Random(42)
    a = [{"id": f"A{j}", "seed": rng.randbytes(SEED_BITS // 8).hex()} for j in range(200)]
    (OUT / "seeds_A.json").write_text(json.dumps(a), encoding="utf-8")
    rng = random.Random(43)
    with open(OUT / "seeds_B.jsonl", "w", encoding="utf-8") as f:
        for ds in DATASETS:
            for i in range(len(sentences(ds))):
                f.write(json.dumps({"id": f"B:{ds}:{i}", "dataset": ds, "seed": rng.randbytes(SEED_BITS // 8).hex()}) + "\n")
    print("seeds written")


class Env(bc.Coders):
    def __init__(self):
        tok = AutoTokenizer.from_pretrained("gpt2-medium")
        self.model = AutoModelForCausalLM.from_pretrained("gpt2-medium").to("cuda").eval()
        super().__init__(HFCausalLM(self.model), tok, device="cuda")
        prompt = DialogueState(variants()["B2"], tok).prompt_ids()
        assert prompt == self.prompt == [EOT], prompt  # the experiments' B2 prompt


# ---------------------------------------------------------------- per-step statistics

def step_stats(logits, t, kept, grammar=None, kept_q=None):
    """NLL of t under raw GPT-2 (full softmax) and under the official P (EOT, \\n\\n masked); -log2 Z_K of the kept set
    under raw GPT-2, under the official P, and under the grammar-masked distribution; Shen's quantized kl()."""
    x = logits.astype(np.float64)
    lp = x - lse(x)
    xo = x.copy()
    xo[[EOT, NN]] = -np.inf
    lpo = xo - lse(xo)
    p, po = np.exp(lp), np.exp(lpo)
    r = {"nll": -lp[t], "nll_off": -lpo[t], "kl_raw": -math.log2(p[kept].sum()), "kl_off": -math.log2(po[kept].sum())}
    if grammar is not None:
        r["kl_grammar"] = -math.log2(p[kept].sum() / p[grammar].sum())
    if kept_q is not None:
        q = kept_q[kept_q > 0]
        r["kl_shen"] = float((q * (np.log(q) - lpo[kept_q > 0])).sum() / bc.LN2)
    return r


def agg(steps, keys):
    return {k: [s[k] for s in steps] for k in keys}


# ---------------------------------------------------------------- modes

def decode_a(env):
    path = OURS / "decode_A.jsonl"
    done = done_ids(path)
    seeds = json.loads((OUT / "seeds_A.json").read_text(encoding="utf-8"))
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for j, s in enumerate(seeds):
            if s["id"] in done:
                continue
            f.write(json.dumps({"id": s["id"], **env.decode_all(s["seed"])}) + "\n")
            f.flush()
            if j % 10 == 0:
                print(f"decodeA {j}/200 {(time.time() - t0) / 60:.1f} min", flush=True)


def encode_all(env):
    """B2 on every Shen sentence: accepted, out_of_support (first token outside the SAAC set), grammar, capacity."""
    path = OURS / "encode_B2.jsonl"
    done = done_ids(path)
    wide = DTE(env.lm, env.tok, DTEConfig(seed_bits=-(-(MAX_STEPS * 33 + 16) // 8) * 8, saac_delta=DELTA, saac_topk=TOPK))
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for ds in DATASETS:
            for i, text in enumerate(sentences(ds)):
                sid = f"{ds}:{i}"
                if sid in done:
                    continue
                r = {"id": sid, "dataset": ds, "idx": i}
                try:
                    e = wide.encode(env.prompt, text, random.Random(0))
                    r.update(status="ok", bits=e.bits, n_tokens=e.n_tokens)
                except OutOfSupportError as e:
                    r.update(status="out_of_support", detail=str(e))
                except CapacityError as e:
                    r.update(status="capacity", detail=str(e))
                except ValueError as e:
                    r.update(status="grammar", detail=str(e)[:200])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if i % 500 == 0:
                    f.flush()
                    print(f"encodeAll {ds} {i} {(time.time() - t0) / 60:.1f} min", flush=True)


def decoys_b(env):
    """Our B2 decoder on every Part B seed, with per-step statistics from the logits the decoder actually used."""
    path = OURS / "decoys_B.jsonl"
    done = done_ids(path)
    seeds = jl_read(OUT / "seeds_B.jsonl")
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for j, s in enumerate(seeds):
            if s["id"] in done:
                continue
            d = env.b2.decode(env.prompt, bytes.fromhex(s["seed"]))
            steps = []
            for pos, t in enumerate(d.ids):
                lg = env.rec.log[pos]
                g = env.b2.vocab.mask(pos)
                kept = saac_mask(lg, g, DELTA, TOPK)
                _, freq = quantize(lg, kept, 32)
                steps.append(step_stats(lg, t, kept, g, freq / 2.0 ** 32) | {"k": int(kept.sum())})
            f.write(json.dumps({"id": s["id"], "dataset": s["dataset"], "ids": d.ids, "text": d.text, "status": d.status,
                                **agg(steps, ["nll", "nll_off", "kl_raw", "kl_off", "kl_grammar", "kl_shen", "k"])},
                               ensure_ascii=False) + "\n")
            if j % 200 == 0:
                f.flush()
                print(f"decoysB {j}/{len(seeds)} {(time.time() - t0) / 60:.1f} min", flush=True)


@torch.no_grad()
def forward_logits(env, ids):
    x = torch.tensor([env.prompt + ids], device="cuda")
    return env.model(input_ids=x).logits[0, :-1].float().cpu().numpy()


def score_official(env):
    """Official Part B decoys scored in this venv: NLL per token, and -log2 Z_K of the kept set from its topk_list."""
    path = OURS / "official_B_scored.jsonl"
    done = done_ids(path)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for j, r in enumerate(jl_read(OFF / "decode_B.jsonl")):
            if r["id"] in done:
                continue
            ids, ks = r["ids"], r["topk_list"]
            lgs = forward_logits(env, ids)
            steps = [step_stats(lgs[pos], t, bc.official_kept(env, lgs[pos], ks[pos])[0]) for pos, t in enumerate(ids)]
            cut = next((p + 1 for p, t in enumerate(ids) if "\n" in env.text([t])), len(ids))
            f.write(json.dumps({"id": r["id"], "dataset": r["id"].split(":")[1], "ids": ids, "text": env.text(ids),
                                "cut": cut, "avg_nll_shen": r["avg_nll"], "avg_kl_shen": r["avg_kl"], "k": ks,
                                **agg(steps, ["nll", "nll_off", "kl_raw", "kl_off"])}, ensure_ascii=False) + "\n")
            if j % 200 == 0:
                f.flush()
                print(f"scoreOfficial {j} {(time.time() - t0) / 60:.1f} min", flush=True)


def score_real(env):
    """PPL of the real sentences (raw tokenization, given <|endoftext|>), as a reference."""
    path = OURS / "real_scored.jsonl"
    if path.exists():
        return
    with open(path, "w", encoding="utf-8") as f:
        for ds in DATASETS:
            for i, text in enumerate(sentences(ds)):
                ids = env.tok.encode(text)
                lgs = forward_logits(env, ids).astype(np.float64)
                lp = lgs - np.array([lse(x) for x in lgs])[:, None]
                f.write(json.dumps({"id": f"{ds}:{i}", "dataset": ds, "nll": [-lp[p, t] for p, t in enumerate(ids)]}) + "\n")


def encode_a2(env):
    """200 sentences (seed 42) accepted by the official code (no out-of-set step, round trip ok), by B2, and by N2/N3
    on this venv's logits; N2 interval / N3 bits vs the official bits."""
    off = {r["id"]: r for r in jl_read(OFF / "encode.jsonl")}
    b2 = {r["id"]: r for r in jl_read(OURS / "encode_B2.jsonl")}
    cand = sorted(k for k, r in off.items() if r["crash"] is None and r["events"] == 0 and r["rt_ok"]
                  and b2[k]["status"] == "ok")
    random.Random(42).shuffle(cand)
    texts = {f"{ds}:{i}": t for ds in DATASETS for i, t in enumerate(sentences(ds))}
    rows, skipped = [], []
    for sid in cand:
        if len(rows) == 200:
            break
        r, why = bc.encode_compare(env, env.tok.encode(texts[sid]), off[sid]["bits"])
        if r is None:
            skipped.append(dict(why, id=sid))
        else:
            rows.append(dict(r, id=sid))
    (OURS / "encode_A2.json").write_text(json.dumps({"rows": rows, "skipped": skipped, "candidates": len(cand)},
                                                    indent=1), encoding="utf-8")


def analyze_a(env):
    res = bc.analyze(env, jl_read(OFF / "decode_A.jsonl"), jl_read(OURS / "decode_A.jsonl"),
                     json.loads((OUT / "seeds_A.json").read_text(encoding="utf-8")), same_logits=False)
    (OURS / "analyze_A.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+", choices=["seeds", "decodeA", "encodeAll", "decoysB", "scoreReal", "encodeA2",
                                                 "scoreOfficial", "analyzeA"])
    a = p.parse_args()
    OURS.mkdir(parents=True, exist_ok=True)
    if a.modes == ["seeds"]:
        return make_seeds()
    env = Env()
    fns = {"decodeA": decode_a, "encodeAll": encode_all, "decoysB": decoys_b, "scoreReal": score_real,
           "encodeA2": encode_a2, "scoreOfficial": score_official, "analyzeA": analyze_a}
    for m in a.modes:
        t0 = time.time()
        fns[m](env)
        print(f"done {m} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
