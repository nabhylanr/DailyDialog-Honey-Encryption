"""Part B, "Liu-faithful seed length" run, our side (project .venv). Outputs in outputs/b2_validation/b3/.

    python scripts/b2val_b3_ours.py seeds            # L-bit seeds for the accepted sentences
    python scripts/b2val_b3_ours.py decodeB2         # our B2 coder, official stopping rule
    python scripts/b2val_b3_ours.py scoreOfficial    # after scripts/b2val_b3_official.py

Sentences: the first 1,000 of each Shen dataset (the ones the official Part B decoder used). L = length of the bit string
that the official decode_saac returned for the sentence (outputs/b2_validation/official/encode.jsonl). Sentences in the
official rejection set ((a) "Unable to fix BPE error", (b) round trip fails, or a crash) are skipped and counted. Seeds:
random.Random(42), one stream, rng.getrandbits(L) per accepted sentence in sentence order (drug, cnn_dm, covid_19),
written as an L-character bit string, MSB first.

B2 coder with the official stopping rule: per step exactly src/dte.py's distribution (MessageVocab.mask(pos),
saac_mask(delta 0.01, topk 50), quantize at 32 bits, token-id CDF order, prompt [<|endoftext|>]) and its pick rule, on the
L seed bits followed by "1" and 63 zero bits (the midpoint of the seed's 2^-L cell; with zero padding the point sits on the cell's left edge and the interval rarely falls inside the cell); no stop at the terminal ("\\n") token; stop when the token sequence's interval fixes
all L leading bits, or after 256 tokens (encode_saac's rule).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402

import b2val_coders as bc  # noqa: E402
import b2val_ours as bo  # noqa: E402  (Env, step_stats, forward_logits; calls set_deterministic on import)
from dte import quantize, saac_mask  # noqa: E402

OUT = ROOT / "outputs" / "b2_validation"
B3 = OUT / "b3"
DATASETS = ["drug", "cnn_dm", "covid_19"]
N_PER = 1000
PAD = 64


def make_seeds():
    off = {r["id"]: r for r in bc.jl_read(OUT / "official" / "encode.jsonl")}
    rng = random.Random(42)
    skipped = {ds: {"a_unable": 0, "b_roundtrip": 0, "crash": 0, "a_or_b_or_crash": 0} for ds in DATASETS}
    rows = []
    for ds in DATASETS:
        for i in range(N_PER):
            r = off[f"{ds}:{i}"]
            a, b, c = bool(r["unable"]), not r["rt_ok"], r["crash"] is not None
            if a or b or c:
                sk = skipped[ds]
                sk["a_unable"] += a
                sk["b_roundtrip"] += b
                sk["crash"] += c
                sk["a_or_b_or_crash"] += 1
                continue
            L = len(r["bits"])
            rows.append({"id": f"{ds}:{i}", "dataset": ds, "L": L, "bits": format(rng.getrandbits(L), f"0{L}b")})
    with open(B3 / "seeds.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    (B3 / "skipped.json").write_text(json.dumps({"n_per_dataset": N_PER, "skipped": skipped, "kept": len(rows)},
                                                indent=1), encoding="utf-8")
    print("seeds", len(rows), skipped)


def b2_decode(env, bits):
    """B2 distribution and pick rule, official stopping rule. Returns ids, per-step statistics, stop reason."""
    Lb = len(bits)
    n, total = Lb + PAD, 1 << 32
    s = (int(bits, 2) << PAD) | (1 << (PAD - 1))  # midpoint of the seed's 2^-L cell (zero padding sits on its edge)
    lo_, R = 0, 1 << n
    ids, steps = [], []
    logits = env.lm.start(env.prompt)
    status = "max_steps"
    for pos in range(bc.MAX_STEPS):
        if bc.common_prefix(lo_, lo_ + R - 1, n) >= Lb:
            status = "bits_consumed"
            break
        if R < total:  # interval narrower than the quantization (straddles a carry boundary); as bc.n_decode
            status = "range_exhausted"
            break
        g = env.b2.vocab.mask(pos)
        kept = saac_mask(logits, g, bc.DELTA, bc.TOPK)
        cum, freq = quantize(logits, kept, 32)
        x = ((s - lo_ + 1) * total - 1) // R  # dte.DTE.decode's pick
        t = int(np.searchsorted(cum, x, side="right"))
        a, b = (R * int(cum[t] - freq[t])) >> 32, (R * int(cum[t])) >> 32
        lo_, R = lo_ + a, b - a
        ids.append(t)
        steps.append(bo.step_stats(logits, t, kept, g, freq / 2.0 ** 32) | {"k": int(kept.sum())})
        logits = env.lm.step(t)
    else:
        if bc.common_prefix(lo_, lo_ + R - 1, n) >= Lb:
            status = "bits_consumed"
    return ids, steps, status


def decode_b2(env):
    path = B3 / "b2_decode.jsonl"
    done = bo.done_ids(path)
    seeds = bc.jl_read(B3 / "seeds.jsonl")
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for j, s in enumerate(seeds):
            if s["id"] in done:
                continue
            ids, steps, status = b2_decode(env, s["bits"])
            f.write(json.dumps({"id": s["id"], "dataset": s["dataset"], "L": s["L"], "ids": ids, "text": env.text(ids),
                                "status": status,
                                **bo.agg(steps, ["nll", "nll_off", "kl_raw", "kl_off", "kl_grammar", "kl_shen", "k"])},
                               ensure_ascii=False) + "\n")
            f.flush()
            if j % 100 == 0:
                print(f"decodeB2 {j}/{len(seeds)} {(time.time() - t0) / 60:.1f} min", flush=True)


def score_official(env):
    path = B3 / "official_scored.jsonl"
    done = bo.done_ids(path)
    seeds = {s["id"]: s for s in bc.jl_read(B3 / "seeds.jsonl")}
    with open(path, "a", encoding="utf-8") as f:
        for r in bc.jl_read(B3 / "official_decode.jsonl"):
            if r["id"] in done:
                continue
            ids, ks = r["ids"], r["topk_list"]
            lgs = bo.forward_logits(env, ids) if ids else []
            steps = [bo.step_stats(lgs[pos], t, bc.official_kept(env, lgs[pos], ks[pos])[0]) for pos, t in enumerate(ids)]
            f.write(json.dumps({"id": r["id"], "dataset": r["id"].split(":")[0], "L": seeds[r["id"]]["L"], "ids": ids,
                                "text": env.text(ids), "max_step_warning": r["max_step_warning"],
                                "avg_nll_shen": r["avg_nll"], "avg_kl_shen": r["avg_kl"], "k": ks,
                                **bo.agg(steps, ["nll", "nll_off", "kl_raw", "kl_off"])}, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+", choices=["seeds", "decodeB2", "scoreOfficial"])
    a = p.parse_args()
    B3.mkdir(parents=True, exist_ok=True)
    if a.modes == ["seeds"]:
        return make_seeds()
    env = bo.Env()
    for m in a.modes:
        t0 = time.time()
        {"decodeB2": decode_b2, "scoreOfficial": score_official}[m](env)
        print(f"done {m} in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
