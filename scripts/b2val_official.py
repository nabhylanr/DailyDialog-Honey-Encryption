"""Run the official SAAC code (Shen et al. 2020, StegaText) unmodified. Python 3.8, run in .venv-stegatext.

saac.py and utils.py are imported from data/processed/stegatext/StegaText. Settings: gpt2-medium (local copy, see
b2val_convert_weights.py), precision 26 (official default), topk 50, delta 0.01 -> nucleus 2^-0.01, temp 1, empty context
(utils.encode_context("") = [<|endoftext|>]). TF32 is disabled so torch 1.8 computes in full fp32 like the paper's
torch 1.4.

Official naming: encode_saac maps bits -> text (our DTE.decode), decode_saac maps text -> bits (our DTE.encode).

Modes (all resumable, append to JSONL in outputs/b2_validation/official/):
  decodeA  : encode_saac on the 200 Part A seeds                         -> decode_A.jsonl
  encode   : decode_saac on every Shen sentence, then round trip         -> encode.jsonl
  decodeB  : encode_saac on the first --cap seeds of each Part B dataset -> decode_B.jsonl

Per sentence of `encode`: `events` = number of steps where the true token was outside the truncated set (counted via
reads of enc.decoder, which decode_saac performs only in its BPE-fix branch), `unable` = the code printed "Unable to fix
BPE error" (it then substitutes rank 0), `crash` = an exception, `rt_ok` = encode_saac on the returned bits reproduces the
sentence as a text prefix.
"""
import argparse
import contextlib
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SG = ROOT / "data" / "processed" / "stegatext" / "StegaText"
MODEL = ROOT / "data" / "processed" / "stegatext" / "gpt2-medium"
OUT = ROOT / "outputs" / "b2_validation"
sys.path.insert(0, str(SG))

import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from saac import decode_saac, encode_saac  # noqa: E402
from utils import encode_context, get_model  # noqa: E402

DELTA, TOPK, PRECISION, TEMP = 0.01, 50, 26, 1.0
NUCLEUS = 2 ** (-1.0 * DELTA)  # as in run_batch_encode.py
DATASETS = ["drug", "cnn_dm", "covid_19"]


class CountingDict(dict):
    n = 0

    def __getitem__(self, k):
        CountingDict.n += 1
        return dict.__getitem__(self, k)


def bits_of(hexseed):
    n = len(hexseed) * 4
    return [int(c) for c in format(int(hexseed, 16), "0%db" % n)]


def done_ids(path):
    if not path.exists():
        return set()
    return {json.loads(l)["id"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}


def stego(model, enc, device, bits, ctx):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out, nll, kl, wpb, hq, topk_list, _ = encode_saac(model, enc, bits, ctx, device=device, temp=TEMP,
                                                          precision=PRECISION, topk=TOPK, nucleus=NUCLEUS)
    return {"ids": out, "avg_nll": nll, "avg_kl": kl, "words_per_bit": wpb, "avg_Hq": hq, "topk_list": topk_list,
            "max_step_warning": "maximum decoding steps" in buf.getvalue()}


def run_decode(model, enc, device, ctx, seeds, path):
    done = done_ids(path)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for j, s in enumerate(seeds):
            if s["id"] in done:
                continue
            r = stego(model, enc, device, bits_of(s["seed"]), ctx)
            f.write(json.dumps({"id": s["id"], **r}) + "\n")
            f.flush()
            if j % 50 == 0:
                print("%s %d/%d %.1f min" % (path.name, j, len(seeds), (time.time() - t0) / 60), flush=True)


def run_encode(model, enc, device, ctx, path):
    enc.decoder = CountingDict(enc.decoder)
    done = done_ids(path)
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for ds in DATASETS:
            lines = (SG / "datasets" / ds / "plaintext.txt").read_text(encoding="utf-8").splitlines()
            texts = [l.strip() for l in lines if l.strip() != ""]  # as run_batch_encode.py
            for i, text in enumerate(texts):
                sid = "%s:%d" % (ds, i)
                if sid in done:
                    continue
                CountingDict.n = 0
                buf = io.StringIO()
                rec = {"id": sid, "dataset": ds, "idx": i, "n_tokens": len(enc.encode(text))}
                try:
                    with contextlib.redirect_stdout(buf):
                        bits = decode_saac(model, enc, text, ctx, device=device, temp=TEMP, precision=PRECISION,
                                           topk=TOPK, nucleus=NUCLEUS)
                    rec.update(crash=None, events=CountingDict.n, unable="Unable to fix" in buf.getvalue(),
                               bits="".join(str(int(b)) for b in bits))
                    rt = stego(model, enc, device, [int(b) for b in bits], ctx)
                    rt_text = enc.decode(rt["ids"])
                    rec.update(rt_ok=rt_text.startswith(text), rt_exact=rt_text == text, rt_text=rt_text[:2 * len(text) + 20])
                except Exception as e:  # the official code has unguarded index paths in its BPE fix
                    rec.update(crash="%s: %s" % (type(e).__name__, e), events=CountingDict.n,
                               unable="Unable to fix" in buf.getvalue(), bits=None, rt_ok=False, rt_exact=False)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 200 == 0:
                    print("encode %s %d/%d %.1f min" % (ds, i, len(texts), (time.time() - t0) / 60), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+", choices=["decodeA", "encode", "decodeB"])
    p.add_argument("--cap", type=int, default=1000)
    a = p.parse_args()
    od = OUT / "official"
    od.mkdir(parents=True, exist_ok=True)
    enc, model, device = get_model(model_name=str(MODEL), device_id="0")
    ctx = encode_context("", enc)
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "context_tokens": ctx, "delta": DELTA, "nucleus": NUCLEUS, "topk": TOPK, "precision": PRECISION,
            "temp": TEMP, "tf32": False}
    (od / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info, flush=True)
    for m in a.modes:
        if m == "decodeA":
            seeds = json.loads((OUT / "seeds_A.json").read_text(encoding="utf-8"))
            run_decode(model, enc, device, ctx, seeds, od / "decode_A.jsonl")
        elif m == "encode":
            run_encode(model, enc, device, ctx, od / "encode.jsonl")
        else:
            rows = [json.loads(l) for l in (OUT / "seeds_B.jsonl").read_text(encoding="utf-8").splitlines() if l]
            seeds = [r for ds in DATASETS for r in [x for x in rows if x["dataset"] == ds][:a.cap]]
            run_decode(model, enc, device, ctx, seeds, od / "decode_B.jsonl")
        print("done", m, flush=True)


if __name__ == "__main__":
    main()
