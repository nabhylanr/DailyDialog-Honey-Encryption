"""Part A coders on the official model's logits (Python 3.8, run in .venv-stegatext).

Same model object, weights, torch build and incremental forward (prefill [<|endoftext|>], then one cached step per token,
batch 1, past=) as the official encode_saac, so every coder sees the logits the official code sees. src/dte.py is imported
unchanged; its one transformers-4 import path (bytes_to_unicode) and `dailydialog.message_text` are provided by stub
modules with the same definitions.

Modes (outputs in outputs/b2_validation/official_logits/):
  codersA  : B2, N1, N2, N2_id, N3 on the 200 Part A seeds    -> coders_A.jsonl
  analyzeA : first divergence vs official decode_A.jsonl     -> analyze_A.json
  encodeA2 : N2 / N3 vs official bits on the A.2 sentences    -> encode_A2.json (sentence ids from ours/encode_A2.json)
  officialRepeat : official encode_saac again on the 200 seeds -> official_repeat_A.jsonl (reproducibility floor)

The first decode after the model is loaded can differ from later ones (CUDA/cuBLAS warm-up; seen on seed A0, which was
the first call of the official run), so one warm-up decode of an all-zero seed runs before any measured mode.
"""
import argparse
import hashlib
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SG = ROOT / "data" / "processed" / "stegatext" / "StegaText"
MODEL = ROOT / "data" / "processed" / "stegatext" / "gpt2-medium"
OUT = ROOT / "outputs" / "b2_validation"
sys.path[:0] = [str(SG), str(ROOT / "src"), str(ROOT / "scripts")]

import torch  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import transformers.tokenization_gpt2 as _tg  # noqa: E402

for name in ("transformers.models", "transformers.models.gpt2"):
    sys.modules.setdefault(name, types.ModuleType(name))
_m = types.ModuleType("transformers.models.gpt2.tokenization_gpt2")
_m.bytes_to_unicode = _tg.bytes_to_unicode
sys.modules["transformers.models.gpt2.tokenization_gpt2"] = _m
_dd = types.ModuleType("dailydialog")
_dd.message_text = lambda text: f" {text}\n"  # src/dailydialog.py message_text
sys.modules["dailydialog"] = _dd

from utils import get_model  # noqa: E402  (StegaText)
import b2val_coders as bc  # noqa: E402


class OldLM:
    """start/step logits from a transformers 2.8 GPT2LMHeadModel, called as in saac.encode_saac."""

    def __init__(self, model, device):
        self.model, self.device = model, device
        self.vocab_size = model.get_output_embeddings().weight.shape[0]
        self._past = None

    def start(self, ids):
        self._past = None
        return self._forward(ids)

    def step(self, t):
        return self._forward([t])

    @torch.no_grad()
    def _forward(self, ids):
        logits, self._past = self.model(torch.tensor([ids], device=self.device, dtype=torch.long), past=self._past)[:2]
        return logits[0, -1].float().cpu().numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modes", nargs="+", choices=["codersA", "analyzeA", "encodeA2", "officialRepeat"])
    a = p.parse_args()
    od = OUT / "official_logits"
    od.mkdir(parents=True, exist_ok=True)
    enc, model, device = get_model(model_name=str(MODEL), device_id="0")
    c = bc.Coders(OldLM(model, device), enc, device=str(device))
    masks = {k: hashlib.sha256(getattr(c.b2.vocab, k).tobytes()).hexdigest() for k in ("first", "body", "terminal")}
    (od / "vocab_masks.json").write_text(json.dumps(masks, indent=1), encoding="utf-8")
    seeds = json.loads((OUT / "seeds_A.json").read_text(encoding="utf-8"))
    bc.n3_decode(c, "00" * (bc.SEED_BITS // 8))  # warm-up
    for m in a.modes:
        t0 = time.time()
        if m == "codersA":
            path = od / "coders_A.jsonl"
            done = {r["id"] for r in bc.jl_read(path)} if path.exists() else set()
            with open(path, "a", encoding="utf-8") as f:
                for j, s in enumerate(seeds):
                    if s["id"] in done:
                        continue
                    r = c.decode_all(s["seed"])
                    r["id"] = s["id"]
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    if j % 10 == 0:
                        print("codersA %d/200 %.1f min" % (j, (time.time() - t0) / 60), flush=True)
        elif m == "officialRepeat":
            import b2val_official as bo
            path = od / "official_repeat_A.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for s in seeds:
                    r = bo.stego(model, enc, device, bo.bits_of(s["seed"]), bo.encode_context("", enc))
                    f.write(json.dumps({"id": s["id"], "ids": r["ids"], "topk_list": r["topk_list"]}) + "\n")
        elif m == "analyzeA":
            res = bc.analyze(c, bc.jl_read(OUT / "official" / "decode_A.jsonl"), bc.jl_read(od / "coders_A.jsonl"),
                             seeds, same_logits=True)
            (od / "analyze_A.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
        else:
            off = {r["id"]: r for r in bc.jl_read(OUT / "official" / "encode.jsonl")}
            ids_ = [r["id"] for r in json.loads((OUT / "ours" / "encode_A2.json").read_text(encoding="utf-8"))["rows"]]
            texts = {}
            for ds in ("drug", "cnn_dm", "covid_19"):
                lines = (SG / "datasets" / ds / "plaintext.txt").read_text(encoding="utf-8").splitlines()
                for i, t in enumerate([l.strip() for l in lines if l.strip() != ""]):
                    texts["%s:%d" % (ds, i)] = t
            rows, skipped = [], []
            for sid in ids_:
                r, why = bc.encode_compare(c, enc.encode(texts[sid]), off[sid]["bits"])
                if r is None:
                    skipped.append(dict(why, id=sid))
                else:
                    rows.append(dict(r, id=sid))
            (od / "encode_A2.json").write_text(json.dumps({"rows": rows, "skipped": skipped}, indent=1), encoding="utf-8")
        print("done %s in %.1f min" % (m, (time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
