"""MessageVocab masks of src/dte.py for the Qwen and GPT-2 tokenizers, saved for a before/after comparison.

    python scripts/b2fix_masks.py save before     # outputs/b2_fix/proof/masks_before.{npz,json}
    python scripts/b2fix_masks.py save after
    python scripts/b2fix_masks.py compare         # outputs/b2_fix/proof/masks_compare.json

Mask size = the model's output-embedding rows (HFCausalLM.vocab_size), read from the model config.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from transformers import AutoConfig, AutoTokenizer  # noqa: E402

from dte import MessageVocab  # noqa: E402

OUT = ROOT / "outputs" / "b2_fix" / "proof"
MODELS = {"qwen": "Qwen/Qwen2.5-0.5B", "gpt2": "gpt2-medium"}
SETS = ("body", "terminal", "first", "allowed")


def save(tag):
    OUT.mkdir(parents=True, exist_ok=True)
    arrays, info = {}, {}
    for k, m in MODELS.items():
        tok = AutoTokenizer.from_pretrained(m)
        size = AutoConfig.from_pretrained(m).vocab_size
        v = MessageVocab(tok, size)
        info[k] = {"model": m, "mask_size": size, "tokenizer.vocab_size": tok.vocab_size, "len(tokenizer)": len(tok),
                   "all_special_ids": sorted(tok.all_special_ids), "added_ids": sorted(tok.added_tokens_decoder)}
        for s in SETS:
            a = getattr(v, s)
            arrays[f"{k}_{s}"] = a
            info[k][s] = {"count": int(a.sum()), "sha256": hashlib.sha256(np.packbits(a).tobytes()).hexdigest(),
                          "ids_sha256": hashlib.sha256(json.dumps(np.flatnonzero(a).tolist()).encode()).hexdigest()}
    np.savez_compressed(OUT / f"masks_{tag}.npz", **arrays)
    (OUT / f"masks_{tag}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: {s: info[k][s] for s in SETS} for k in info}, indent=1))


def compare():
    b, a = np.load(OUT / "masks_before.npz"), np.load(OUT / "masks_after.npz")
    res = {}
    for k in MODELS:
        for s in SETS:
            x, y = set(np.flatnonzero(b[f"{k}_{s}"]).tolist()), set(np.flatnonzero(a[f"{k}_{s}"]).tolist())
            res[f"{k}_{s}"] = {"identical": x == y, "before": len(x), "after": len(y), "removed": sorted(x - y),
                               "added": sorted(y - x)}
    (OUT / "masks_compare.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    save(sys.argv[2]) if sys.argv[1] == "save" else compare()
