"""Write the cached gpt2-medium weights as pytorch_model.bin (legacy format) for transformers 2.8 (.venv-stegatext).

Run in the project .venv. Output: data/processed/stegatext/gpt2-medium/{pytorch_model.bin, config.json, vocab.json,
merges.txt}. The tensors are the same as the safetensors file; a sha256 of every tensor is written to weights_check.json
so the two venvs can be checked to load identical weights.
"""
import hashlib
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "processed" / "stegatext" / "gpt2-medium"


def digest(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().float().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    snap = Path(snapshot_download("gpt2-medium", local_files_only=True))
    sd = load_file(snap / "model.safetensors")
    OUT.mkdir(parents=True, exist_ok=True)
    sd = {k: v.contiguous().clone() for k, v in sd.items()}
    torch.save(sd, OUT / "pytorch_model.bin", _use_new_zipfile_serialization=False)
    for f in ("config.json", "vocab.json", "merges.txt"):
        shutil.copyfile(snap / f, OUT / f)
    info = {"snapshot": str(snap), "n_tensors": len(sd), "keys_sample": sorted(sd)[:5], "sha256_tensors": digest(sd)}
    (OUT / "weights_check.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
