"""Minimal LoRA for causal LMs: train adapters, save them, and merge them into the base weights for the DTE.

The DTE only sees a plain Hugging Face model, so a fine-tuned model is the base model with W += (alpha/r) * B @ A merged
into each target projection. Merging happens in float32 before the model is used, so the coding loop is unchanged.
"""
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout=0.0):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.lora_A.T.to(x.dtype) @ self.lora_B.T.to(x.dtype)) * self.scale

    def merged(self):
        w = self.base.weight
        w.data = (w.data.float() + self.scale * (self.lora_B.float() @ self.lora_A.float())).to(w.dtype)
        return self.base


def _replace(model, fn):
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            new = fn(f"{name}.{child_name}" if name else child_name, child)
            if new is not None:
                setattr(module, child_name, new)


def apply_lora(model, r=16, alpha=32, dropout=0.05, targets=TARGETS):
    """Freeze the model and wrap every target nn.Linear. Returns the LoRA config."""
    for p in model.parameters():
        p.requires_grad_(False)
    _replace(model, lambda n, m: LoRALinear(m, r, alpha, dropout)
             if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in targets else None)
    return {"r": r, "alpha": alpha, "dropout": dropout, "targets": list(targets)}


def lora_state_dict(model):
    return {n: p.detach().float().cpu().contiguous() for n, p in model.named_parameters() if ".lora_" in n}


def save_adapter(model, config, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(lora_state_dict(model), out_dir / "adapter.safetensors")
    (out_dir / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def merge_lora(model):
    _replace(model, lambda n, m: m.merged() if isinstance(m, LoRALinear) else None)
    return model


def load_model(name, adapter=None, dtype=torch.float32, device="cuda", attn="eager"):
    """Base model, with the adapter in `adapter` (a directory from save_adapter) merged in, ready for the DTE."""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn).to(device)
    if adapter is not None:
        cfg = json.loads((Path(adapter) / "adapter_config.json").read_text(encoding="utf-8"))
        apply_lora(model, cfg["r"], cfg["alpha"], 0.0, cfg["targets"])
        state = load_file(Path(adapter) / "adapter.safetensors")
        missing = set(lora_state_dict(model)) - set(state)
        if missing:
            raise ValueError(f"adapter is missing {len(missing)} tensors, e.g. {sorted(missing)[0]}")
        model.load_state_dict(state, strict=False)
        merge_lora(model)
    return model.eval()
