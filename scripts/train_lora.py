"""Fine-tune a LoRA adapter on DailyDialog train with per-turn DTE prompts (context dropout over A1-A5).

Writes <out>/adapter.safetensors + adapter_config.json (best validation bits/message), metrics.json and train.log.

    python scripts/train_lora.py --model Qwen/Qwen2.5-0.5B --out outputs/runs/lora_base_r16
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora import apply_lora, save_adapter
from sft import batches, build_examples, collate, evaluate, load_dialogs, message_nll

VARIANTS = ["A1", "A2", "A3", "A4", "A5"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--r", type=int, default=16)
    p.add_argument("--alpha", type=float, default=None, help="default 2*r")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--batch-tokens", type=int, default=2048, help="padded tokens per step; 12 GB VRAM fits ~2-3k")
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--extractor", default="spacy", choices=["spacy", "rule"], help="cached graph facts to train on")
    p.add_argument("--graph-sizes", default="5,10,20", help="max_entities drawn per training turn (G1-G3)")
    p.add_argument("--train-dialogs", type=int, default=None, help="subsample train (smoke tests)")
    p.add_argument("--val-dialogs", type=int, default=200)
    p.add_argument("--evals-per-epoch", type=int, default=2)
    p.add_argument("--patience", type=int, default=2, help="stop after this many evals without improvement")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=100)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train.log", "a", encoding="utf-8")

    def log(*xs):
        s = " ".join(map(str, xs))
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    t0 = time.perf_counter()
    sizes = tuple(int(x) for x in a.graph_sizes.split(","))
    train = build_examples(load_dialogs("train", a.train_dialogs, a.seed, a.extractor), tok, VARIANTS, a.k, sizes, rng)
    val = build_examples(load_dialogs("validation", a.val_dialogs, a.seed, a.extractor), tok, VARIANTS, a.k, (10,))
    n_tok = sum(len(e["prompt"]) + len(e["msg"]) for e in train)
    log(f"examples: train {len(train)} ({n_tok / 1e6:.2f}M tokens), val {len(val)}; built in {time.perf_counter() - t0:.0f}s")

    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(dev)
    cfg = apply_lora(model, a.r, a.alpha or 2 * a.r, a.dropout)
    cfg.update(base_model=a.model, extractor=a.extractor, lr=a.lr, k=a.k, graph_sizes=list(sizes), seed=a.seed)
    params = [p for p in model.parameters() if p.requires_grad]
    log(f"LoRA params: {sum(p.numel() for p in params) / 1e6:.2f}M, config {cfg}")

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = len(batches(train, a.batch_tokens))
    total = steps_per_epoch * a.epochs
    warm = max(1, int(a.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    eval_at = {round(steps_per_epoch * (i + 1) / a.evals_per_epoch) for i in range(a.evals_per_epoch)}

    history, best, bad, step = [], math.inf, 0, 0

    def run_eval(epoch):
        nonlocal best, bad
        res = evaluate(model, val, pad_id, dev)
        model.train()
        history.append({"step": step, "epoch": epoch, "val": res})
        log(f"eval step {step} epoch {epoch:.2f}: " +
            ", ".join(f"{v} {r['bits_per_msg']:.2f}" for v, r in res.items()) + " bits/msg")
        if res["all"]["bits_per_msg"] < best - 1e-3:
            best, bad = res["all"]["bits_per_msg"], 0
            save_adapter(model, cfg, out)
            log("  saved (best)")
        else:
            bad += 1
        return bad >= a.patience

    base = evaluate(model, val, pad_id, dev)  # LoRA B = 0, so this is the untuned model
    history.append({"step": 0, "epoch": 0, "val": base})
    log("eval step 0 (untuned): " + ", ".join(f"{v} {r['bits_per_msg']:.2f}" for v, r in base.items()))

    model.train()
    stop, t_start = False, time.perf_counter()
    for ep in range(a.epochs):
        for i, idx in enumerate(batches(train, a.batch_tokens, rng=rng)):
            ids, attn, target = collate(train, idx, pad_id, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                per_seq, n = message_nll(model, ids, attn, target)
            loss = per_seq.sum() / n
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0:
                el = time.perf_counter() - t_start
                log(f"step {step}/{total} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{el / 60:.1f} min, ETA {el / step * (total - step) / 60:.1f} min, "
                    f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
            if i + 1 in eval_at and run_eval(ep + (i + 1) / steps_per_epoch):
                stop = True
                break
        if stop:
            log("early stop")
            break

    metrics = {"config": cfg, "train_examples": len(train), "train_tokens": n_tok, "steps": step,
               "minutes": (time.perf_counter() - t_start) / 60, "untuned_val": base, "best_val_bits_per_msg": best,
               "history": history}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"done: best val {best:.2f} bits/msg (untuned {base['all']['bits_per_msg']:.2f})")


if __name__ == "__main__":
    main()
