"""Choose the DTE temperature T* per variant on validation, and check the seed capacity it needs.

Teacher-forced on the real validation dialogs (no decoys). At every message token position the DTE distribution is the
LM's softmax of logits / T renormalized over the allowed tokens (MessageVocab mask, as in src/dte.py). For each T on the
grid this records the mean NLL of the real token (bits), the mean entropy of the distribution (bits), and the mean bits
per message. T* is where mean entropy = mean NLL, linearly interpolated between the two grid points around the
crossing: there the model's own samples are on average as surprising as the real messages.

Capacity (--capacity): with each variant's T*, bits each message needs (bits before the terminal token + min_range_bits)
on all of validation for A1-A4 and on all of train for A1, as in scripts/select_config.py. Messages whose estimate
exceeds --screen-bits are re-encoded with the real DTE (1024-bit seed, same T) for the exact answer.

    python scripts/temperature_select.py
    python scripts/temperature_select.py --capacity
    python scripts/temperature_select.py --bits-at A1=0.81,A2=0.8      # bits per message at exact temperatures

Writes outputs/temperature/select/{grid.csv, tstar.json, capacity.json, bits_at.csv}.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from dte import DTE, CapacityError, DTEConfig, HFCausalLM, MessageVocab
from lora import load_model
from sft import batches, build_examples, collate, load_dialogs

MODEL, ADAPTER = "Qwen/Qwen2.5-0.5B", ROOT / "outputs/runs/lora_base_r16_lr0.0001"
GRID = (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60)
VARIANTS = ("A1", "A2", "A3", "A4")
OUT = ROOT / "outputs/temperature/select"
LN2 = math.log(2)


@torch.no_grad()
def token_stats(model, tok, examples, temps, device, max_tokens=8192, chunk=512):
    """Per example and temperature: (summed NLL bits, summed entropy bits, NLL bits before the last token)."""
    vocab = MessageVocab(tok, model.get_output_embeddings().weight.shape[0])
    first, allowed = torch.tensor(vocab.first, device=device), torch.tensor(vocab.allowed, device=device)
    out = np.zeros((len(examples), len(temps), 3))
    for idx in batches(examples, max_tokens):
        ids, attn, target = collate(examples, idx, tok.eos_token_id, device)
        hidden = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
        pred = target[:, 1:]
        h, tgt = hidden[:, :-1][pred], ids[:, 1:][pred]
        row = pred.nonzero()[:, 0]
        starts = torch.tensor([len(examples[j]["prompt"]) - 1 for j in idx], device=device)
        pos = pred.nonzero()[:, 1] - starts[row]
        last = torch.tensor([len(examples[idx[r]]["msg"]) - 1 for r in row.tolist()], device=device) == pos
        for c in range(0, len(tgt), chunk):
            sl = slice(c, c + chunk)
            logits = model.lm_head(h[sl]).float()
            mask = torch.where((pos[sl] == 0)[:, None], first[None], allowed[None])
            r, lt = row[sl], last[sl]
            for k, T in enumerate(temps):
                logq = torch.log_softmax((logits / T).masked_fill(~mask, -math.inf), 1)
                nll = -logq.gather(1, tgt[sl][:, None])[:, 0] / LN2
                ent = -(logq.exp() * logq.masked_fill(~mask, 0)).sum(1) / LN2
                for j, a, b, e in zip(r.tolist(), nll.tolist(), lt.tolist(), ent.tolist()):
                    out[idx[j], k, 0] += a
                    out[idx[j], k, 1] += e
                    if not b:
                        out[idx[j], k, 2] += a
    return out


def examples(tok, split, variants):
    ds = load_dialogs(split, extractor="spacy")
    return build_examples(ds, tok, list(variants), 2, (10,))


def crossing(g):
    """T where entropy - NLL changes sign, linear between grid points; None when the grid does not bracket it."""
    g = g.sort_values("temperature")
    d = (g["entropy_per_token"] - g["nll_per_token"]).to_numpy()
    T = g["temperature"].to_numpy()
    for i in range(len(T) - 1):
        if d[i] == 0:
            return float(T[i])
        if d[i] * d[i + 1] < 0:
            return float(T[i] + (T[i + 1] - T[i]) * (0 - d[i]) / (d[i + 1] - d[i]))
    return float(T[-1]) if d[-1] == 0 else None


def grid(model, tok, device):
    ex = examples(tok, "validation", VARIANTS)
    st = token_stats(model, tok, ex, GRID, device)
    rows = []
    for v in VARIANTS:
        sel = [j for j, e in enumerate(ex) if e["variant"] == v]
        ntok = sum(len(ex[j]["msg"]) for j in sel)
        for k, T in enumerate(GRID):
            rows.append({"variant": v, "temperature": T, "nll_per_token": st[sel, k, 0].sum() / ntok,
                         "entropy_per_token": st[sel, k, 1].sum() / ntok, "bits_per_msg": st[sel, k, 0].mean(),
                         "messages": len(sel), "tokens": ntok})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "grid.csv", index=False)
    tstar = {v: crossing(df[df["variant"] == v]) for v in VARIANTS}
    (OUT / "tstar.json").write_text(json.dumps(tstar, indent=2), encoding="utf-8")
    return df, tstar


def capacity(model, tok, tstar, device, screen_bits):
    cfg = DTEConfig(seed_bits=1024)
    ex = examples(tok, "validation", VARIANTS) + examples(tok, "train", ("A1",))
    split = ["train" if e["dialog"].startswith("train") else "validation" for e in ex]
    need = np.zeros(len(ex))
    for v in VARIANTS:
        sel = [j for j, e in enumerate(ex) if e["variant"] == v]
        st = token_stats(model, tok, [ex[j] for j in sel], (tstar[v],), device)
        need[sel] = st[:, 0, 2] + cfg.min_range_bits
    too_long = {j for j, e in enumerate(ex) if len(e["msg"]) > cfg.max_tokens}  # rejected at any seed length
    cand = [int(j) for j in np.argsort(-need) if need[j] > screen_bits and j not in too_long]
    unfit = {}  # the real DTE cannot encode them with a 1024-bit seed
    dtes = {v: DTE(HFCausalLM(model), tok, DTEConfig(seed_bits=1024, temperature=tstar[v])) for v in VARIANTS}
    for j in cand:
        try:
            need[j] = dtes[ex[j]["variant"]].encode(ex[j]["prompt"], ex[j]["text"]).bits_before_end + cfg.min_range_bits
        except CapacityError as e:
            unfit[j] = str(e)
    counted = [j for j in range(len(ex)) if j not in too_long]
    over = [j for j in counted if j in unfit or need[j] > 1024]
    fits = [j for j in counted if j not in over]
    res = {"temperature": tstar, "messages": len(ex), "messages_by_split": {s: split.count(s) for s in ("validation", "train")},
           "train_variants": ["A1"], "screen_bits": screen_bits, "verified_with_dte": len(cand),
           "over_max_tokens": len(too_long), "over_1024": len(over), "over_1024_pct": 100 * len(over) / len(counted),
           "over_1024_by_variant": {v: sum(ex[j]["variant"] == v for j in over) for v in VARIANTS},
           "max_need_bits_of_fitting": float(max(need[j] for j in fits)),
           "max_need_bits_by_variant": {v: float(max(need[j] for j in fits if ex[j]["variant"] == v)) for v in VARIANTS},
           "over_1024_messages": [{"split": split[j], "variant": ex[j]["variant"], "dialog": ex[j]["dialog"],
                                   "turn": ex[j]["turn"], "tokens": len(ex[j]["msg"]), "need_bits": float(need[j]),
                                   "error": unfit.get(j)} for j in over]}
    (OUT / "capacity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def bits_at(model, tok, temps, device):
    ex = examples(tok, "validation", VARIANTS)
    rows = []
    for v, T in temps.items():
        sel = [j for j, e in enumerate(ex) if e["variant"] == v]
        st = token_stats(model, tok, [ex[j] for j in sel], (T, 1.0), device)
        ntok = sum(len(ex[j]["msg"]) for j in sel)
        for k, t in enumerate((T, 1.0)):
            rows.append({"variant": v, "temperature": t, "bits_per_msg": st[:, k, 0].mean(),
                         "nll_per_token": st[:, k, 0].sum() / ntok, "entropy_per_token": st[:, k, 1].sum() / ntok,
                         "messages": len(sel)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bits_at.csv", index=False)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capacity", action="store_true", help="capacity at T* from tstar.json")
    p.add_argument("--bits-at", default=None, help="A1=0.8,...: bits per message at these temperatures (and at 1.0)")
    p.add_argument("--screen-bits", type=float, default=800)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = load_model(MODEL, str(ADAPTER), device=a.device)
    if a.bits_at:
        print(bits_at(model, tok, {k: float(v) for k, v in (x.split("=") for x in a.bits_at.split(","))}, a.device))
    elif a.capacity:
        tstar = json.loads((OUT / "tstar.json").read_text(encoding="utf-8"))
        res = capacity(model, tok, tstar, a.device, a.screen_bits)
        print(json.dumps({k: v for k, v in res.items() if k != "over_1024_messages"}, indent=1))
    else:
        df, tstar = grid(model, tok, a.device)
        print(df.round(4).to_string(index=False))
        print("T*:", tstar)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
