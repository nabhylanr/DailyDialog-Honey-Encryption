"""Seed capacity on CORD-19 validation: bits each message needs (bits before the terminal token + min_range_bits).

  b2        Final for B2: the real DTE (gpt2-medium, SAAC delta = 0.01, no context) encodes every validation message
            with a seed wide enough for any message of max_tokens tokens (as eval_dte.py's support check), so the bits
            are exact and messages outside the SAAC support are counted. Resumable (b2_progress.jsonl).
  estimate  Preliminary for A1/A2/A4: teacher-forced bits under the untuned Qwen2.5-0.5B at T = 1
            (temperature_select.token_stats). The final A1/A2/A4 check runs at T* with the CORD-19 adapter.
  final     A1/A2/A4 at T* (--tstar) with --adapter: teacher-forced screen, messages over --screen-bits re-encoded with
            the real DTE, as temperature_select.py --capacity.

Seed length: 1024 if every validation message fits, otherwise the smallest of 1536, 2048 that fits.

    python scripts/cord19_capacity.py b2
    python scripts/cord19_capacity.py estimate

Writes outputs/cord19/capacity/{b2.csv, b2.json, estimate.csv, estimate.json, final.csv, final.json}.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dte import DTE, CapacityError, DTEConfig, HFCausalLM, OutOfSupportError, set_deterministic
set_deterministic()  # before the first CUDA op

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import sft
from context import DialogueState, variants
from cord19 import OUT_DIR, check_disk, use_cord19
from lora import load_model
from temperature_select import token_stats

SEEDS = (1024, 1536, 2048)
MIN_RANGE = DTEConfig().min_range_bits
OUT = OUT_DIR / "capacity"
QWEN = "Qwen/Qwen2.5-0.5B"


def summarize(df, by="variant"):
    """Bits distribution and share of messages that fit per seed length; the chosen seed length over all rows."""
    ok = df[df["need"].notna()]
    res = {}
    for v, g in ok.groupby(by):
        res[v] = {"messages": int(len(g)), **{k: float(x) for k, x in (
            ("bits_mean", g["bits"].mean()), ("bits_sd", g["bits"].std()), ("bits_p50", g["bits"].median()),
            ("bits_p95", g["bits"].quantile(.95)), ("bits_p99", g["bits"].quantile(.99)), ("bits_max", g["bits"].max()),
            ("need_max", g["need"].max()))},
                  **{f"fit_{n}_pct": float(100 * (g["need"] <= n).mean()) for n in SEEDS},
                  **{f"over_{n}": int((g["need"] > n).sum()) for n in SEEDS}}
    fits = [n for n in SEEDS if (ok["need"] <= n).all()]
    return res, (fits[0] if fits else None)


def b2(a):
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("gpt2-medium")
    model = load_model("gpt2-medium", device=a.device)
    cfg = DTEConfig(saac_delta=0.01)
    bits = -(-(cfg.max_tokens * (cfg.precision + 1) + cfg.min_range_bits) // 8) * 8
    dte = DTE(HFCausalLM(model), tok, DTEConfig(seed_bits=bits, saac_delta=0.01))
    prompt = DialogueState(variants()["B2"], tok).prompt_ids()
    tag = "b2" if a.split == "validation" else f"b2_{a.split}"
    prog = OUT / f"{tag}_progress.jsonl"
    done = set()
    if prog.exists():
        done = {(r["dialog"], r["turn"]) for r in map(json.loads, prog.read_text(encoding="utf-8").splitlines())}
    ds = sft.load_dialogs(a.split)
    t0, n = time.perf_counter(), 0
    with open(prog, "a", encoding="utf-8") as f:
        for d in ds:
            for i, text in enumerate(d["utterances"]):
                if (d["id"], i) in done:
                    continue
                r = {"variant": "B2", "dialog": d["id"], "turn": i, "status": "ok"}
                try:
                    e = dte.encode(prompt, text, random.Random(0))
                    r |= {"n_tokens": e.n_tokens, "bits": e.bits, "need": e.bits_before_end + MIN_RANGE}
                except OutOfSupportError:
                    r["status"] = "out_of_support"
                except CapacityError:
                    r["status"] = "over_max_tokens"
                f.write(json.dumps(r) + "\n")
                n += 1
            f.flush()
            if n and n % 400 < 8:
                print(f"B2: {n} new messages ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    df = pd.DataFrame(map(json.loads, prog.read_text(encoding="utf-8").splitlines()))
    df.to_csv(OUT / f"{tag}.csv", index=False)
    res, seed = summarize(df)
    st = df["status"].value_counts().to_dict()
    out = {"model": "gpt2-medium", "saac_delta": 0.01, "split": a.split, "messages": int(len(df)),
           "status": st, "in_support_pct": 100 * st.get("ok", 0) / len(df),
           "dialog_in_support_pct": float(100 * df.groupby("dialog")["status"].apply(lambda s: (s == "ok").all()).mean()),
           "capacity": res, "smallest_fitting_seed": seed}
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


def teacher_forced(model, tok, temps, device):
    ds = sft.load_dialogs("validation")
    rows = []
    for v, T in temps.items():
        ex = sft.build_examples(ds, tok, [v], 2, (10,))
        st = token_stats(model, tok, ex, (T,), device)
        rows += [{"variant": v, "temperature": T, "dialog": e["dialog"], "turn": e["turn"], "n_tokens": len(e["msg"]),
                  "bits": st[j, 0, 0], "need": st[j, 0, 2] + MIN_RANGE, "prompt": e["prompt"], "text": e["text"]}
                 for j, e in enumerate(ex)]
    return pd.DataFrame(rows)


def estimate(a):
    OUT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = load_model(QWEN, device=a.device)
    df = teacher_forced(model, tok, {"A1": 1.0, "A2": 1.0, "A4": 1.0}, a.device).drop(columns=["prompt", "text"])
    df.to_csv(OUT / "estimate.csv", index=False)
    res, seed = summarize(df)
    out = {"model": QWEN, "adapter": None, "temperature": 1.0, "method": "teacher-forced (estimate)",
           "capacity": res, "smallest_fitting_seed": seed}
    (OUT / "estimate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


def final(a):
    tstar = {k: float(v) for k, v in (x.split("=") for x in a.tstar.split(","))}
    tok = AutoTokenizer.from_pretrained(QWEN)
    model = load_model(QWEN, str(ROOT / a.adapter), device=a.device)
    df = teacher_forced(model, tok, tstar, a.device)
    df["verified"] = False
    dtes = {v: DTE(HFCausalLM(model), tok, DTEConfig(seed_bits=4096, temperature=T)) for v, T in tstar.items()}
    for j in df.index[df["need"] > a.screen_bits]:
        r = df.loc[j]
        try:
            e = dtes[r["variant"]].encode(r["prompt"], r["text"], random.Random(0))
            df.loc[j, ["bits", "need"]] = [e.bits, e.bits_before_end + MIN_RANGE]
        except CapacityError:
            df.loc[j, "need"] = np.inf
        df.loc[j, "verified"] = True
    df = df.drop(columns=["prompt", "text"])
    df.to_csv(OUT / "final.csv", index=False)
    res, seed = summarize(df)
    out = {"model": QWEN, "adapter": a.adapter, "temperature": tstar, "screen_bits": a.screen_bits,
           "verified_with_dte": int(df["verified"].sum()), "capacity": res, "smallest_fitting_seed": seed}
    (OUT / "final.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("b2", "estimate", "final"))
    p.add_argument("--adapter", default="outputs/cord19/runs/lora_r16_lr0.0001")
    p.add_argument("--tstar", default=None, help="final: A1=0.9,A2=0.9,A4=0.9")
    p.add_argument("--screen-bits", type=float, default=800)
    p.add_argument("--split", default="validation", help="b2: split to check (test gives the test SAAC rejection rate)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    check_disk()
    use_cord19()
    t0 = time.perf_counter()
    {"b2": b2, "estimate": estimate, "final": final}[a.mode](a)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
