"""Where decoys diverge from real messages, and the DTE temperature chosen at the decoy level (validation only).

diag: bits per token under the DTE model (T = 1, A1 and A4) of the 8-turn real test dialogs and wrong-key decoys of
outputs/fed_478, scored as attacker S4 does (scripts/eval_security.py: context from the candidate's own earlier turns,
DTE mask and 2^-32 quantization). Tables by token position inside the message (1..9, 10+; the terminal token counted
at its position and also on its own) and by turn index (1..8). Means pool tokens; the 95% CI of decoy - real resamples
dialogs (1000 bootstrap resamples of real and decoy dialogs separately, seed 42).

select: for --variants (default A2 and A4), 200 validation decoys per T in {1.0, 0.9, 0.8, 0.7}, made beforehand with
    python scripts/eval_dte.py --decoys-only --model Qwen/Qwen2.5-0.5B --adapter outputs/runs/lora_base_r16_lr0.0001 \
        --seed-bits 1024 --decoy-variants A2,A4 --n-decoy 200 --seed 2042 --temperature T --out outputs/temperature/decoy_select/tNNN
(same seeds at every T; for other variants --decoy-variants and --out under --dir). Real messages: the validation dialogs with at least 8 turns, cut to 8. Bits per token of both
under the DTE at the same T; T* is where pooled decoy bits/token = pooled real bits/token, linear between grid points.
gpt2-large log-PPL (attacker S2) of decoys and real dialogs per T as a check.

    python scripts/temperature_decoy.py diag
    python scripts/temperature_decoy.py select
    python scripts/temperature_decoy.py select --variants A1,A3 --dir outputs/temperature/decoy_select/a1a3

Writes outputs/temperature/diag/{tokens.csv.gz, by_position.csv, by_turn.csv} and
<dir>/{scores.csv, select.csv, tstar.json} (default dir outputs/temperature/decoy_select).
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from context import variants
from dailydialog import PROCESSED_DIR
from eval_security import ADAPTER, FLUENCY_LM, Memo, load_sets, s2_logppl, s4_examples, s4_token_bits
from graph import EXTRACTORS
from lora import load_model

MODEL = "Qwen/Qwen2.5-0.5B"
OUT = ROOT / "outputs/temperature"
TEMPS = (1.0, 0.9, 0.8, 0.7)
TURNS = 8


def token_rows(model, tok, dialogs, variant, kind, ext, device, temperature=1.0):
    ex = s4_examples(dialogs, tok, variants(2)[variant], ext)
    rows = []
    for e, toks in zip(ex, s4_token_bits(model, tok, ex, device, temperature)):
        for p, (b, ok) in enumerate(toks):
            rows.append((variant, kind, e["key"], e["turn"] + 1, p + 1, p == len(toks) - 1, b, ok))
    return rows


def table(df, by, B=1000, seed=42):
    """Pooled bits/token of real and decoy per value of `by`, decoy - real with a dialog-bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    out = []
    for (v, g), d in df.groupby(["variant", by], sort=True):
        r = {"variant": v, by: g}
        sums = {}
        for kind in ("real", "decoy"):
            x = d[d["kind"] == kind].groupby("dialog")["bits"].agg(["sum", "count"])
            sums[kind] = x
            r[f"{kind}_tokens"] = int(x["count"].sum())
            r[kind] = x["sum"].sum() / x["count"].sum()
        r["diff"] = r["decoy"] - r["real"]
        boot = []
        for _ in range(B):
            m = {}
            for kind, x in sums.items():
                i = rng.integers(0, len(x), len(x))
                m[kind] = x["sum"].to_numpy()[i].sum() / x["count"].to_numpy()[i].sum()
            boot.append(m["decoy"] - m["real"])
        r["ci_lo"], r["ci_hi"] = np.percentile(boot, [2.5, 97.5])
        out.append(r)
    return pd.DataFrame(out)


def diag(a):
    out = OUT / "diag"
    out.mkdir(parents=True, exist_ok=True)
    sets = load_sets(TURNS, ["A1", "A4"], None)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = load_model(MODEL, str(ROOT / ADAPTER), device=a.device)
    ext, rows = Memo(EXTRACTORS["spacy"]()), []
    for v in ("A1", "A4"):
        rows += token_rows(model, tok, sets["real"], v, "real", ext, a.device)
        rows += token_rows(model, tok, sets[v], v, "decoy", ext, a.device)
    df = pd.DataFrame(rows, columns=["variant", "kind", "dialog", "turn", "pos", "terminal", "bits", "inside"])
    df.to_csv(out / "tokens.csv.gz", index=False)
    df["pos_bin"] = df["pos"].map(lambda p: f"{p:02d}" if p < 10 else "10+")
    pos = table(df, "pos_bin")
    term = table(df[df["terminal"]].assign(pos_bin="terminal"), "pos_bin")
    pos = pd.concat([pos, term], ignore_index=True)
    turn = table(df, "turn")
    pos.to_csv(out / "by_position.csv", index=False)
    turn.to_csv(out / "by_turn.csv", index=False)
    pd.set_option("display.width", 200)
    print(pos.round(3).to_string(index=False))
    print(turn.round(3).to_string(index=False))
    print("fallback tokens:", int((~df["inside"]).sum()))


def validation_real():
    with open(PROCESSED_DIR / "dialogs_validation.jsonl", encoding="utf-8") as f:
        ds = [json.loads(l) for l in f]
    return [(d["id"], d["utterances"][:TURNS]) for d in ds if len(d["utterances"]) >= TURNS]


def load_decoys(d, T, variant):
    with open(d / f"t{round(T * 100):03d}" / "decoys.jsonl", encoding="utf-8") as f:
        return [(str(r["dialog"]), r["utterances"]) for r in map(json.loads, f) if r["variant"] == variant]


def crossing(T, d):
    """T where d(T) = 0, linear between neighbouring grid points; None when the grid does not bracket it."""
    o = np.argsort(T)
    T, d = np.asarray(T)[o], np.asarray(d)[o]
    for i in range(len(T) - 1):
        if d[i] == 0:
            return float(T[i])
        if d[i] * d[i + 1] < 0:
            return float(T[i] + (T[i + 1] - T[i]) * (0 - d[i]) / (d[i + 1] - d[i]))
    return float(T[-1]) if d[-1] == 0 else None


def select(a):
    out, vs = ROOT / a.dir, a.variants.split(",")
    real = validation_real()
    dec = {(v, T): load_decoys(out, T, v) for v in vs for T in TEMPS}
    rows = []  # per dialog: variant, T, kind, dialog, bits, tokens, logppl
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = load_model(MODEL, str(ROOT / ADAPTER), device=a.device)
    ext = Memo(EXTRACTORS["spacy"]())
    for v in vs:
        for T in TEMPS:
            t0 = time.perf_counter()
            for kind, data in (("real", real), ("decoy", dec[v, T])):
                agg = {}
                for r in token_rows(model, tok, data, v, kind, ext, a.device, T):
                    x = agg.setdefault(r[2], [0.0, 0, 0])
                    x[0] += r[6]
                    x[1] += 1
                    x[2] += not r[7]
                rows += [{"variant": v, "temperature": T, "kind": kind, "dialog": k, "bits": b, "tokens": n,
                          "fallback_tokens": f} for k, (b, n, f) in agg.items()]
            print(f"DTE bits {v} T={T} done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    del model
    torch.cuda.empty_cache()
    df = pd.DataFrame(rows)

    tok = AutoTokenizer.from_pretrained(FLUENCY_LM)
    lm = AutoModelForCausalLM.from_pretrained(FLUENCY_LM).to(a.device).eval()
    ppl = {("real", k): s2_logppl(lm, tok, u, a.device) for k, u in real}
    for (v, T), data in dec.items():
        for k, u in data:
            ppl[(v, T, k)] = s2_logppl(lm, tok, u, a.device)
    df["logppl"] = [ppl[("real", r.dialog)] if r.kind == "real" else ppl[(r.variant, r.temperature, r.dialog)]
                    for r in df.itertuples()]
    df.to_csv(out / "scores.csv", index=False)

    sel = []
    for (v, T), d in df.groupby(["variant", "temperature"]):
        r = {"variant": v, "temperature": T}
        for kind in ("real", "decoy"):
            x = d[d["kind"] == kind]
            r[f"{kind}_dialogs"] = len(x)
            r[f"{kind}_bits_per_token"] = x["bits"].sum() / x["tokens"].sum()
            r[f"{kind}_bits_per_token_dialog_mean"] = (x["bits"] / x["tokens"]).mean()
            r[f"{kind}_logppl"] = x["logppl"].mean()
            r[f"{kind}_fallback_tokens"] = int(x["fallback_tokens"].sum())
        r["diff_bits_per_token"] = r["decoy_bits_per_token"] - r["real_bits_per_token"]
        r["diff_logppl"] = r["decoy_logppl"] - r["real_logppl"]
        sel.append(r)
    sel = pd.DataFrame(sel)
    sel.to_csv(out / "select.csv", index=False)
    tstar = {v: crossing(g["temperature"], g["diff_bits_per_token"]) for v, g in sel.groupby("variant")}
    tstar_ppl = {v: crossing(g["temperature"], g["diff_logppl"]) for v, g in sel.groupby("variant")}
    (out / "tstar.json").write_text(json.dumps({"bits_per_token": tstar, "logppl_check": tstar_ppl}, indent=2),
                                    encoding="utf-8")
    pd.set_option("display.width", 250)
    print(sel.round(4).to_string(index=False))
    print("T* (bits/token):", tstar, " crossing of log-PPL (check):", tstar_ppl)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("diag", "select"))
    p.add_argument("--variants", default="A2,A4", help="select: variants to choose T* for")
    p.add_argument("--dir", default="outputs/temperature/decoy_select", help="select: decoy dirs t100, ... and output")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    t0 = time.perf_counter()
    (diag if a.mode == "diag" else select)(a)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
