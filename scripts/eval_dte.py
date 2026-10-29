"""Headless version of notebooks/04_dte.ipynb for one model (+ optional LoRA adapter).

Measures exact recovery (in-process and in a fresh process), seed capacity, and wrong-key decoy leakage per message and
per dialog. Writes <out>/report.json, recovery.csv, bits.csv, decoy.csv, decoys.jsonl (decoy texts, input of
scripts/eval_fed.py) and decoy_examples.md. --decoys-only skips everything but the decoys.

    python scripts/eval_dte.py --model Qwen/Qwen2.5-0.5B --out outputs/runs/eval_base
    python scripts/eval_dte.py --model Qwen/Qwen2.5-0.5B --adapter outputs/runs/lora_base_r16 --out ...
    python scripts/eval_dte.py --model gpt2-medium --saac-delta 0.01 --variants B2 --decoy-variants B2 --xproc-variants B2 --out outputs/runs/eval_b2_saac

The last one is baseline B2 (Liu et al. 2025): GPT-2 medium, SAAC with delta = 0.01, no conversation context.
"""
import argparse
import json
import random
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dte import DTE, CapacityError, DTEConfig, HFCausalLM, OutOfSupportError, decode_dialog, set_deterministic
set_deterministic()  # before the first CUDA op

import pandas as pd
import torch
from transformers import AutoTokenizer

from context import DialogueState, variants
from dailydialog import normalize
from graph import EXTRACTORS
from lora import load_model
from sft import load_dialogs


def setup(a):
    tok = AutoTokenizer.from_pretrained(a.model)
    model = load_model(a.model, a.adapter, device=a.device)
    dte = DTE(HFCausalLM(model), tok, DTEConfig(seed_bits=a.seed_bits, saac_delta=a.saac_delta, saac_topk=a.saac_topk,
                                                 temperature=a.temperature))
    ext, vs = EXTRACTORS[a.extractor](), variants(a.k)
    return tok, model, dte, lambda v: DialogueState(vs[v], tok, ext, max_entities=a.max_entities)


def decode_only(a):
    """Child process of the cross-process check: decode the given seeds and write the texts."""
    _, _, dte, new_state = setup(a)
    seeds = json.loads(Path(a.decode_only).read_text(encoding="utf-8"))
    out = {key: [d.text for d in decode_dialog(dte, new_state(key.split("|")[0]), [bytes.fromhex(h) for h in hexes])]
           for key, hexes in seeds.items()}
    Path(a.decode_out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def encode_prefix(dte, state, texts, rng):
    """Seeds of the turns before the first one that cannot be encoded, and (turn, reason) of that turn or None."""
    out = []
    for i, text in enumerate(texts):
        try:
            out.append(dte.encode(state.prompt_ids(), text, rng))
        except CapacityError as e:
            return out, (i, "out_of_support" if isinstance(e, OutOfSupportError) else "capacity")
        state.append(text)
    return out, None


def in_support(dte, state, texts):
    """Per turn, whether every token lies inside the truncated distribution given the true earlier turns.

    `dte` must have a seed wide enough for any message of max_tokens tokens; a message over max_tokens gives None.
    """
    out = []
    for text in texts:
        try:
            dte.encode(state.prompt_ids(), text, random.Random(0))
            out.append(True)
        except OutOfSupportError:
            out.append(False)
        except CapacityError:
            out.append(None)
        state.append(text)
    return out


def is_canonical(dte, x):
    try:
        return x.status == "eom" and dte.message_ids(x.text) == x.ids
    except ValueError:
        return False


def decoys(a, dte, new_state, out):
    """Wrong-key decoys from uniformly random seeds, written to decoys.jsonl (full text), decoy.csv and decoy_examples.md.

    A turn is "rejectable" if a model-free check flags it; a dialog is rejectable if any of its turns is, which is what
    an attacker testing a candidate key would use.
    """
    drng = random.Random(a.seed + 1)
    drows, examples = [], []
    with open(out / "decoys.jsonl", "w", encoding="utf-8") as f:
        for name in [v for v in a.decoy_variants.split(",") if v]:
            for j in range(a.n_decoy):
                dec = decode_dialog(dte, new_state(name), [drng.randbytes(a.seed_bits // 8) for _ in range(a.decoy_turns)])
                f.write(json.dumps({"variant": name, "dialog": j, "utterances": [x.text for x in dec],
                                    "status": [x.status for x in dec]}, ensure_ascii=False) + "\n")
                if j < 3:
                    examples += [f"### {name}, decoy {j}\n"] + [f"{'AB'[i % 2]}: {x.text}" for i, x in enumerate(dec)] + [""]
                for i, x in enumerate(dec):
                    flags = {"truncated": x.status != "eom", "non_canonical": not is_canonical(dte, x),
                             "non_normalized": normalize(x.text) != x.text, "empty": x.text.strip() == ""}
                    drows.append({"variant": name, "dialog": j, "turn": i, "status": x.status, "n_tokens": len(x.ids),
                                  **flags, "rejectable": any(flags.values())})
    decoy = pd.DataFrame(drows)
    summary = {}
    if len(decoy):
        g = decoy.groupby("variant")
        summary = pd.DataFrame({
            "messages": g.size(),
            **{f"{c}_pct": g[c].mean() * 100 for c in ("truncated", "non_canonical", "non_normalized", "empty", "rejectable")},
            "dialog_rejectable_pct": decoy.groupby(["variant", "dialog"])["rejectable"].any().groupby("variant").mean() * 100,
            "decoy_tokens_mean": g["n_tokens"].mean(),
        })
    decoy.to_csv(out / "decoy.csv", index=False)
    (out / "decoy_examples.md").write_text("\n".join(examples), encoding="utf-8")
    return decoy, summary


def config(a, dte):
    return {"model": a.model, "adapter": a.adapter, "split": a.split, "n_dialogs": a.n_dialogs, "k": a.k,
            "max_entities": a.max_entities, "extractor": a.extractor, "dte": dte.cfg.__dict__, "seed": a.seed,
            "n_decoy": a.n_decoy, "decoy_turns": a.decoy_turns, "device": a.device, "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None}


def records(df):
    return [] if isinstance(df, dict) else df.round(3).reset_index().to_dict("records")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="validation")
    p.add_argument("--variants", default="A1,A2,A3,A4,A5")
    p.add_argument("--n-dialogs", type=int, default=30)
    p.add_argument("--decoy-variants", default="A1,A4")
    p.add_argument("--n-decoy", type=int, default=50, help="wrong-key decoy dialogs per variant")
    p.add_argument("--decoy-turns", type=int, default=8)
    p.add_argument("--xproc-variants", default="A1,A4", help="'' to skip the fresh-process decode check")
    p.add_argument("--seed-bits", type=int, default=256)
    p.add_argument("--saac-delta", type=float, default=None, help="SAAC truncation (KL bound in bits); default: none")
    p.add_argument("--saac-topk", type=int, default=50)
    p.add_argument("--temperature", type=float, default=1.0, help="DTE logit temperature (part of the scheme)")
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--max-entities", type=int, default=10)
    p.add_argument("--extractor", default="spacy", choices=sorted(EXTRACTORS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--decoys-only", action="store_true", help="only generate and save the wrong-key decoys")
    p.add_argument("--decode-only", default=None, help=argparse.SUPPRESS)
    p.add_argument("--decode-out", default=None, help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.decode_only:
        return decode_only(a)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    tok, model, dte, new_state = setup(a)
    if a.decoys_only:
        _, decoy_summary = decoys(a, dte, new_state, out)
        report = {"config": config(a, dte), "decoy": records(decoy_summary), "minutes": (time.perf_counter() - t_all) / 60}
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
        print(f"decoys done in {report['minutes']:.1f} min", flush=True)
        return
    names = [v for v in a.variants.split(",") if v]
    sample = random.Random(a.seed).sample(load_dialogs(a.split), a.n_dialogs)

    # Exact recovery at the configured seed length; a dialog stops at its first turn that does not fit.
    rows, seeds = [], {}
    for name in names:
        rng = random.Random(a.seed)
        for d in sample:
            texts = d["utterances"]
            t0 = time.perf_counter()
            enc, overflow = encode_prefix(dte, new_state(name), texts, rng)
            t1 = time.perf_counter()
            dec = decode_dialog(dte, new_state(name), [e.seed for e in enc])
            t2 = time.perf_counter()
            seeds[f"{name}|{d['id']}"] = [e.seed.hex() for e in enc]
            n_tok = max(sum(e.n_tokens for e in enc), 1)
            for i, (e, x) in enumerate(zip(enc, dec)):
                rows.append({"variant": name, "dialog_id": d["id"], "turn": i, "n_turns": len(texts),
                             "ok": x.text == texts[i] and x.status == "eom", "reason": None, "n_tokens": e.n_tokens, "bits": e.bits,
                             "ms_enc_tok": 1000 * (t1 - t0) / n_tok, "ms_dec_tok": 1000 * (t2 - t1) / n_tok})
            if overflow is not None:
                rows.append({"variant": name, "dialog_id": d["id"], "turn": overflow[0], "n_turns": len(texts), "ok": None,
                             "reason": overflow[1]})
        print(f"recovery {name} done ({(time.perf_counter() - t_all) / 60:.1f} min)", flush=True)
    rec = pd.DataFrame(rows)
    enc_rows = rec[rec["ok"].notna()].astype({"ok": bool})
    by_dialog = rec.groupby(["variant", "dialog_id"])["ok"].apply(lambda s: s.notna().all() and bool(s.dropna().all()))
    recovery = pd.DataFrame({
        "messages": enc_rows.groupby("variant").size(),
        "exact_recovery_pct": enc_rows.groupby("variant")["ok"].mean() * 100,
        "overflow_msgs": rec[rec["ok"].isna()].groupby("variant").size().reindex(names, fill_value=0),
        "out_of_support_msgs": (rec["reason"] == "out_of_support").groupby(rec["variant"]).sum().reindex(names, fill_value=0),
        "dialogs_fully_encoded_pct": by_dialog.groupby("variant").mean() * 100,
    })

    # Fresh-process decode of the same seeds: catches state that leaks between encode and decode.
    xproc = {}
    xnames = [v for v in a.xproc_variants.split(",") if v in names]
    if xnames:
        sf, df = out / "_seeds.json", out / "_decoded.json"
        sf.write_text(json.dumps({k: v for k, v in seeds.items() if k.split("|")[0] in xnames}), encoding="utf-8")
        cmd = [sys.executable, __file__, "--model", a.model, "--out", str(out), "--decode-only", str(sf),
               "--decode-out", str(df), "--seed-bits", str(a.seed_bits), "--k", str(a.k), "--saac-topk", str(a.saac_topk),
               "--max-entities", str(a.max_entities), "--extractor", a.extractor, "--device", a.device]
        if a.adapter:
            cmd += ["--adapter", a.adapter]
        if a.saac_delta is not None:
            cmd += ["--saac-delta", str(a.saac_delta)]
        if a.temperature != 1.0:
            cmd += ["--temperature", repr(a.temperature)]
        subprocess.run(cmd, check=True)
        by_id = {d["id"]: d["utterances"] for d in sample}
        other = json.loads(df.read_text(encoding="utf-8"))
        for v in xnames:
            ks = [k for k in other if k.startswith(v + "|")]
            xproc[v] = sum(other[k] == by_id[k.split("|")[1]][:len(other[k])] for k in ks) / len(ks)
        sf.unlink()
        df.unlink()

    # Capacity: bits each message needs, from a seed long enough for every message. Under SAAC a dialog stops at its
    # first out-of-support turn, which no seed length fixes.
    wide = DTE(dte.lm, tok, replace(dte.cfg, seed_bits=1024))
    b = pd.DataFrame([{"variant": name, "dialog_id": d["id"], "turn": i, "n_tokens": e.n_tokens, "bits": e.bits,
                       "bits_before_end": e.bits_before_end}
                      for name in names for d in sample
                      for i, e in enumerate(encode_prefix(wide, new_state(name), d["utterances"], random.Random(a.seed))[0])])
    cap = b.groupby("variant").agg(mean_bits=("bits", "mean"), p50=("bits", "median"),
                                   p95=("bits", lambda x: x.quantile(.95)), max_bits=("bits", "max"),
                                   real_tokens_mean=("n_tokens", "mean"))
    need = b.assign(need=b["bits_before_end"] + dte.cfg.min_range_bits)
    for n in (256, 384, 512):
        cap[f"msg_fit_{n}_pct"] = need.groupby("variant")["need"].apply(lambda x: (x <= n).mean() * 100)
        cap[f"dialog_fit_{n}_pct"] = need.groupby(["variant", "dialog_id"])["need"].max().le(n).groupby("variant").mean() * 100
    print(f"capacity done ({(time.perf_counter() - t_all) / 60:.1f} min)", flush=True)

    # SAAC support coverage: share of real messages the truncated distribution can encode at all, with the true history.
    support = {}
    if dte.cfg.saac_delta is not None:
        # A step narrows the interval by at most ~2^precision (one more bit covers rounding), so this seed never runs out
        # before max_tokens.
        bits = -(-(dte.cfg.max_tokens * (dte.cfg.precision + 1) + dte.cfg.min_range_bits) // 8) * 8
        widest = DTE(dte.lm, tok, replace(dte.cfg, seed_bits=bits))
        for name in names:
            flags = [in_support(widest, new_state(name), d["utterances"]) for d in sample]
            known = [x for f in flags for x in f if x is not None]
            support[name] = {"messages": len(known), "over_max_tokens": sum(x is None for f in flags for x in f),
                             "msg_in_support_pct": 100 * sum(known) / len(known),
                             "dialog_in_support_pct": 100 * sum(all(x is not False for x in f) for f in flags) / len(flags)}
        print(f"support done ({(time.perf_counter() - t_all) / 60:.1f} min)", flush=True)

    decoy, decoy_summary = decoys(a, dte, new_state, out)
    print(f"decoys done ({(time.perf_counter() - t_all) / 60:.1f} min)", flush=True)

    report = {
        "config": config(a, dte),
        "exact_recovery": records(recovery),
        "cross_process_identical": xproc,
        "capacity": records(cap),
        "saac_support": support,
        "decoy": records(decoy_summary),
        "latency_ms_per_token": records(enc_rows.groupby("variant")[["ms_enc_tok", "ms_dec_tok"]].mean()),
        "minutes": (time.perf_counter() - t_all) / 60,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    rec.to_csv(out / "recovery.csv", index=False)
    b.to_csv(out / "bits.csv", index=False)
    failed = enc_rows[~enc_rows["ok"]]
    print(f"done in {report['minutes']:.1f} min; recovery failures: {len(failed)}", flush=True)
    if len(failed) or any(v < 1 for v in xproc.values()):
        sys.exit("EXACT RECOVERY FAILED")


if __name__ == "__main__":
    main()
