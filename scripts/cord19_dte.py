"""Exact recovery on CORD-19 test for one scheme (A1, A2, A4 at T*; B2 = gpt2-medium, SAAC delta = 0.01, T = 1).

- Sequences: 100 test abstracts sampled with seed 42, 8 sentences each, at the seed length of outputs/cord19/
  seed_bits.json. A1/A2/A4 encode a sequence turn by turn with their context (eval_dte.encode_prefix) and decode it
  with the decoded history (decode_dialog). B2 encodes every message on its own (bare <|endoftext|> prompt, so the
  encoding does not depend on the history); a message outside the SAAC support is counted as rejected, not encoded.
- Single messages (A1 and B2): 100 messages of single_test.jsonl (seed 42), each encoded as turn 0 of its own
  sequence, as in the single-message setting (A1's prompt carries the speaker tag of the turn, so turn 0 differs from
  odd turns).
- Fresh-process check: the seeds of the first 20 sampled sequences are decoded again in a new process
  (eval_dte.py --decode-only).

Recovery must be 100% on every encoded message, else the script exits with an error.

    python scripts/cord19_dte.py --scheme A4

Writes outputs/cord19/recovery/<scheme>/{recovery.csv, report.json}.
"""
import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from dte import DTE, CapacityError, DTEConfig, HFCausalLM, OutOfSupportError, decode_dialog, set_deterministic
set_deterministic()  # before the first CUDA op

import pandas as pd
from transformers import AutoTokenizer

import sft
from context import DialogueState, variants
from cord19 import DATA_DIR, OUT_DIR, check_disk, use_cord19
from eval_dte import encode_prefix
from graph import EXTRACTORS
from lora import load_model

QWEN, ADAPTER = "Qwen/Qwen2.5-0.5B", "outputs/cord19/runs/lora_r16_lr0.0001"
SCHEMES = {**{v: {"model": QWEN, "adapter": ADAPTER, "saac_delta": None} for v in ("A1", "A2", "A4")},
           "B2": {"model": "gpt2-medium", "adapter": None, "saac_delta": 0.01}}
N_SEQ, N_XPROC, N_SINGLE = 100, 20, 100
SEED = 42


def scheme_config(name):
    sb = json.loads((OUT_DIR / "seed_bits.json").read_text(encoding="utf-8"))
    tstar = {k: float(v) for k, v in (x.split("=") for x in sb["tstar"].split(","))}
    return {**SCHEMES[name], "seed_bits": sb["seed_bits"], "temperature": tstar.get(name, 1.0)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scheme", required=True, choices=sorted(SCHEMES))
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    check_disk()
    use_cord19()
    cfg = scheme_config(a.scheme)
    out = OUT_DIR / "recovery" / a.scheme
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = load_model(cfg["model"], None if cfg["adapter"] is None else str(ROOT / cfg["adapter"]), device=a.device)
    dte = DTE(HFCausalLM(model), tok, DTEConfig(seed_bits=cfg["seed_bits"], saac_delta=cfg["saac_delta"],
                                                 temperature=cfg["temperature"]))
    ext, vs = EXTRACTORS["spacy"](), variants(2)
    new_state = lambda: DialogueState(vs[a.scheme], tok, ext, max_entities=10)
    per_message = a.scheme == "B2"

    sample = random.Random(SEED).sample(sft.load_dialogs("test"), N_SEQ)
    rng, rows, seeds, expected = random.Random(SEED), [], {}, {}
    for d in sample:
        texts = d["utterances"]
        if per_message:
            prompt = new_state().prompt_ids()
            enc = []
            for i, text in enumerate(texts):
                try:
                    enc.append((i, dte.encode(prompt, text, rng)))
                except CapacityError as e:
                    rows.append({"part": "sequence", "dialog_id": d["id"], "turn": i, "ok": None,
                                 "reason": "out_of_support" if isinstance(e, OutOfSupportError) else "capacity"})
            dec = [dte.decode(prompt, e.seed) for _, e in enc]
        else:
            e_list, overflow = encode_prefix(dte, new_state(), texts, rng)
            enc = list(enumerate(e_list))
            if overflow is not None:
                rows.append({"part": "sequence", "dialog_id": d["id"], "turn": overflow[0], "ok": None,
                             "reason": overflow[1]})
            dec = decode_dialog(dte, new_state(), [e.seed for _, e in enc])
        for (i, e), x in zip(enc, dec):
            rows.append({"part": "sequence", "dialog_id": d["id"], "turn": i, "ok": x.text == texts[i] and x.status == "eom",
                         "reason": None, "n_tokens": e.n_tokens, "bits": e.bits})
        seeds[f"{a.scheme}|{d['id']}"] = [e.seed.hex() for _, e in enc]
        expected[f"{a.scheme}|{d['id']}"] = [texts[i] for i, _ in enc]
    print(f"sequences done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    if a.scheme in ("A1", "B2"):
        with open(DATA_DIR / "single_test.jsonl", encoding="utf-8") as f:
            single = random.Random(SEED).sample([json.loads(l) for l in f], N_SINGLE)
        for r in single:
            st = new_state()
            try:
                e = dte.encode(st.prompt_ids(), r["text"], rng)
            except CapacityError as err:
                rows.append({"part": "single", "dialog_id": r["id"], "turn": 0, "ok": None,
                             "reason": "out_of_support" if isinstance(err, OutOfSupportError) else "capacity"})
                continue
            x = dte.decode(new_state().prompt_ids(), e.seed)
            rows.append({"part": "single", "dialog_id": r["id"], "turn": 0, "ok": x.text == r["text"] and x.status == "eom",
                         "reason": None, "n_tokens": e.n_tokens, "bits": e.bits})
        print(f"single messages done ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)

    # Fresh-process decode of the first N_XPROC sequences
    keys = [f"{a.scheme}|{d['id']}" for d in sample[:N_XPROC]]
    sf, df = out / "_seeds.json", out / "_decoded.json"
    sf.write_text(json.dumps({k: seeds[k] for k in keys}), encoding="utf-8")
    cmd = [sys.executable, str(ROOT / "scripts" / "eval_dte.py"), "--model", cfg["model"], "--out", str(out),
           "--decode-only", str(sf), "--decode-out", str(df), "--seed-bits", str(cfg["seed_bits"]), "--k", "2",
           "--saac-topk", "50", "--max-entities", "10", "--extractor", "spacy", "--device", a.device]
    if cfg["adapter"]:
        cmd += ["--adapter", str(ROOT / cfg["adapter"])]
    if cfg["saac_delta"] is not None:
        cmd += ["--saac-delta", str(cfg["saac_delta"])]
    if cfg["temperature"] != 1.0:
        cmd += ["--temperature", repr(cfg["temperature"])]
    subprocess.run(cmd, check=True)
    other = json.loads(df.read_text(encoding="utf-8"))
    xproc_ok = sum(other[k] == expected[k] for k in keys)
    sf.unlink()
    df.unlink()

    rec = pd.DataFrame(rows)
    rec.to_csv(out / "recovery.csv", index=False)
    report = {"scheme": a.scheme, "config": cfg, "seed": SEED, "parts": {}, "cross_process": {
        "sequences": len(keys), "identical": xproc_ok, "identical_pct": 100 * xproc_ok / len(keys)}}
    failed = 0
    for part, g in rec.groupby("part"):
        e = g[g["ok"].notna()]
        n_msgs = N_SEQ * 8 if part == "sequence" else N_SINGLE
        failed += int((~e["ok"].astype(bool)).sum())
        report["parts"][part] = {
            "messages": n_msgs, "encoded": len(e), "exact_recovery_pct": 100 * e["ok"].astype(bool).mean(),
            "rejected_out_of_support": int((g["reason"] == "out_of_support").sum()),
            "rejected_out_of_support_pct": 100 * (g["reason"] == "out_of_support").sum() / n_msgs,
            "capacity_overflow": int((g["reason"] == "capacity").sum())}
    report["minutes"] = (time.perf_counter() - t0) / 60
    ok = not failed and xproc_ok == len(keys) and not any(r["capacity_overflow"] for r in report["parts"].values())
    # report.json is the stage's done file, so it is written only when recovery is exact
    (out / ("report.json" if ok else "report_failed.json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1), flush=True)
    if not ok:
        sys.exit("EXACT RECOVERY FAILED")


if __name__ == "__main__":
    main()
