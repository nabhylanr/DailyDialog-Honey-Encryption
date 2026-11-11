"""Baseline B1: choose the ELECTRA top-K (D8) on validation dialogs, never on test.

For each K in --ks, on --n-dialogs random validation dialogs cut to 8 turns: B1 structures (A5 forcing at that K),
encryption, decryption under the correct key and --n-wrong uniform wrong keys, then gpt2-large bits per token (S2's
scorer, eval_security.s2_logppl / ln 2) of the B1_real dialog and of every wrong-key decryption. The chosen K minimizes
|mean bits/token(decoy) - mean bits/token(real)|. The public context list C uses the first --train-limit train dialogs
(at that K) plus the validation contexts, so the K runs are cheap; C only decides which keyword sets the decoys draw.

Outputs: outputs/b1/k_calibration.md (per-K table: gap, forced-keyword rate, round-trip rate, 3 example decoys),
outputs/b1/k_calibration.json (chosen K), caches in outputs/b1/k_calibration/ (resumable).

    python scripts/b1_calibrate_k.py
    python scripts/b1_calibrate_k.py --stub --stub-lm --n-dialogs 4 --train-limit 50 --out outputs/b1/stub_test/kcal
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from b1 import build_context_list, conversation_context, tokenize
from b1_decoys import eval_structures, load_models, log, run_dialog, train_contexts
from cipher import KDFParams
from dailydialog import PROCESSED_DIR


def validation_dialogs(n, turns, seed):
    with open(PROCESSED_DIR / "dialogs_validation.jsonl", encoding="utf-8") as f:
        ds = [(d["id"], [tokenize(u) for u in d["utterances"][:turns]]) for d in map(json.loads, f)]
    ds = sorted((i, ms) for i, ms in ds if len(ms) == turns and all(ms))
    return sorted(random.Random(seed).sample(ds, n))


def read_cache(path):
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    text = text[:text.rfind("\n") + 1]
    return {r["key"]: r for r in map(json.loads, text.splitlines()) if r}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser()
    p.add_argument("--ks", default="5,10,20,50")
    p.add_argument("--n-dialogs", type=int, default=30)
    p.add_argument("--n-wrong", type=int, default=10, help="wrong keys per dialog")
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--train-limit", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs/b1/k_calibration", help="cache dir; .md / .json go next to it")
    p.add_argument("--mlm", default="google/electra-base-generator")
    p.add_argument("--keybert", default="all-MiniLM-L6-v2")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--stub", action="store_true")
    p.add_argument("--stub-lm", action="store_true", help="character model instead of gpt2-large (tests)")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    t0 = time.perf_counter()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    ks = [int(x) for x in a.ks.split(",")]
    dialogs = validation_dialogs(a.n_dialogs, a.turns, a.seed)
    mlm, kwx, caser, dev = load_models(a)
    log(f"K calibration: K in {ks}, {len(dialogs)} validation dialogs x {a.turns} turns, {a.n_wrong} wrong keys, "
        f"device {dev}", t0)

    if a.stub_lm:
        def bits(u):
            text = " ".join(u)
            return float(np.mean([(ord(c) % 7) / 3 for c in text])) if text else 0.0
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import eval_security as es
        tok = AutoTokenizer.from_pretrained(es.FLUENCY_LM)
        lm = AutoModelForCausalLM.from_pretrained(es.FLUENCY_LM).to(dev).eval()

        def bits(u):
            with torch.no_grad():
                return es.s2_logppl(lm, tok, u, dev) / math.log(2)
    lm_path = out / "lm_bits.jsonl"
    lm_cache = read_cache(lm_path)
    lm_f = open(lm_path, "a", encoding="utf-8")

    def scored(key, u):
        if key not in lm_cache:
            lm_cache[key] = {"key": key, "bits": bits(u)}
            lm_f.write(json.dumps(lm_cache[key]) + "\n")
            lm_f.flush()
        return lm_cache[key]["bits"]

    rows, examples = [], {}
    for k in ks:
        ak = argparse.Namespace(**{**vars(a), "k": k, "out_root": str(out), "n_keys": 1 + a.n_wrong})
        dk = out / f"k{k}"
        dk.mkdir(exist_ok=True)
        train = train_contexts(ak, mlm, kwx, caser, t0)
        ss_all = eval_structures(ak, mlm, kwx, caser, dialogs, dk, t0)
        C, C_index = build_context_list([r["context"] for r in train] + [conversation_context(ss) for ss in ss_all])
        prog_path = dk / "progress.jsonl"
        prog = read_cache(prog_path)
        with open(prog_path, "a", encoding="utf-8") as f:
            for (did, _), ss in zip(dialogs, ss_all):
                if did not in prog:
                    r = run_dialog(ak, mlm, did, ss, C, C_index, KDFParams()) | {"key": did}
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
                    prog[did] = r
        real_b, dec_b, rt = [], [], []
        for did, _ in dialogs:
            r = prog[did]
            rt += r["round_trip"]
            real_b.append(scored(f"real|{did}", r["real"]))
            dec_b.append(np.mean([scored(f"{k}|{did}|{c}", cand["utterances"])
                                  for c, cand in enumerate(r["candidates"]) if c > 0]))
        ss = [s for d in ss_all for s in d]
        n_tok = sum(len(s.tokens) for s in ss)
        n_forced = sum(len(s.forced) for s in ss)
        n_kb = sum(len(s.kb_keywords) for s in ss)
        rows.append({"k": k, "real_bits": float(np.mean(real_b)), "decoy_bits": float(np.mean(dec_b)),
                     "gap": abs(float(np.mean(dec_b)) - float(np.mean(real_b))),
                     "forced_pct_tokens": 100 * n_forced / n_tok,
                     "forced_pct_non_keybert": 100 * n_forced / max(n_tok - n_kb, 1),
                     "keyword_pct": 100 * sum(sum(s.identifier.keyword) for s in ss) / n_tok,
                     "round_trip": f"{sum(rt)}/{len(rt)}", "round_trip_rate": sum(rt) / len(rt), "C": len(C)})
        examples[k] = [(did, prog[did]["real"], prog[did]["candidates"][1]["utterances"]) for did, _ in dialogs[:3]]
        log(f"K = {k}: real {rows[-1]['real_bits']:.3f}, decoy {rows[-1]['decoy_bits']:.3f} bits/token, "
            f"gap {rows[-1]['gap']:.3f}, forced {rows[-1]['forced_pct_tokens']:.1f}% of tokens, "
            f"round trip {rows[-1]['round_trip']}", t0)
    lm_f.close()

    best = min(rows, key=lambda r: (round(r["gap"], 9), r["forced_pct_tokens"]))  # tie: fewer forced keywords
    L = ["# B1: calibration of the ELECTRA top-K (D8)", "",
         f"{len(dialogs)} validation dialogs (dialogs_validation.jsonl, random.Random({a.seed}) sample of those with "
         f"≥ {a.turns} non-empty turns, cut to {a.turns}); never test. Per dialog the B1_real dialog and {a.n_wrong} "
         "wrong-key decryptions. Bits/token: gpt2-large mean NLL of the message tokens of \"A: …\\nB: …\" "
         "(eval_security.s2_logppl) / ln 2, averaged per dialog over the wrong keys, then over dialogs. "
         f"C = first {a.train_limit} train dialogs + the validation contexts, at the same K. "
         f"**Chosen K = {best['k']}** (smallest |gap|).", "",
         "| K | gap \\|decoy − real\\| | decoy bits/token | real bits/token | forced keywords (% tokens) | "
         "forced (% non-KeyBERT tokens) | all keywords (% tokens) | round trip | \\|C\\| |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        mark = " **(chosen)**" if r is best else ""
        L.append(f"| {r['k']}{mark} | {r['gap']:.3f} | {r['decoy_bits']:.3f} | {r['real_bits']:.3f} | "
                 f"{r['forced_pct_tokens']:.1f} | {r['forced_pct_non_keybert']:.1f} | {r['keyword_pct']:.1f} | "
                 f"{r['round_trip']} | {r['C']} |")
    L += ["", "## Example decoys (wrong key 1, first 3 validation dialogs, first 3 turns)", ""]
    for k in ks:
        L += [f"### K = {k}", ""]
        for did, real, dec in examples[k]:
            L += [f"**{did}**", ""]
            for t in range(3):
                L += [f"- real: {real[t]}", f"  decoy: {dec[t]}"]
            L.append("")
    md = out.parent / f"{out.name}.md"
    md.write_text("\n".join(L), encoding="utf-8")
    (out.parent / f"{out.name}.json").write_text(json.dumps({"chosen_k": best["k"], "rows": rows,
                                                             "dialogs": [d for d, _ in dialogs]}, indent=2),
                                                 encoding="utf-8")
    log(f"wrote {md}", t0)
    print(f"CHOSEN_K={best['k']}", flush=True)


if __name__ == "__main__":
    main()
