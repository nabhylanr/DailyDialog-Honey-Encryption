"""Step 6: pick the final configuration on validation only (graph size G, extractor, seed length, adapter).

Stages, each resumable (a stage whose output exists is skipped), all results in outputs/select/:
  1. bits      Teacher-forced bits per message on all validation dialogs for every adapter in outputs/runs/lora_*:
               A1, A2, A5 once; A3, A4 at G in {5, 10, 20}.
  2. rule      LoRA on rule-extractor facts with the recipe of the best spacy base adapter, then stage 1 for it. The
               existing adapters only saw spaCy facts, so this is the fair way to compare extractors.
  3. choose    G = default 10 unless another size is >= 0.1 bit/msg better (CI excluding 0); extractor = lower A4 bits between the rule adapter
               and its spacy twin. Finalists = best A4 adapter + best adapter of the other start model.
  4. capacity  Per finalist: teacher-forced bits for A1 (the most expensive variant) on all of train and every variant
               on validation. Messages above --screen-bits are re-encoded with the real DTE for their exact interval.
               Seed length = smallest of 256/384/512/768/1024 bits that fits every message the
               encoder accepts; messages over max_tokens are rejected whatever the seed and reported.
  5. decoy     scripts/eval_dte.py per finalist at the chosen G, extractor and seed length with 300 decoy dialogs.
  6. decide    Adapter with fewer rejectable A4 decoy dialogs if Fisher p < 0.05, otherwise the one with lower A4 bits.

Teacher-forced bits approximate DTE bits closely (the DTE renormalizes over allowed tokens and quantizes to 2^-32), so
stages 1-3 rank configurations without running the coder. Writes summary.md and report.json.

    python scripts/select_config.py --smoke   # ~15 min check on tiny data, writes outputs/select_smoke
    python scripts/select_config.py
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dte import DTE, CapacityError, DTEConfig, HFCausalLM, set_deterministic
set_deterministic()  # before the first CUDA op; stage 4 runs the coder in this process

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from lora import load_model
from sft import build_examples, load_dialogs, message_bits

RUNS = ROOT / "outputs" / "runs"
GRAPH_SIZES = (5, 10, 20)
SEED_OPTIONS = (256, 384, 512, 768, 1024)
SMOKE_ADAPTERS = ("lora_base_r16_lr0.0001", "lora_instruct_r16_lr0.0002")


def log(s):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
    print(line, flush=True)
    with open(OUT / "select.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def adapter_info(d):
    cfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
    return {"name": d.name, "dir": d, "model": cfg["base_model"], "extractor": cfg.get("extractor", "spacy"),
            "start": "instruct" if "instruct" in cfg["base_model"].lower() else "base", "r": cfg["r"], "lr": cfg["lr"]}


def examples_for(info, tok, split, limit, graph_variants=("A3", "A4"), plain_variants=("A1", "A2", "A5"),
                 sizes=GRAPH_SIZES):
    ds = load_dialogs(split, limit, A.seed, info["extractor"])
    ex = build_examples(ds, tok, list(plain_variants), A.k, (10,)) if plain_variants else []
    if graph_variants:
        ex += build_examples(ds, tok, list(graph_variants), A.k, sizes)
    for e in ex:
        if e["variant"] not in graph_variants:
            e["graph_size"] = 0  # no graph in the prompt
    return ex


def bits_frame(info, ex, bits):
    return pd.DataFrame({"adapter": info["name"], "start": info["start"], "extractor": info["extractor"],
                         "variant": [e["variant"] for e in ex], "graph_size": [e["graph_size"] for e in ex],
                         "dialog": [e["dialog"] for e in ex], "turn": [e["turn"] for e in ex],
                         "n_tokens": [len(e["msg"]) for e in ex], "bits": bits})


def stage_bits(info):
    f = OUT / "bits" / f"{info['name']}.csv"
    if not f.exists():
        log(f"bits: {info['name']}")
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(info["model"])
        ex = examples_for(info, tok, "validation", A.val_dialogs)
        model = load_model(info["model"], info["dir"], attn="sdpa")
        bits = message_bits(model, ex, tok.pad_token_id or tok.eos_token_id, "cuda")
        del model
        torch.cuda.empty_cache()
        f.parent.mkdir(parents=True, exist_ok=True)
        bits_frame(info, ex, bits).to_csv(f, index=False)
        log(f"bits: {info['name']} done, {len(ex)} messages in {(time.perf_counter() - t0) / 60:.1f} min")
    return pd.read_csv(f)


def run_stage(name, cmd, done):
    """Subprocess stage with its own log; skipped when `done` exists. Returns success."""
    if done.exists():
        return True
    log(f"start {name}")
    t0 = time.perf_counter()
    done.parent.mkdir(parents=True, exist_ok=True)
    with open(done.parent / "stage.log", "a", encoding="utf-8") as f:
        rc = subprocess.run([sys.executable, *map(str, cmd)], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
    ok = rc == 0 and done.exists()
    log(f"{'done' if ok else f'FAILED (exit {rc})'} {name} in {(time.perf_counter() - t0) / 60:.0f} min "
        f"(see {done.parent / 'stage.log'})")
    return ok


def per_dialog(df, adapter, variant, g):
    x = df[(df.adapter == adapter) & (df.variant == variant) & (df.graph_size == g)]
    return x.groupby("dialog")["bits"].mean()


def paired_ci(a, b, n_boot=2000):
    """Mean of a - b over dialogs with a 95% bootstrap CI (paired by dialog)."""
    d = (a - b).dropna().to_numpy()
    rng = np.random.default_rng(A.seed)
    boots = rng.choice(d, (n_boot, len(d))).mean(1)
    return {"diff": float(d.mean()), "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
            "dialogs": int(len(d))}


def stage_capacity(info, g):
    f = OUT / "capacity" / f"{info['name']}_G{g}.json"
    if f.exists():
        res = json.loads(f.read_text(encoding="utf-8"))
        for k in ("fit_pct", "messages_over"):  # JSON object keys come back as strings
            res[k] = {int(n): v for n, v in res[k].items()}
        return res
    log(f"capacity: {info['name']}")
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(info["model"])
    ex = (examples_for(info, tok, "validation", A.val_dialogs, sizes=(g,))
          + examples_for(info, tok, "train", A.train_dialogs, graph_variants=(), plain_variants=("A1",)))
    split = ["train" if e["dialog"].startswith("train") else "validation" for e in ex]
    model = load_model(info["model"], info["dir"], attn="sdpa")
    est = message_bits(model, ex, tok.pad_token_id or tok.eos_token_id, "cuda")
    del model
    torch.cuda.empty_cache()

    # Messages longer than max_tokens are rejected by the encoder whatever the seed length, so they are reported
    # separately and do not drive the seed choice. Exact bits for the rest that could come close to 256 bits.
    max_tok = DTEConfig().max_tokens
    too_long = {j for j, e in enumerate(ex) if len(e["msg"]) > max_tok}
    cand = sorted((j for j, b in enumerate(est) if b > A.screen_bits and j not in too_long),
                  key=lambda j: -est[j])[:A.max_verify]
    exact, unencodable = {}, {}
    if cand:
        model = load_model(info["model"], info["dir"])  # fp32 eager, as in the DTE eval
        dte = DTE(HFCausalLM(model), tok, DTEConfig(seed_bits=1024))
        for j in cand:
            try:
                exact[j] = dte.encode(ex[j]["prompt"], ex[j]["text"]).bits_before_end + dte.cfg.min_range_bits
            except CapacityError as e:  # e.g. an empty interval: does not fit any seed length either
                unencodable[j] = str(e)
        del model, dte
        torch.cuda.empty_cache()
    min_range = DTEConfig().min_range_bits
    excluded = too_long | set(unencodable)
    need = [exact.get(j, b + min_range) for j, b in enumerate(est) if j not in excluded]
    unverified_max = max((b for j, b in enumerate(est) if j not in exact and j not in excluded), default=0) + min_range

    def where(j):
        return {"split": split[j], "variant": ex[j]["variant"], "dialog": ex[j]["dialog"], "turn": ex[j]["turn"],
                "tokens": len(ex[j]["msg"])}

    res = {
        "adapter": info["name"], "graph_size": g, "messages": len(ex), "max_tokens": max_tok,
        "over_max_tokens": [where(j) for j in sorted(too_long)],
        "unencodable": [{**where(j), "error": unencodable[j]} for j in sorted(unencodable)],
        "messages_by_split": {s: split.count(s) for s in ("validation", "train")},
        "screen_bits": A.screen_bits, "verified_with_dte": len(exact),
        "all_screened_verified": len(cand) == sum(b > A.screen_bits for b in est),
        "max_need_bits": max(need), "max_unverified_need_bits": unverified_max,
        "top": [{**where(j), "teacher_forced_bits": est[j], "dte_need_bits": exact.get(j)} for j in cand[:10]],
        "fit_pct": {n: 100 * sum(x <= n for x in need) / len(need) for n in SEED_OPTIONS},
        "messages_over": {n: sum(x > n for x in need) for n in SEED_OPTIONS},
    }
    res["seed_bits"] = next((n for n in SEED_OPTIONS if res["messages_over"][n] == 0), None)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(f"capacity: {info['name']} done in {(time.perf_counter() - t0) / 60:.1f} min, max need "
        f"{res['max_need_bits']:.0f} bits -> seed {res['seed_bits']}")
    return res


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [100 * (c - h), 100 * (c + h)]


def fisher_two_sided(a, n1, b, n2):
    """Two-sided Fisher exact test for a/n1 vs b/n2."""
    k, n = a + b, n1 + n2
    pmf = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p0 = pmf(a)
    return min(1.0, sum(pmf(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pmf(x) <= p0 * (1 + 1e-9)))


def decoy_stats(eval_dir):
    d = pd.read_csv(eval_dir / "decoy.csv")
    out = {}
    for v, x in d.groupby("variant"):
        dial = x.groupby("dialog")["rejectable"].any()
        k, n = int(dial.sum()), int(len(dial))
        out[v] = {"dialogs": n, "rejectable_dialogs": k, "dialog_rejectable_pct": 100 * k / n,
                  "ci95": wilson(k, n), "turn_rejectable_pct": 100 * x["rejectable"].mean(),
                  "truncated_pct": 100 * x["truncated"].mean(), "decoy_tokens_mean": float(x["n_tokens"].mean())}
    return out


def main():
    global A, OUT
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-decoy", type=int, default=300)
    p.add_argument("--screen-bits", type=float, default=200, help="re-encode messages above this with the real DTE")
    p.add_argument("--max-verify", type=int, default=400)
    p.add_argument("--default-g", type=int, default=10, choices=GRAPH_SIZES)
    p.add_argument("--min-gain-bits", type=float, default=0.1, help="smallest A4 gain (bits/msg) that changes G")
    A = p.parse_args()
    A.val_dialogs = A.train_dialogs = None
    train_args, eval_args = [], ["--n-decoy", str(A.n_decoy)]
    if A.smoke:
        A.val_dialogs, A.train_dialogs, A.screen_bits, A.max_verify = 15, 30, 60, 5
        train_args = ["--train-dialogs", "40", "--val-dialogs", "10", "--epochs", "1", "--evals-per-epoch", "1"]
        eval_args = ["--n-dialogs", "2", "--variants", "A1,A4", "--n-decoy", "3", "--decoy-turns", "2"]
    OUT = ROOT / "outputs" / ("select_smoke" if A.smoke else "select")
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"config": {k: v for k, v in vars(A).items()}, "graph_sizes": GRAPH_SIZES, "seed_options": SEED_OPTIONS}

    # 1. Teacher-forced bits for the existing (spaCy) adapters.
    infos = [adapter_info(d) for d in sorted(RUNS.glob("lora_*")) if (d / "adapter.safetensors").exists()]
    if A.smoke:
        infos = [i for i in infos if i["name"] in SMOKE_ADAPTERS]
    if not infos:
        sys.exit(f"no adapters under {RUNS}")
    df = pd.concat([stage_bits(i) for i in infos], ignore_index=True)

    def a4(name, g):
        return float(df[(df.adapter == name) & (df.variant == "A4") & (df.graph_size == g)]["bits"].mean())

    # G: keep the default (G2 = 10, used in every earlier eval) unless another size is better by at least
    # --min-gain-bits per message with a paired CI over dialogs that excludes 0, on the reference adapter (the spacy
    # base adapter with the lowest A4 bits). With ~7.7k messages, differences far below practical relevance are
    # already significant, hence the minimum effect size.
    spacy = [i for i in infos if i["extractor"] == "spacy"]
    by_g = {g: float(np.mean([a4(i["name"], g) for i in spacy])) for g in GRAPH_SIZES}
    bases = [i for i in spacy if i["start"] == "base"] or spacy
    twin = min(bases, key=lambda i: np.mean([a4(i["name"], g) for g in GRAPH_SIZES]))
    gains = {g: paired_ci(per_dialog(df, twin["name"], "A4", g), per_dialog(df, twin["name"], "A4", A.default_g))
             for g in GRAPH_SIZES if g != A.default_g}
    better = {g: c for g, c in gains.items() if c["ci95"][1] < 0 and -c["diff"] >= A.min_gain_bits}
    g_best = min(better, key=lambda g: better[g]["diff"]) if better else A.default_g
    log(f"A4 bits by G (mean over spacy adapters): {by_g} -> G = {g_best} (reference {twin['name']})")

    # 2. Rule-extractor adapter with the recipe of the reference adapter.
    rule_dir = OUT / f"{twin['name']}_rule"
    ok = run_stage("train rule adapter", [ROOT / "scripts" / "train_lora.py", "--model", twin["model"], "--r", twin["r"],
                                          "--lr", twin["lr"], "--extractor", "rule", "--out", rule_dir, *train_args],
                   rule_dir / "metrics.json")
    rule = None
    if ok:
        rule = adapter_info(rule_dir)
        df = pd.concat([df, stage_bits(rule)], ignore_index=True)

    # 3. Choices from bits.
    table = (df.groupby(["adapter", "variant", "graph_size"])["bits"].mean().unstack(["variant", "graph_size"]))
    report["bits_per_msg"] = {a: {f"{v}" + (f"_G{g}" if g else ""): round(float(x), 3) for (v, g), x in row.items()
                                  if not math.isnan(x)} for a, row in table.iterrows()}
    report["graph_size"] = {"a4_bits_by_g": by_g, "chosen": g_best, "default": A.default_g,
                            "min_gain_bits": A.min_gain_bits}
    others = sorted(set(GRAPH_SIZES) - {g_best})
    report["graph_size"]["paired_vs_chosen"] = {
        f"G{g}": paired_ci(per_dialog(df, twin["name"], "A4", g), per_dialog(df, twin["name"], "A4", g_best))
        for g in others}
    report["graph_effect"] = {
        "A4_minus_A2": paired_ci(per_dialog(df, twin["name"], "A4", g_best), per_dialog(df, twin["name"], "A2", 0)),
        "A3_minus_A1": paired_ci(per_dialog(df, twin["name"], "A3", g_best), per_dialog(df, twin["name"], "A1", 0)),
        "A4_minus_A5": paired_ci(per_dialog(df, twin["name"], "A4", g_best), per_dialog(df, twin["name"], "A5", 0)),
        "adapter": twin["name"]}
    extractor = "spacy"
    if rule is not None:
        cmp = {v: paired_ci(per_dialog(df, rule["name"], v, g_best), per_dialog(df, twin["name"], v, g_best))
               for v in ("A3", "A4")}
        extractor = "rule" if cmp["A4"]["diff"] < 0 else "spacy"
        report["extractor"] = {"rule_minus_spacy": cmp, "spacy_adapter": twin["name"], "rule_adapter": rule["name"],
                               "chosen": extractor}
    else:
        report["extractor"] = {"chosen": "spacy", "note": "rule adapter failed to train; spaCy kept by default"}
    log(f"extractor = {extractor}")

    pool = [i for i in infos + ([rule] if rule else []) if i["extractor"] == extractor]
    f1 = min(pool, key=lambda i: a4(i["name"], g_best))
    rest = [i for i in pool if i["start"] != f1["start"]]
    finalists = [f1] + ([min(rest, key=lambda i: a4(i["name"], g_best))] if rest else [])
    report["finalists"] = [{"adapter": i["name"], "start": i["start"], "a4_bits": a4(i["name"], g_best)} for i in finalists]
    if len(finalists) == 2:
        report["finalists_a4_paired"] = paired_ci(per_dialog(df, finalists[1]["name"], "A4", g_best),
                                                  per_dialog(df, finalists[0]["name"], "A4", g_best))
    log(f"finalists: {[i['name'] for i in finalists]}")
    write_summary(report)

    # 4. Seed length: must fit every train and validation message for every finalist.
    caps = {i["name"]: stage_capacity(i, g_best) for i in finalists}
    need = max(c["max_need_bits"] for c in caps.values())
    seed_bits = next((n for n in SEED_OPTIONS if need <= n), None)
    report["capacity"] = {"per_adapter": caps, "max_need_bits": need, "chosen_seed_bits": seed_bits}
    log(f"seed length = {seed_bits} (max need {need:.0f} bits)")
    write_summary(report)
    if seed_bits is None:
        sys.exit(f"some message needs more than {SEED_OPTIONS[-1]} bits; pick a policy before the decoy stage")

    # 5. Large decoy eval per finalist with the chosen settings (named by them, so a changed choice reruns it).
    def eval_dir(i):
        return OUT / f"eval_{i['name']}_G{g_best}_{extractor}_s{seed_bits}"

    for i in finalists:
        d = eval_dir(i)
        run_stage(f"decoy eval {i['name']}",
                  [ROOT / "scripts" / "eval_dte.py", "--model", i["model"], "--adapter", i["dir"], "--out", d,
                   "--seed-bits", seed_bits, "--max-entities", g_best, "--extractor", extractor, *eval_args],
                  d / "report.json")
    decoys = {i["name"]: decoy_stats(eval_dir(i)) for i in finalists if (eval_dir(i) / "decoy.csv").exists()}
    report["decoy"] = decoys
    for i in finalists:
        r = eval_dir(i) / "report.json"
        if r.exists():
            rr = json.loads(r.read_text(encoding="utf-8"))
            report.setdefault("recovery", {})[i["name"]] = {
                "exact_recovery_min_pct": min(x["exact_recovery_pct"] for x in rr["exact_recovery"]),
                "cross_process": rr["cross_process_identical"]}

    # 6. Adapter.
    names = [i["name"] for i in finalists if i["name"] in decoys]
    chosen, reason = f1["name"], "only finalist" if len(finalists) == 1 else "lower A4 bits"
    if len(names) == 2:
        s = [decoys[n]["A4"] for n in names]
        pval = fisher_two_sided(s[0]["rejectable_dialogs"], s[0]["dialogs"], s[1]["rejectable_dialogs"], s[1]["dialogs"])
        report["decoy_test"] = {"variant": "A4", "fisher_p": pval, "adapters": names}
        if pval < 0.05:
            chosen = min(names, key=lambda n: decoys[n]["A4"]["dialog_rejectable_pct"])
            reason = f"fewer rejectable A4 decoy dialogs (Fisher p = {pval:.3g})"
        else:
            reason = f"decoy rejection not significantly different (Fisher p = {pval:.3g}); lower A4 bits"
    report["decision"] = {"adapter": chosen, "reason": reason, "graph_size": g_best, "extractor": extractor,
                          "seed_bits": seed_bits, "k": A.k}
    log(f"decision: {report['decision']}")
    write_summary(report)


def fmt_ci(c):
    return f"{c['diff']:+.2f} [{c['ci95'][0]:+.2f}, {c['ci95'][1]:+.2f}]"


def write_summary(r):
    (OUT / "report.json").write_text(json.dumps(r, indent=2, default=float), encoding="utf-8")
    L = ["# Configuration selection (validation only)", ""]
    if "decision" in r:
        d = r["decision"]
        L += ["## Decision", "", f"- Adapter: `{d['adapter']}` ({d['reason']})", f"- Graph size: G = {d['graph_size']}",
              f"- Extractor: {d['extractor']}", f"- Seed length: {d['seed_bits']} bits", f"- k = {d['k']}", ""]
    L += ["## Teacher-forced bits per message (validation)", ""]
    cols = sorted({c for row in r["bits_per_msg"].values() for c in row})
    L += ["| Adapter | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    L += [f"| {a} | " + " | ".join(f"{row.get(c, float('nan')):.2f}" for c in cols) + " |"
          for a, row in r["bits_per_msg"].items()]
    g = r["graph_size"]
    L += ["", f"**G:** A4 bits by G (mean over spacy adapters) " +
          ", ".join(f"G{k} {v:.2f}" for k, v in g["a4_bits_by_g"].items()) + f" -> G = {g['chosen']} (default "
          f"{g['default']} unless another G is >= {g['min_gain_bits']} bit/msg better with CI excluding 0). Paired difference vs chosen (bits/msg, 95% CI): " +
          ", ".join(f"{k} {fmt_ci(v)}" for k, v in g["paired_vs_chosen"].items())]
    ge = r["graph_effect"]
    L += ["", f"**Graph effect** ({ge['adapter']}, bits/msg, negative = graph helps): A4-A2 {fmt_ci(ge['A4_minus_A2'])}, "
          f"A3-A1 {fmt_ci(ge['A3_minus_A1'])}, A4-A5 {fmt_ci(ge['A4_minus_A5'])}"]
    e = r["extractor"]
    if "rule_minus_spacy" in e:
        L += ["", f"**Extractor:** rule - spacy (same recipe): A3 {fmt_ci(e['rule_minus_spacy']['A3'])}, "
              f"A4 {fmt_ci(e['rule_minus_spacy']['A4'])} -> {e['chosen']}"]
    else:
        L += ["", f"**Extractor:** {e['chosen']} ({e.get('note', '')})"]
    L += ["", "**Finalists:** " + ", ".join(f"`{f['adapter']}` (A4 {f['a4_bits']:.2f})" for f in r["finalists"])]
    if "finalists_a4_paired" in r:
        L += [f"(second - first: {fmt_ci(r['finalists_a4_paired'])})"]
    if "capacity" in r:
        c = r["capacity"]
        # Capacity files cached before an option was added have no count for it.
        L += ["", "## Seed length", "", "| Adapter | Messages | Verified with DTE | Max need (bits) | "
              + " | ".join(f"Over {n}" for n in SEED_OPTIONS) + " |", "|---|---|---|---|" + "---|" * len(SEED_OPTIONS)]
        L += [f"| {a} | {x['messages']} | {x['verified_with_dte']} | {x['max_need_bits']:.0f} | "
              + " | ".join(str(x["messages_over"].get(n, "–")) for n in SEED_OPTIONS) + " |" for a, x in c["per_adapter"].items()]
        L += ["", f"Chosen: {c['chosen_seed_bits']} bits (need = DTE bits before the terminal token + 16)."]
        for a, x in c["per_adapter"].items():
            if x["over_max_tokens"] or x["unencodable"]:
                L.append(f"- {a}: excluded, rejected by the encoder: {len(x['over_max_tokens'])} message(s) over "
                         f"max_tokens={x['max_tokens']} "
                         + str([(m["dialog"], m["turn"], m["tokens"]) for m in x["over_max_tokens"]])
                         + (f", {len(x['unencodable'])} other unencodable" if x["unencodable"] else ""))
    if r.get("decoy"):
        L += ["", "## Wrong-key decoys (chosen G, extractor, seed length)", "",
              "| Adapter | Variant | Dialogs | Rejectable dialogs % [95% CI] | Rejectable turns % | Truncated % | Tokens |",
              "|---|---|---|---|---|---|---|"]
        for a, vs in r["decoy"].items():
            for v, x in vs.items():
                L.append(f"| {a} | {v} | {x['dialogs']} | {x['dialog_rejectable_pct']:.1f} [{x['ci95'][0]:.1f}, "
                         f"{x['ci95'][1]:.1f}] | {x['turn_rejectable_pct']:.1f} | {x['truncated_pct']:.1f} "
                         f"| {x['decoy_tokens_mean']:.1f} |")
        if "decoy_test" in r:
            L += ["", f"Fisher exact test on A4 rejectable dialogs: p = {r['decoy_test']['fisher_p']:.3g}"]
    if r.get("recovery"):
        L += ["", "Exact recovery at the chosen settings: " + ", ".join(
            f"{a} {x['exact_recovery_min_pct']:.1f}% (cross-process {x['cross_process']})" for a, x in r["recovery"].items())]
    (OUT / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
