"""Overnight run: untuned base vs Instruct, LoRA on both, a small LoRA grid on the better start, DTE eval of each.

Stages run in priority order, each in its own process with its own log. A stage whose result file already exists is
skipped, so the script can be restarted after a crash or reboot and continues where it stopped. A failed stage is
recorded and the rest still run. outputs/runs/summary.md is rewritten after every stage.

    python scripts/overnight.py --smoke   # ~10 min end-to-end check on tiny data, writes outputs/runs_smoke
    python scripts/overnight.py           # the real run
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
MODELS = {"instruct": "Qwen/Qwen2.5-0.5B-Instruct", "base": "Qwen/Qwen2.5-0.5B"}
MAIN_LORA = {"r": 16, "lr": 2e-4}
GRID = [{"r": 16, "lr": 1e-4}, {"r": 32, "lr": 2e-4}, {"r": 8, "lr": 4e-4}]


def lora_name(start, r, lr):
    return f"lora_{start}_r{r}_lr{lr:g}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--no-grid", action="store_true")
    a = p.parse_args()

    runs = ROOT / "outputs" / ("runs_smoke" if a.smoke else "runs")
    runs.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        train_args = ["--train-dialogs", "40", "--val-dialogs", "10", "--epochs", "1", "--evals-per-epoch", "1"]
        eval_args = ["--n-dialogs", "2", "--variants", "A1,A4", "--n-decoy", "2", "--decoy-turns", "2"]
        grid = GRID[:1]
    else:
        train_args, eval_args, grid = [], [], GRID
    status = {}
    log_f = open(runs / "overnight.log", "a", encoding="utf-8")

    def log(s):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {s}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    def stage(name, script, args, done_file):
        out = runs / name
        if (out / done_file).exists():
            status[name] = "done (earlier)"
            return True
        out.mkdir(parents=True, exist_ok=True)
        log(f"start {name}")
        t0 = time.perf_counter()
        with open(out / "stage.log", "a", encoding="utf-8") as f:
            rc = subprocess.run([PY, str(ROOT / "scripts" / script), "--out", str(out), *args],
                                stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                                env={**os.environ, "PYTHONIOENCODING": "utf-8"}).returncode
        mins = (time.perf_counter() - t0) / 60
        ok = rc == 0 and (out / done_file).exists()
        status[name] = f"{'ok' if ok else f'FAILED (exit {rc})'}, {mins:.0f} min"
        log(f"{'done' if ok else 'FAILED'} {name} in {mins:.0f} min (see {out / 'stage.log'})")
        write_summary(runs, status)
        return ok

    def train(start, r, lr):
        name = lora_name(start, r, lr)
        stage(name, "train_lora.py", ["--model", MODELS[start], "--r", str(r), "--lr", str(lr), *train_args],
              "metrics.json")
        return name

    def evaluate(name, start, adapter=None):
        args = ["--model", MODELS[start], *eval_args]
        if adapter:
            if not (runs / adapter / "adapter.safetensors").exists():
                status[name] = "skipped (no adapter)"
                return
            args += ["--adapter", str(runs / adapter)]
        stage(name, "eval_dte.py", args, "report.json")

    # 1. Untuned models: which start produces fewer truncated decoys and fewer bits?
    for start in MODELS:
        evaluate(f"eval_{start}", start)
    # 2. Same LoRA recipe on both starts, each evaluated right away so results exist even if the night is cut short.
    mains = {}
    for start in MODELS:
        mains[start] = train(start, **MAIN_LORA)
        evaluate(f"eval_{mains[start]}", start, mains[start])
    # 3. Grid on the start with the lower validation bits/message after LoRA.
    if not a.no_grid:
        scores = {s: best_val(runs / n) for s, n in mains.items()}
        scores = {s: v for s, v in scores.items() if v is not None}
        if scores:
            start = min(scores, key=scores.get)
            log(f"grid on '{start}' (val bits/msg after LoRA: {scores})")
            for g in grid:
                name = train(start, **g)
                evaluate(f"eval_{name}", start, name)
    write_summary(runs, status)
    log("all stages finished")


def best_val(run):
    f = run / "metrics.json"
    return json.loads(f.read_text(encoding="utf-8"))["best_val_bits_per_msg"] if f.exists() else None


def _rows(report, key):
    return {r["variant"]: r for r in report.get(key, [])}


def write_summary(runs, status):
    lines = ["# Overnight runs", "", "Stage status:", ""] + [f"- `{k}`: {v}" for k, v in status.items()] + [""]

    lines += ["## LoRA training (validation, teacher forcing)", "",
              "| Run | Untuned bits/msg | Best bits/msg | Steps | Min |", "|---|---|---|---|---|"]
    for d in sorted(runs.glob("lora_*")):
        f = d / "metrics.json"
        if f.exists():
            m = json.loads(f.read_text(encoding="utf-8"))
            lines.append(f"| {d.name} | {m['untuned_val']['all']['bits_per_msg']:.2f} | {m['best_val_bits_per_msg']:.2f} "
                         f"| {m['steps']} | {m['minutes']:.0f} |")

    lines += ["", "## DTE eval (A4 unless noted; decoy columns for A1 / A4)", "",
              "| Run | Recovery % | Xproc | Bits/msg A4 | Fit 256 msg % | Fit 256 dialog % | Fit 384 dialog % "
              "| Decoy truncated % | Decoy rejectable % | Decoy dialog rejectable % | Decoy tokens | Min |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in sorted(runs.glob("eval_*")):
        f = d / "report.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        rec, cap, dec = _rows(r, "exact_recovery"), _rows(r, "capacity"), _rows(r, "decoy")
        c4 = cap.get("A4", {})
        rec_min = min((x["exact_recovery_pct"] for x in rec.values()), default=float("nan"))
        xp = min(r["cross_process_identical"].values(), default=float("nan"))

        def both(col, fmt="{:.1f}"):
            return " / ".join(fmt.format(dec[v][col]) if v in dec else "-" for v in ("A1", "A4"))

        lines.append(f"| {d.name} | {rec_min:.2f} | {xp:.2f} | {c4.get('mean_bits', float('nan')):.1f} "
                     f"| {c4.get('msg_fit_256_pct', float('nan')):.2f} | {c4.get('dialog_fit_256_pct', float('nan')):.1f} "
                     f"| {c4.get('dialog_fit_384_pct', float('nan')):.1f} | {both('truncated_pct')} "
                     f"| {both('rejectable_pct')} | {both('dialog_rejectable_pct')} | {both('decoy_tokens_mean')} "
                     f"| {r['minutes']:.0f} |")
    lines += ["", "Rejectable = truncated, non-canonical tokenization, non-normalized, or empty (model-free attacker check).",
              "Dialog rejectable = at least one rejectable turn among the decoy turns.", ""]
    (runs / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
