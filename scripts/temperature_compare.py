"""Security of A2 and A4 at the validation-chosen DTE temperature T* against T = 1, on the 8-turn test set.

T = 1: outputs/security (decoys of outputs/fed_478). T*: outputs/temperature/security (decoys of
outputs/temperature/decoys_a, S4 scored at the same T*). Both runs share the 478 real test dialogs.

AUC CIs and the AUC difference (T* - T = 1) come from 2000 bootstrap resamples: the real dialogs are resampled once per
draw and paired across the two runs by dialog id, the decoys of each run are resampled independently. Key guessing
(S@1, MRR) from each run's kg.csv; S3 D_KL from each run's summary.md; decoy length is Qwen2.5 tokens per message of
the encoded text (" {text}\\n", terminal token included); rejectable dialogs from the decoy reports.

    python scripts/temperature_compare.py

Writes outputs/temperature/{comparison.csv, summary.md}.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from dailydialog import message_text
from eval_security import level0, load_sets

OUT = ROOT / "outputs/temperature"
TSTAR = {"A2": 0.925, "A4": 0.922}
RUNS = {"T=1": ROOT / "outputs/security", "T*": OUT / "security"}
DECOYS = {s: f"outputs/temperature/decoys_a/{s}/decoys.jsonl" for s in TSTAR}
ATTACKERS = ("S1", "S2", "S4")
B, SEED = 2000, 42


def kl_rows(path, turns=8):
    """{source: (KL(real||decoy), null95, p, KL(decoy||real), null95, p, floor)} from a summary.md."""
    text = path.read_text(encoding="utf-8").split(f"## {turns} turns")[1].split("\n## ")[0]
    sec = text.split("### S3 divergence")[1].split("###")[0]
    out = {}
    for line in sec.splitlines():
        m = re.match(r"\| (\w+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", line)
        if m:
            out[m.group(1)] = tuple(float(x) for x in m.groups()[1:])
    return out


def main():
    rng = np.random.default_rng(SEED)
    scores = {k: pd.read_csv(p / "scores.csv", dtype={"dialog": str}) for k, p in RUNS.items()}
    kg = {k: pd.read_csv(p / "kg.csv", dtype={"dialog": str}) for k, p in RUNS.items()}
    kl = {k: kl_rows(p / "summary.md") for k, p in RUNS.items()}
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    ntok = lambda dialogs: float(np.mean([len(tok.encode(message_text(u))) for _, d in dialogs for u in d]))
    sets = {"T=1": load_sets(8, list(TSTAR), None), "T*": load_sets(8, list(TSTAR), None, DECOYS)}
    lv = {"T=1": level0(8, list(TSTAR)), "T*": level0(8, list(TSTAR), DECOYS)}
    real_len = ntok(sets["T=1"]["real"])

    rows = []
    for s in TSTAR:
        g = {k: d[(d["turns"] == 8) & (d["scheme"] == s)] for k, d in scores.items()}
        real_ids = g["T=1"].loc[g["T=1"]["kind"] == "real", "dialog"].to_numpy()
        assert set(real_ids) == set(g["T*"].loc[g["T*"]["kind"] == "real", "dialog"])
        r = {k: x[x["kind"] == "real"].set_index("dialog").loc[real_ids] for k, x in g.items()}
        dec = {k: x[x["kind"] == "decoy"] for k, x in g.items()}
        n, nd = len(real_ids), {k: len(v) for k, v in dec.items()}
        draws = [(rng.integers(0, n, n), {k: rng.integers(0, m, m) for k, m in nd.items()}) for _ in range(B)]
        for att in ATTACKERS:
            def auc(k, ir=None, idd=None):
                pr = r[k][att].to_numpy() if ir is None else r[k][att].to_numpy()[ir]
                pd_ = dec[k][att].to_numpy() if idd is None else dec[k][att].to_numpy()[idd]
                return roc_auc_score(np.r_[np.zeros(len(pr)), np.ones(len(pd_))], np.r_[pr, pd_])
            point = {k: auc(k) for k in RUNS}
            boot = np.array([[auc(k, ir, idd[k]) for k in RUNS] for ir, idd in draws])
            row = {"scheme": s, "attacker": att}
            for j, k in enumerate(RUNS):
                q = kg[k][(kg[k]["turns"] == 8) & (kg[k]["scheme"] == s) & (kg[k]["attacker"] == att)]["rank"]
                row |= {f"auc_{k}": point[k], f"auc_{k}_lo": np.quantile(boot[:, j], .025),
                        f"auc_{k}_hi": np.quantile(boot[:, j], .975),
                        f"s1_{k}": float(np.mean(q == 1)), f"mrr_{k}": float(np.mean(1 / q))}
            d = boot[:, 1] - boot[:, 0]
            row |= {"auc_diff": point["T*"] - point["T=1"], "auc_diff_lo": np.quantile(d, .025),
                    "auc_diff_hi": np.quantile(d, .975)}
            rows.append(row)
    cmp = pd.DataFrame(rows)
    cmp.to_csv(OUT / "comparison.csv", index=False)

    grid = pd.read_csv(OUT / "select/grid.csv")
    gt = json.loads((OUT / "select/tstar.json").read_text(encoding="utf-8"))
    sel = pd.read_csv(OUT / "decoy_select/select.csv")
    st = json.loads((OUT / "decoy_select/tstar.json").read_text(encoding="utf-8"))
    f3 = lambda x: f"{x:.3f}"
    ci = lambda row, k: f"{row[k]:.3f} [{row[k + '_lo']:.3f}, {row[k + '_hi']:.3f}]"
    L = ["# DTE temperature calibration", "",
         "T is applied as logits / T before the DTE mask and quantization (src/dte.py), in encode and decode alike.",
         "T is chosen on validation only; the test set is used only for the comparison below. A1 and A3 stay at T = 1.",
         "",
         "## Implementation checks (validation, 30 dialogs)", "",
         "- T = 0.8, A1 and A4: exact recovery 100% (212 messages each), fresh-process decode identical.",
         "- T = 1.0: bits.csv, recovery.csv (except latency columns) and decoys identical to the run without temperature.",
         "",
         "## Token-level criterion (validation, teacher-forced): entropy of q_T = NLL of the real token", "",
         "| Variant | T = 1 NLL | T = 1 entropy | T* |", "|---|---|---|---|"]
    for v in ("A1", "A2", "A3", "A4"):
        x = grid[(grid["variant"] == v) & (grid["temperature"] == 1.0)].iloc[0]
        L.append(f"| {v} | {x['nll_per_token']:.4f} | {x['entropy_per_token']:.4f} | "
                 + ("no crossing in [0.60, 1.00]" if gt[v] is None else f"{gt[v]:.4f}") + " |")
    L += ["", "Full grid: select/grid.csv.", "",
          "## Decoy-level criterion (validation): T* used for the test", "",
          "**T\\* is chosen on validation with the DTE bits/token criterion:** pooled bits/token of 200 wrong-key decoys "
          "(8 turns, seed 2042, same seeds at every T) under the DTE at T equals that of the 490 validation dialogs with "
          ">= 8 turns cut to 8, linear interpolation between grid points. The crossing of gpt2-large log-PPL (decoy = "
          "real) is recorded as a check only.", "",
          "| Variant | T | Real bits/token | Decoy bits/token | Real log-PPL | Decoy log-PPL |", "|---|---|---|---|---|---|"]
    for x in sel.sort_values(["variant", "temperature"], ascending=[True, False]).itertuples():
        L.append(f"| {x.variant} | {x.temperature:.1f} | {x.real_bits_per_token:.4f} | {x.decoy_bits_per_token:.4f} | "
                 f"{x.real_logppl:.4f} | {x.decoy_logppl:.4f} |")
    L += ["", "| Variant | T* (bits/token, used) | log-PPL crossing (check) |", "|---|---|---|"]
    L += [f"| {v} | {st['bits_per_token'][v]:.4f} | {st['logppl_check'][v]:.4f} |" for v in TSTAR]
    L += ["", "Rounded for the test run: " + ", ".join(f"{v} T* = {t}" for v, t in TSTAR.items()) + ".", "",
          "Within-message and per-turn bits/token of real vs decoy at T = 1 (test, A1 and A4): diag/by_position.csv, "
          "diag/by_turn.csv.", "",
          "## Test, 8 turns: T* vs T = 1", "",
          "478 real test dialogs (the FED set) and 478 decoys per source. T = 1: outputs/security, decoys of "
          "outputs/fed_478. T*: outputs/temperature/security, decoys of outputs/temperature/decoys_a (seed 42, 1024-bit "
          "seed, other settings as outputs/fed_478), S4 scored at the same T*. AUC 95% CIs and the difference: 2000 "
          "bootstrap resamples, real dialogs paired across the two runs, decoys resampled independently.", "",
          "### Distinguishing AUC", "",
          "| Source | Attacker | T = 1 | T* | T* - (T = 1) |", "|---|---|---|---|---|"]
    for x in cmp.to_dict("records"):
        L.append(f"| {x['scheme']} | {x['attacker']} | {ci(x, 'auc_T=1')} | {ci(x, 'auc_T*')} | {ci(x, 'auc_diff')} |")
    L += ["", "### Key guessing (N = 100; random S@1 = 0.010, MRR = 0.052)", "",
          "| Source | Attacker | S@1 T = 1 | S@1 T* | MRR T = 1 | MRR T* |", "|---|---|---|---|---|---|"]
    for x in cmp.to_dict("records"):
        L.append(f"| {x['scheme']} | {x['attacker']} | {f3(x['s1_T=1'])} | {f3(x['s1_T*'])} | {f3(x['mrr_T=1'])} | "
                 f"{f3(x['mrr_T*'])} |")
    L += ["", "### S3 divergence (bits; corpus-level, against a 1000-permutation null)", "",
          "| Source | T | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in TSTAR:
        for k in RUNS:
            v = kl[k][s]
            L.append(f"| {s} | {k} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.4f} | {v[3]:.3f} | {v[4]:.3f} | {v[5]:.4f} | {v[6]:.3f} |")
    L += ["", "### Decoy length and level 0", "",
          f"Real test messages: {real_len:.2f} tokens per message.", "",
          "| Source | T | Decoy tokens/message | Rejectable dialogs % |", "|---|---|---|---|"]
    for s in TSTAR:
        for k in RUNS:
            L.append(f"| {s} | {k} | {ntok(sets[k][s]):.2f} | {lv[k][s]:.1f} |")
    L += ["", "## Next steps", "",
          "- FED of the T* decoys (A2, A4).", "- 10-turn analysis at T*.",
          "- Decoy-level criterion for A1 and A3.", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
