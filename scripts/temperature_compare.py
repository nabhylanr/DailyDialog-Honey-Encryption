"""A1-A4 at the validation-chosen DTE temperature T* against T = 1, on the 8-turn test set: security, FED, lexical.

T = 1: outputs/security (decoys of outputs/fed_478), outputs/fed_478, outputs/length_analysis/lexical.csv.
T*: outputs/temperature/security (A2, A4) and security_a1a3 (A1, A3), decoys of outputs/temperature/decoys_a, S4 scored
at the same T*; outputs/temperature/fed; outputs/temperature/lexical. All runs share the 478 real test dialogs.

AUC CIs, AUC differences (T* - T = 1) and differences between schemes at T* (A4 - A2, A2 - A1, A4 - A3) come from one
set of 2000 bootstrap draws: the real dialogs are resampled once per draw and paired by dialog id across runs and
schemes, the decoys of each (run, scheme) are resampled independently. Key guessing (S@1, MRR) from each run's kg.csv;
S3 D_KL from each run's summary.md; decoy length is Qwen2.5 tokens per message of the encoded text (" {text}\\n",
terminal token included); rejectable dialogs from the decoy reports. FED: difference to real with the 95% CI of each
run's report.json. Lexical: per-dialog means, T* - T = 1 unpaired with a 95% bootstrap CI (5000 resamples).

    python scripts/temperature_compare.py

Writes outputs/temperature/{comparison.csv, scheme_diffs.csv, summary.md}.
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
from lexical_longrange import bootstrap_diff

OUT = ROOT / "outputs/temperature"
SCHEMES = ("A1", "A2", "A3", "A4")
SELECT = {"A2": OUT / "decoy_select", "A4": OUT / "decoy_select", "A1": OUT / "decoy_select/a1a3",
          "A3": OUT / "decoy_select/a1a3"}
SECURITY = {"T=1": {s: ROOT / "outputs/security" for s in SCHEMES},
            "T*": {"A1": OUT / "security_a1a3", "A2": OUT / "security", "A3": OUT / "security_a1a3",
                   "A4": OUT / "security"}}
FED = {"T=1": ROOT / "outputs/fed_478/report.json", "T*": OUT / "fed/report.json"}
LEXICAL = {"T=1": ROOT / "outputs/length_analysis/lexical.csv", "T*": OUT / "lexical/lexical.csv"}
DECOYS = {s: f"outputs/temperature/decoys_a/{s}/decoys.jsonl" for s in SCHEMES}
ATTACKERS = ("S1", "S2", "S4")
CONTRASTS = (("A4", "A2"), ("A2", "A1"), ("A4", "A3"))
FED_DIMS = ("turn/relevant", "turn/understandable", "turn/correct", "turn/fluent", "dialog/coherent",
            "dialog/error recovery", "dialog/depth", "dialog/diverse")
LEX = (("lr_any", "lr_any"), ("lr_share", "lr_share"), ("adj", "adj"), ("words", "words per message"),
       ("distinct_2", "distinct-2"))
B, SEED = 2000, 42


def tstar():
    """T* per scheme from the decoy-level selection, rounded to 3 decimals; T = 1 when the grid has no crossing."""
    out = {}
    for s, d in SELECT.items():
        t = json.loads((d / "tstar.json").read_text(encoding="utf-8"))["bits_per_token"][s]
        out[s] = 1.0 if t is None else round(t, 3)
    return {s: out[s] for s in SCHEMES}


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


def security():
    """comparison rows per (scheme, attacker) and scheme-difference rows per (contrast, attacker)."""
    rng = np.random.default_rng(SEED)
    real, dec, kg = {}, {}, {}
    real_ids = None
    for k, dirs in SECURITY.items():
        for s, d in dirs.items():
            g = pd.read_csv(d / "scores.csv", dtype={"dialog": str})
            g = g[(g["turns"] == 8) & (g["scheme"] == s)]
            if real_ids is None:
                real_ids = g.loc[g["kind"] == "real", "dialog"].to_numpy()
            assert set(real_ids) == set(g.loc[g["kind"] == "real", "dialog"])
            real[k, s] = g[g["kind"] == "real"].set_index("dialog").loc[real_ids]
            dec[k, s] = g[g["kind"] == "decoy"]
            q = pd.read_csv(d / "kg.csv", dtype={"dialog": str})
            kg[k, s] = q[(q["turns"] == 8) & (q["scheme"] == s)]
    cells = list(real)
    n = len(real_ids)
    draws = [(rng.integers(0, n, n), {c: rng.integers(0, len(dec[c]), len(dec[c])) for c in cells}) for _ in range(B)]

    def auc(c, att, ir=None, idd=None):
        pr, pd_ = real[c][att].to_numpy(), dec[c][att].to_numpy()
        if ir is not None:
            pr, pd_ = pr[ir], pd_[idd]
        return roc_auc_score(np.r_[np.zeros(len(pr)), np.ones(len(pd_))], np.r_[pr, pd_])

    point = {(c, att): auc(c, att) for c in cells for att in ATTACKERS}
    boot = {(c, att): np.array([auc(c, att, ir, idd[c]) for ir, idd in draws]) for c in cells for att in ATTACKERS}
    q = lambda x: (float(np.quantile(x, .025)), float(np.quantile(x, .975)))
    rows, diffs = [], []
    for s in SCHEMES:
        for att in ATTACKERS:
            row = {"scheme": s, "attacker": att}
            for k in SECURITY:
                r = kg[k, s][kg[k, s]["attacker"] == att]["rank"]
                lo, hi = q(boot[(k, s), att])
                row |= {f"auc_{k}": point[(k, s), att], f"auc_{k}_lo": lo, f"auc_{k}_hi": hi,
                        f"s1_{k}": float(np.mean(r == 1)), f"mrr_{k}": float(np.mean(1 / r))}
            lo, hi = q(boot[("T*", s), att] - boot[("T=1", s), att])
            row |= {"auc_diff": point[("T*", s), att] - point[("T=1", s), att], "auc_diff_lo": lo, "auc_diff_hi": hi}
            rows.append(row)
    for x, y in CONTRASTS:
        for att in ATTACKERS:
            lo, hi = q(boot[("T*", x), att] - boot[("T*", y), att])
            diffs.append({"contrast": f"{x} - {y}", "attacker": att,
                          "auc_diff": point[("T*", x), att] - point[("T*", y), att], "lo": lo, "hi": hi})
    return pd.DataFrame(rows), pd.DataFrame(diffs)


def main():
    ts = tstar()
    cmp, sdiff = security()
    cmp.to_csv(OUT / "comparison.csv", index=False)
    sdiff.to_csv(OUT / "scheme_diffs.csv", index=False)
    kl = {k: {s: kl_rows(d / "summary.md")[s] for s, d in dirs.items()} for k, dirs in SECURITY.items()}
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    ntok = lambda dialogs: float(np.mean([len(tok.encode(message_text(u))) for _, d in dialogs for u in d]))
    sets = {"T=1": load_sets(8, list(SCHEMES), None), "T*": load_sets(8, list(SCHEMES), None, DECOYS)}
    lv = {"T=1": level0(8, list(SCHEMES)), "T*": level0(8, list(SCHEMES), DECOYS)}
    real_len = ntok(sets["T=1"]["real"])
    fed = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in FED.items()}
    lex = {k: pd.read_csv(p, dtype={"dialog": str}) for k, p in LEXICAL.items()}
    lex = {k: d[d["turns"] == 8] for k, d in lex.items()}

    grid = pd.read_csv(OUT / "select/grid.csv")
    gt = json.loads((OUT / "select/tstar.json").read_text(encoding="utf-8"))
    sel = pd.concat([pd.read_csv(d / "select.csv") for d in dict.fromkeys(SELECT.values())])
    st = {s: json.loads((SELECT[s] / "tstar.json").read_text(encoding="utf-8")) for s in SCHEMES}
    f3 = lambda x: f"{x:.3f}"
    ci = lambda row, k: f"{row[k]:.3f} [{row[k + '_lo']:.3f}, {row[k + '_hi']:.3f}]"
    sci = lambda d, lo, hi: f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
    L = ["# DTE temperature calibration", "",
         "T is applied as logits / T before the DTE mask and quantization (src/dte.py), in encode and decode alike.",
         "T is chosen on validation only; the test set is used only for the comparisons below.", "",
         "## Implementation checks (validation, 30 dialogs)", "",
         "- T = 0.8, A1 and A4: exact recovery 100% (212 messages each), fresh-process decode identical.",
         "- T = 1.0: bits.csv, recovery.csv (except latency columns) and decoys identical to the run without temperature.",
         "",
         "## Token-level criterion (validation, teacher-forced): entropy of q_T = NLL of the real token", "",
         "| Variant | T = 1 NLL | T = 1 entropy | T* |", "|---|---|---|---|"]
    for v in SCHEMES:
        x = grid[(grid["variant"] == v) & (grid["temperature"] == 1.0)].iloc[0]
        L.append(f"| {v} | {x['nll_per_token']:.4f} | {x['entropy_per_token']:.4f} | "
                 + ("no crossing in [0.60, 1.00]" if gt[v] is None else f"{gt[v]:.4f}") + " |")
    L += ["", "Full grid: select/grid.csv.", "",
          "## Decoy-level criterion (validation): T* used for the test", "",
          "**T\\* is chosen on validation with the DTE bits/token criterion:** pooled bits/token of 200 wrong-key decoys "
          "(8 turns, seed 2042, same seeds at every T; A2/A4 in one run, A1/A3 in another) under the DTE at T equals "
          "that of the 490 validation dialogs with >= 8 turns cut to 8, linear interpolation between grid points; "
          "without a crossing in the grid, T = 1 (no extrapolation). The crossing of gpt2-large log-PPL (decoy = real) "
          "is recorded as a check only.", "",
          "| Variant | T | Real bits/token | Decoy bits/token | Real log-PPL | Decoy log-PPL |", "|---|---|---|---|---|---|"]
    for x in sel.sort_values(["variant", "temperature"], ascending=[True, False]).itertuples():
        L.append(f"| {x.variant} | {x.temperature:.1f} | {x.real_bits_per_token:.4f} | {x.decoy_bits_per_token:.4f} | "
                 f"{x.real_logppl:.4f} | {x.decoy_logppl:.4f} |")
    L += ["", "| Variant | T* crossing (bits/token) | log-PPL crossing (check) | T used for the test |", "|---|---|---|---|"]
    for s in SCHEMES:
        b, c = st[s]["bits_per_token"][s], st[s]["logppl_check"][s]
        L.append(f"| {s} | {'none in grid' if b is None else f'{b:.4f}'} | {'none in grid' if c is None else f'{c:.4f}'} "
                 f"| {ts[s]} |")
    L += ["", "Within-message and per-turn bits/token of real vs decoy at T = 1 (test, A1 and A4): diag/by_position.csv, "
          "diag/by_turn.csv.", "",
          "## Test, 8 turns: T* vs T = 1", "",
          "478 real test dialogs (the FED set) and 478 decoys per source. T = 1: decoys of outputs/fed_478. T*: decoys "
          "of outputs/temperature/decoys_a (seed 42, 1024-bit seed, other settings as outputs/fed_478), S4 scored at "
          "the same T*. T* used: " + ", ".join(f"{s} {ts[s]}" for s in SCHEMES) + ". AUC 95% CIs and all AUC "
          "differences: one set of 2000 bootstrap draws, real dialogs paired across runs and schemes, decoys resampled "
          "independently.", "",
          "### Distinguishing AUC", "",
          "| Source | Attacker | T = 1 | T* | T* - (T = 1) |", "|---|---|---|---|---|"]
    for x in cmp.to_dict("records"):
        L.append(f"| {x['scheme']} | {x['attacker']} | {ci(x, 'auc_T=1')} | {ci(x, 'auc_T*')} | "
                 f"{sci(x['auc_diff'], x['auc_diff_lo'], x['auc_diff_hi'])} |")
    L += ["", "### AUC differences between schemes at T*", "",
          "| Contrast | " + " | ".join(ATTACKERS) + " |", "|---|" + "---|" * len(ATTACKERS)]
    for c, g in sdiff.groupby("contrast", sort=False):
        g = g.set_index("attacker")
        L.append(f"| {c} | " + " | ".join(sci(g.loc[a, 'auc_diff'], g.loc[a, 'lo'], g.loc[a, 'hi']) for a in ATTACKERS) + " |")
    L += ["", "### Key guessing (N = 100; random S@1 = 0.010, MRR = 0.052)", "",
          "| Source | Attacker | S@1 T = 1 | S@1 T* | MRR T = 1 | MRR T* |", "|---|---|---|---|---|---|"]
    for x in cmp.to_dict("records"):
        L.append(f"| {x['scheme']} | {x['attacker']} | {f3(x['s1_T=1'])} | {f3(x['s1_T*'])} | {f3(x['mrr_T=1'])} | "
                 f"{f3(x['mrr_T*'])} |")
    L += ["", "### S3 divergence (bits; corpus-level, against a 1000-permutation null)", "",
          "| Source | T | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in SCHEMES:
        for k in SECURITY:
            v = kl[k][s]
            L.append(f"| {s} | {k} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.4f} | {v[3]:.3f} | {v[4]:.3f} | {v[5]:.4f} | {v[6]:.3f} |")
    L += ["", "### Decoy length and level 0", "",
          f"Real test messages: {real_len:.2f} tokens per message.", "",
          "| Source | T | Decoy tokens/message | Rejectable dialogs % |", "|---|---|---|---|"]
    for s in SCHEMES:
        for k in SECURITY:
            L.append(f"| {s} | {k} | {ntok(sets[k][s]):.2f} | {lv[k][s]:.1f} |")

    cond = {k: r["scores"]["conditional"] for k, r in fed.items()}
    L += ["", "### FED (DialoGPT-large, conditional): decoy - real, 95% bootstrap CI", "",
          "T = 1: outputs/fed_478. T*: outputs/temperature/fed (real scores reused from outputs/fed_478/progress.jsonl, "
          "B2 = the same outputs/fed_478 decoys). Real means: "
          + ", ".join(f"{m} {cond['T*']['real']['metrics'][m]['mean']:.3f}" for m in FED_DIMS) + ".", "",
          "| Quality | " + " | ".join(f"{s} T = 1 | {s} T*" for s in SCHEMES) + " | B2 (T* run) |",
          "|---|" + "---|---|" * len(SCHEMES) + "---|"]
    for m in FED_DIMS:
        cell = lambda k, s: (lambda e: sci(e["minus_real"], *e["minus_real_ci95"]))(cond[k][s]["metrics"][m])
        L.append(f"| {m} | " + " | ".join(f"{cell('T=1', s)} | {cell('T*', s)}" for s in SCHEMES)
                 + f" | {cell('T*', 'B2')} |")
    L += ["", "Contexts cut to fit 1024 tokens (T* run): "
          + ", ".join(f"{s} {v:.2f}%" for s, v in fed["T*"]["truncated_contexts_pct"].items()) + ".", ""]

    rng = np.random.default_rng(SEED)
    L += ["### Lexical long-range measures (scripts/lexical_longrange.py): mean per dialog", "",
          "T* - (T = 1): unpaired, 95% bootstrap CI (5000 resamples).", "",
          "| Measure | Source | real | T = 1 | T* | T* - (T = 1) |", "|---|---|---|---|---|---|"]
    for col, name in LEX:
        r = lex["T*"].loc[lex["T*"]["source"] == "real", col].mean()
        for s in SCHEMES:
            x, y = (lex[k].loc[lex[k]["source"] == s, col] for k in ("T*", "T=1"))
            d, c = bootstrap_diff(x, y, rng)
            L.append(f"| {name} | {s} | {r:.3f} | {y.mean():.3f} | {x.mean():.3f} | {sci(d, *c)} |")
    L += ["", "## Next steps", "", "- 10-turn analysis at T*.", ""]
    (OUT / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {OUT / 'summary.md'}")


if __name__ == "__main__":
    main()
