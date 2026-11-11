"""Evaluation of baseline B1 (outputs of scripts/b1_decoys.py) with the existing pipeline's measures.

What runs unchanged elsewhere (see scripts/run_b1.sh): scripts/eval_fed.py on outputs/b1/decoys.jsonl and
real_b1.jsonl (sources B1 and B1_real next to the original real conversations, --reuse-real). This script adds what
the existing scripts cannot do for B1, reusing their functions rather than copying them:

- real side (A10): B1_real = the B1-normalized plaintext (= correct-key decryption), so casing and spacing are not a
  free distinguisher; FED and lexical numbers are also given against the original real conversations.
- distinguishing: A_stat (S1), A_PPL (S2, gpt2-large), A_DTE (S4, B1's own decoding likelihood, D1) and A_rank
  (S4r, the scheme-aware attacker comparable to S4 of A1-A4/B2, D1), with eval_security.distinguish/advantage_ci.
  Folds are grouped by dialog (StratifiedGroupKFold), because a B1 decoy is derived from its own real dialog.
- key guessing: per dialog, the correct-key decryption and its 99 wrong-key decryptions of the *same* ciphertext
  (a shared pool is not valid for B1: decoys depend on the plaintext through the clear identifier), each scored by the
  fold model that did not see that dialog; S@1, S@10, MRR, ties against the attacker.
- A_KL (S3) with eval_security.divergence, level 0 from the B1 report, lexical measures (lexical_longrange.measures),
  B1 diagnostics (forced keywords, message bytes, length / identifier leakage).
- comparison rows for A1-A4 and B2, recomputed with the same functions from their saved out-of-fold scores
  (scores.csv, kg.csv) and decoys (point estimates identical to their summaries, CIs re-bootstrapped).

    python scripts/eval_b1.py                         # 8 and 10 turns -> outputs/b1/summary.md
    python scripts/eval_b1.py --stub-lm --root outputs/b1/stub_test --turns 8,10   # model-free test of the analysis
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import eval_security as es
from eval_fed import DESIGN
from lexical_longrange import METRICS as LEX_METRICS
from lexical_longrange import bootstrap_diff, measures

FEATURES = {**es.FEATURES, "S4r": ["rank_mean", "logprob_mean"]}
NAMES = {"S1": "A_stat", "S2": "A_PPL", "S4": "A_DTE", "S4r": "A_rank"}
COMPARE_SOURCES = ["A1", "A2", "A3", "A4", "B2"]
# Final runs of the other schemes per length: (scores/kg dir, schemes taken from it); first match wins.
COMPARE_SECURITY = {
    8: [("outputs/temperature/security", ["A2", "A4"]), ("outputs/temperature/security_a1a3", ["A1", "A3"]),
        ("outputs/security", ["B2"])],
    10: [("outputs/temperature/t10/security", COMPARE_SOURCES)],
}
COMPARE_DECOYS = {  # decoy overrides for eval_security.load_sets / level0 (A1-A4 at T*; B2 from the FED run)
    8: {v: f"outputs/temperature/decoys_a/{v}/decoys.jsonl" for v in ("A1", "A2", "A3", "A4")},
    10: {v: f"outputs/temperature/t10/decoys_a/{v}/decoys.jsonl" for v in ("A1", "A2", "A3", "A4")},
}
COMPARE_FED = {8: "outputs/temperature/fed/report.json", 10: "outputs/temperature/t10/fed/report.json"}
COMPARE_LEX = "outputs/temperature/length_analysis/lexical.csv"
B1_DIRS = {8: "", 10: "t10"}


def log(msg, t0):
    print(f"[{(time.perf_counter() - t0) / 60:6.1f} min] {msg}", flush=True)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ---------------------------------------------------------------- features

def candidate_features(d, t, kg, s2, t0):
    """Per dialog and candidate: S1, S2 (cached per dialog in security/cand_features.jsonl), S4, S4r."""
    path = d / "security" / "cand_features.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        text = path.read_text(encoding="utf-8")
        text = text[:text.rfind("\n") + 1]
        done = {r["dialog"]: r for r in map(json.loads, text.splitlines()) if r}
    with open(path, "a", encoding="utf-8") as f:
        for n, r in enumerate(kg):
            if r["dialog"] in done:
                continue
            rows = []
            for c, cand in enumerate(r["candidates"]):
                u = cand["utterances"]
                rows.append({"cand": c, **es.s1(u), "logppl": s2(u), "bits_per_msg": cand["bits_per_msg"],
                             "bits_per_token": cand["bits_per_token"], "rank_mean": cand["rank_mean"],
                             "logprob_mean": cand["logprob_mean"], "context_size": cand["context_size"]})
            rec = {"dialog": r["dialog"], "rows": rows}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[r["dialog"]] = rec
            if (n + 1) % 25 == 0:
                log(f"{t} turns: candidate features {n + 1}/{len(kg)}", t0)
    rows = [{"turns": t, "dialog": r["dialog"], **x} for r in kg for x in done[r["dialog"]]["rows"]]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- attacks

def grouped_oof(df, cols, seed):
    """Out-of-fold P(decoy) for real (cand 0) vs decoy (cand 1), folds grouped by dialog; the fold model of each dialog
    also scores all of that dialog's candidates. Returns (y, p for the 2n rows, P(decoy) per candidate row)."""
    pair = df[df["cand"].isin([0, 1])].sort_values(["dialog", "cand"]).reset_index(drop=True)
    y = (pair["cand"] == 1).to_numpy(int)
    X = pair[cols].to_numpy(float)
    groups = pair["dialog"].to_numpy()
    p = np.full(len(y), np.nan)
    pc = pd.Series(np.nan, index=df.index)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        assert not set(groups[tr]) & set(groups[te])
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
        sel = df["dialog"].isin(set(groups[te]))
        pc[sel] = clf.predict_proba(df.loc[sel, cols].to_numpy(float))[:, 1]
    return y, p, pair, pc


def kg_ranks(df, pc):
    """Rank of the correct key (cand 0) among the candidates of its own ciphertext by P(real); ties count against."""
    ranks = {}
    for did, g in df.assign(pr=1 - pc).groupby("dialog"):
        r0 = g.loc[g["cand"] == 0, "pr"].iloc[0]
        ranks[did] = 1 + int(np.sum(g.loc[g["cand"] != 0, "pr"].to_numpy() >= r0))
    return ranks


def kg_summary(ranks):
    r = np.array(list(ranks.values()))
    return {"s1": float(np.mean(r == 1)), "s10": float(np.mean(r <= 10)), "mrr": float(np.mean(1 / r)), "n": len(r)}


def compare_security(t, seed):
    """Distinguishing and key guessing of A1-A4/B2 from their saved out-of-fold scores, same functions as B1."""
    res = {}
    for d, want in COMPARE_SECURITY[t]:
        sc, kg = ROOT / d / "scores.csv", ROOT / d / "kg.csv"
        if not sc.exists():
            continue
        s = pd.read_csv(sc, dtype={"dialog": str})
        k = pd.read_csv(kg, dtype={"dialog": str})
        for scheme in want:
            if scheme in res:
                continue
            g = s[(s["turns"] == t) & (s["scheme"] == scheme)]
            if g.empty:
                continue
            y = (g["kind"] == "decoy").to_numpy(int)
            res[scheme] = {"source": d}
            for att in es.FEATURES:
                pr = g[att].to_numpy(float)
                r = es.distinguish(y, pr, np.random.default_rng([seed, t, COMPARE_SOURCES.index(scheme), 0]))
                r |= es.advantage_ci(y, pr, np.random.default_rng([seed, t, COMPARE_SOURCES.index(scheme), 1,
                                                                   list(es.FEATURES).index(att)]))
                ranks = k[(k["turns"] == t) & (k["scheme"] == scheme) & (k["attacker"] == att)]["rank"].to_numpy()
                r |= {"s1": float(np.mean(ranks == 1)), "s10": float(np.mean(ranks <= 10)),
                      "mrr": float(np.mean(1 / ranks))}
                res[scheme][att] = r
    return res


# ---------------------------------------------------------------- FED

def fed_tables(t, d, seed):
    """B1 rows from the unchanged eval_fed.py run in <d>/fed (sources real, B1, B1_real)."""
    path = d / "fed" / "scores_conditional.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"dialog": str})
    rng = np.random.default_rng(seed)
    out = {}
    for m in DESIGN:
        x = {s: df.loc[df["source"] == s, m].to_numpy() for s in ("real", "B1_real", "B1")}
        e = {s: float(v.mean()) for s, v in x.items()}
        for a, b in (("B1_real", "real"), ("B1", "real"), ("B1", "B1_real")):
            va, vb = x[a], x[b]
            diffs = (va[rng.integers(0, len(va), (2000, len(va)))].mean(1)
                     - vb[rng.integers(0, len(vb), (2000, len(vb)))].mean(1))
            e[f"{a}-{b}"] = (float(va.mean() - vb.mean()), [float(np.quantile(diffs, .025)),
                                                             float(np.quantile(diffs, .975))])
        out[m] = e
    return {"metrics": out, "n": {s: int((df["source"] == s).sum()) for s in ("real", "B1_real", "B1")}}


def fed_compare(t):
    p = ROOT / COMPARE_FED[t]
    if not p.exists():
        return {}
    sc = json.loads(p.read_text(encoding="utf-8"))["scores"]["conditional"]
    return {s: sc[s] for s in COMPARE_SOURCES if s in sc}


# ---------------------------------------------------------------- main

def fmt(x, ci):
    return f"{x:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def fmtd(x, ci):
    return f"{x:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows pipes default to cp1252
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/b1", help="B1 output root (8 turns here, 10 turns in <root>/t10)")
    p.add_argument("--turns", default="8,10")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default=None)
    p.add_argument("--stub-lm", action="store_true", help="replace gpt2-large in S2 by a character model (tests)")
    p.add_argument("--no-compare", action="store_true", help="B1 rows only")
    a = p.parse_args()
    t0 = time.perf_counter()
    root = ROOT / a.root
    lens = [int(x) for x in a.turns.split(",")]

    if a.stub_lm:
        def s2(u):
            text = " ".join(u)
            return float(np.mean([(ord(c) % 7) / 3 for c in text])) if text else 0.0
        lm_name = "stub (character model)"
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(es.FLUENCY_LM)
        lm = AutoModelForCausalLM.from_pretrained(es.FLUENCY_LM).to(dev).eval()
        s2 = lambda u: es.s2_logppl(lm, tok, u, dev)
        lm_name = es.FLUENCY_LM

    L = ["# Baseline B1 (Firza & Barmawi 2026): evaluation", "",
         "Reimplementation under documented assumptions (docs/b1_assumptions.md, A1-A11 and D1-D8). B1 does not sample",
         "from an LM, so there is no temperature calibration (A11). Real side of every B1 comparison: **B1_real** = the",
         "B1-normalized plaintext (lowercase, A1 tokenization), which equals the correct-key decryption (asserted for",
         "every message, A10). A1-A4 rows: final runs at T* (A1 0.966, A2 0.925, A3 0.941, A4 0.922); B2 at T = 1.",
         "Their rows are recomputed from their saved out-of-fold scores with the same functions: point estimates equal",
         "their summaries, CIs are re-bootstrapped.", ""]
    for t in lens:
        d = root / B1_DIRS[t]
        rep = json.loads((d / "report.json").read_text(encoding="utf-8"))
        real = read_jsonl(d / "real_b1.jsonl")
        dec = read_jsonl(d / "decoys.jsonl")
        kg = read_jsonl(d / "progress.jsonl")[1:]  # line 0: settings
        order = {r["dialog"]: i for i, r in enumerate(real)}
        kg.sort(key=lambda r: order[r["dialog"]])
        for r, x, k in zip(real, dec, kg):
            assert r["dialog"] == x["dialog"] == k["dialog"]
            assert k["candidates"][0]["utterances"] == r["utterances"], "correct-key candidate != B1_real"
            assert k["candidates"][1]["utterances"] == x["utterances"], "decoy != candidate 1"
        n = len(real)
        n_keys = len(kg[0]["candidates"])
        cf = candidate_features(d, t, kg, s2, t0)
        log(f"{t} turns: features of {n} x {n_keys} candidates", t0)

        res, ranks_all, score_rows = {}, [], []
        for j, (att, cols) in enumerate(FEATURES.items()):
            y, pr, pair, pc = grouped_oof(cf, cols, a.seed)
            res[att] = es.distinguish(y, pr, np.random.default_rng([a.seed, t, 9, 0, j]))
            res[att] |= es.advantage_ci(y, pr, np.random.default_rng([a.seed, t, 9, 1, j]))
            ranks = kg_ranks(cf, pc)
            res[att] |= kg_summary(ranks)
            ranks_all += [{"turns": t, "scheme": "B1", "attacker": att, "dialog": k, "rank": v} for k, v in ranks.items()]
            score_rows.append(pair.assign(attacker=att, p_decoy=pr)[["dialog", "cand", "attacker", "p_decoy"]])
        # length-only attacker: wire bytes per message; identical for the decoy and its real dialog by construction
        mb = {r["dialog"]: float(np.mean(r["message_bytes"])) for r in kg}
        cf["msg_bytes"] = cf["dialog"].map(mb)
        y, pr, _, pc = grouped_oof(cf, ["msg_bytes"], a.seed)
        res["len"] = es.distinguish(y, pr, np.random.default_rng([a.seed, t, 9, 0, 99])) | kg_summary(kg_ranks(cf, pc))
        out_sec = d / "security"
        pd.DataFrame(ranks_all).to_csv(out_sec / "kg.csv", index=False)
        pd.concat(score_rows).to_csv(out_sec / "scores.csv", index=False)
        cf.to_csv(out_sec / "cand_features.csv", index=False)
        sets = {"real": [(r["dialog"], r["utterances"]) for r in real], "B1": [(x["dialog"], x["utterances"]) for x in dec]}
        kl = es.divergence(sets["real"], sets["B1"], np.random.default_rng([a.seed, t, 9]))
        dist = []
        for k, v in res.items():
            row = {"turns": t, "scheme": "B1", "attacker": k}
            for kk, vv in v.items():
                if kk.endswith("_ci"):
                    row[kk[:-3] + "_lo"], row[kk[:-3] + "_hi"] = vv
                else:
                    row[kk] = vv
            dist.append(row)
        pd.DataFrame(dist).to_csv(out_sec / "distinguish.csv", index=False)

        comp = {} if a.no_compare else compare_security(t, a.seed)
        comp_kl = {}
        if not a.no_compare:
            try:
                srcs = [s for s in COMPARE_SOURCES if s in comp]
                csets = es.load_sets(t, srcs, None, COMPARE_DECOYS[t])
                for s in srcs:
                    comp_kl[s] = es.divergence(csets["real"], csets[s],
                                               np.random.default_rng([a.seed, t, COMPARE_SOURCES.index(s)]))
                lv = es.level0(t, srcs, COMPARE_DECOYS[t])
            except FileNotFoundError as e:
                print(f"comparison S3 / level 0 skipped: {e}", flush=True)
                lv = {}
        else:
            lv = {}
        lv["B1"] = rep["decoy"][0]["dialog_rejectable_pct"]
        log(f"{t} turns: attacks done", t0)

        # ---------------- summary for this length
        h = sum(1 / i for i in range(1, es.N_CAND + 1)) / es.N_CAND
        rows = [(s, comp[s]) for s in COMPARE_SOURCES if s in comp]
        L += [f"## {t} turns", "", f"Dialogs per class: B1 {n} (B1_real vs B1 decoy = wrong key 1); key guessing: "
              f"{n_keys} decryptions of each ciphertext (1 correct + {n_keys - 1} wrong keys).", "",
              "### Distinguishing", "",
              "B1: logistic regression, 5-fold StratifiedGroupKFold by dialog (seed 42), out-of-fold scores. "
              "A_DTE (S4) for B1 is B1's own decoding likelihood (D1) and is **degenerate**: all candidates of one "
              "ciphertext share every term but log2|context'|. A_rank (S4r) is the comparable scheme-aware attacker "
              "for B1: mean rank and mean log-prob of the decoded general tokens inside their ELECTRA tables, "
              "recomputed from the candidate (D1). For A1-A4/B2, S4 is their DTE likelihood (already scheme-aware).", "",
              "| Source | " + " | ".join(f"{NAMES[x]} ({x}) AUC | {NAMES[x]} accuracy" for x in FEATURES) + " |",
              "|---|" + "---|---|" * len(FEATURES)]
        for s, r in rows:
            L.append(f"| {s} | " + " | ".join(f"{fmt(r[x]['auc'], r[x]['auc_ci'])} | {fmt(r[x]['acc'], r[x]['acc_ci'])}"
                                               if x in r else "– | –" for x in FEATURES) + " |")
        L.append("| **B1** | " + " | ".join(f"{fmt(res[x]['auc'], res[x]['auc_ci'])} | {fmt(res[x]['acc'], res[x]['acc_ci'])}"
                                             for x in FEATURES) + " |")
        L += ["", "### Adversarial advantage", "",
              "Balanced accuracy and advantage = TPR - FPR at threshold 0.5 (= 2 x BA - 1), maximum advantage over "
              "thresholds (Youden, upper bound). 95% bootstrap CIs (1000 resamples). Ideal: 0.5, 0, 0.", "",
              "| Source | " + " | ".join(f"{NAMES[x]} BA | {NAMES[x]} adv. | {NAMES[x]} max adv." for x in FEATURES) + " |",
              "|---|" + "---|---|---|" * len(FEATURES)]
        for s, r in rows + [("**B1**", res)]:
            L.append(f"| {s} | " + " | ".join(" | ".join(fmt(r[x][k], r[x][k + "_ci"]) for k in ("ba", "adv", "adv_max"))
                                               if x in r else "– | – | –" for x in FEATURES) + " |")
        L += ["", "### A_KL (S3) divergence (bits)", "",
              "Unigram D_KL, add-one smoothing, permutation null (1000), noise floor = two random halves of the real "
              "dialogs (eval_security.divergence). B1 against B1_real; A1-A4/B2 against the original real dialogs.", "",
              "| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |",
              "|---|---|---|---|---|---|---|---|"]
        for s, k in [(s, comp_kl[s]) for s in COMPARE_SOURCES if s in comp_kl] + [("**B1**", kl)]:
            L.append(f"| {s} | {k['rd']:.3f} | {k['rd_null95']:.3f} | {k['rd_p']:.4f} | {k['dr']:.3f} | "
                     f"{k['dr_null95']:.3f} | {k['dr_p']:.4f} | {k['floor']:.3f} |")
        L += ["", f"### Key guessing (N = {es.N_CAND})", "",
              "A1-A4/B2: each real dialog + 99 pool decoys (their decoys do not depend on the plaintext). B1: the 100 "
              "decryptions of the dialog's own ciphertext, each scored by the fold model that did not train on that "
              "dialog; ties count against the attacker.", "",
              "| Source | " + " | ".join(f"{NAMES[x]} S@1 | S@10 | MRR" for x in FEATURES) + " |",
              "|---|" + "---|---|---|" * len(FEATURES),
              "| random | " + " | ".join(f"{1 / es.N_CAND:.3f} | {10 / es.N_CAND:.3f} | {h:.3f}" for _ in FEATURES) + " |"]
        for s, r in rows + [("**B1**", res)]:
            L.append(f"| {s} | " + " | ".join(f"{r[x]['s1']:.3f} | {r[x]['s10']:.3f} | {r[x]['mrr']:.3f}"
                                               if x in r else "– | – | –" for x in FEATURES) + " |")
        L += ["", "### Level 0 (model-free): rejectable decoy dialogs (%)", "",
              "B1 flags: not B1-normalized (tokenize/detokenize changes it), empty, [unk]. "
              "A1-A4/B2: truncated, non-canonical, non-normalized, empty.", "",
              "| Source | Rejectable dialogs % |", "|---|---|"]
        L += [f"| {s} | {lv[s]:.1f} |" for s in COMPARE_SOURCES + ["B1"] if s in lv]
        L += ["", "### S4 / S4r inputs (means; B1 real = correct key, decoy = wrong key 1, all = all wrong keys)", "",
              "| Feature | B1_real | B1 decoy | all wrong keys |", "|---|---|---|---|"]
        for c in ("bits_per_msg", "bits_per_token", "rank_mean", "logprob_mean", "context_size"):
            L.append(f"| {c} | {cf.loc[cf['cand'] == 0, c].mean():.3f} | {cf.loc[cf['cand'] == 1, c].mean():.3f} | "
                     f"{cf.loc[cf['cand'] > 0, c].mean():.3f} |")

        # FED
        fed = fed_tables(t, d, a.seed)
        L += ["", "### FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run", ""]
        if fed is None:
            L.append(f"Not available yet: run eval_fed.py into {d / 'fed'} (scripts/run_b1.sh).")
        else:
            fc = fed_compare(t)
            L += [f"n: real {fed['n']['real']}, B1_real {fed['n']['B1_real']}, B1 {fed['n']['B1']}. Cells: mean, "
                  "difference with 95% unpaired bootstrap CI. **B1's FED deltas are computed against B1_real** "
                  "(column B1 − B1_real), the like-for-like comparison (A10); the A/B2 columns are differences to the original real dialogs.", "",
                  "| Quality | real | B1_real (− real) | B1 (− real) | **B1 − B1_real** | "
                  + " | ".join(f"{s} − real" for s in fc) + " |",
                  "|---|---|---|---|---|" + "---|" * len(fc)]
            for m in DESIGN:
                e = fed["metrics"][m]
                L.append(f"| {m} | {e['real']:.3f} | {e['B1_real']:.3f} ({fmtd(*e['B1_real-real'])}) | "
                         f"{e['B1']:.3f} ({fmtd(*e['B1-real'])}) | {fmtd(*e['B1-B1_real'])} | "
                         + " | ".join(fmtd(fc[s]['metrics'][m]['minus_real'], fc[s]['metrics'][m]['minus_real_ci95'])
                                      for s in fc) + " |")

        # lexical
        lex = pd.DataFrame([{"source": s, **measures(u)} for s, sets_ in (("B1_real", real), ("B1", dec))
                            for u in [r["utterances"] for r in sets_]])
        rng = np.random.default_rng(a.seed)
        cmp_lex = pd.DataFrame()
        if not a.no_compare and (ROOT / COMPARE_LEX).exists():
            cl = pd.read_csv(ROOT / COMPARE_LEX)
            cmp_lex = cl[cl["turns"] == t]
        srcs = [s for s in ["real"] + COMPARE_SOURCES if not cmp_lex.empty and s in set(cmp_lex["source"])]
        L += ["", "### Lexical long-range measures (lexical_longrange.measures)", "",
              "real/A1-A4/B2 means from outputs/temperature/length_analysis (T*). B1 − B1_real: unpaired, 95% "
              "bootstrap CI (5000 resamples).", "",
              "| Metric | " + " | ".join(srcs) + (" | " if srcs else "") + "B1_real | B1 | B1 − B1_real |",
              "|---|" + "---|" * (len(srcs) + 3)]
        for m in LEX_METRICS:
            x, b = lex.loc[lex["source"] == "B1", m], lex.loc[lex["source"] == "B1_real", m]
            dd, ci = bootstrap_diff(x, b, rng)
            label = f"{m} (B1 not comparable†)" if m == "lr_any" else m
            L.append(f"| {label} | " + "".join(f"{cmp_lex.loc[cmp_lex['source'] == s, m].mean():.3f} | " for s in srcs)
                     + f"{b.mean():.3f} | {x.mean():.3f} | {fmtd(dd, ci)} |")
        L += ["", "† lr_any for B1 is **not comparable** to the other schemes: inflated by keyword reuse (one context ID "
              "per conversation, A3, so the same keyword set recurs in every turn of a decoy). outputs/b1/lr_any_check.md."]
        lex.to_csv(d / "lexical.csv", index=False)

        # diagnostics
        g = rep["diagnostics"]
        mbs = g["message_bytes"]
        L += ["", "### B1-specific diagnostics", "",
              f"- Forced keywords (A5): {g['forced_keyword_pct_of_tokens']:.1f}% of tokens "
              f"({g['forced_keyword_pct_of_non_keybert_tokens']:.1f}% of non-KeyBERT tokens); "
              f"{g['messages_with_forced_pct']:.1f}% of messages have one; train corpus {g['train_forced_keyword_pct']:.1f}%.",
              f"- Token roles: " + ", ".join(f"{k} {v:.1f}%" for k, v in sorted(g["role_pct"].items())) +
              f"; KeyBERT keywords {g['keybert_keyword_pct']:.1f}%, all keywords {g['keyword_pct_total']:.1f}%.",
              f"- Yes/No messages {g['yes_no_messages_pct']:.1f}%; pronouns {g['pronouns']} ("
              + ", ".join(f"{c} {v:.1f}%" for c, v in sorted(g["pronoun_case_pct"].items()))
              + f"), consistency bit = 1 for {g['pronoun_consistency_1_pct']:.1f}%.",
              f"- Clitics (D6, copied, in the identifier): {g['clitics']} in {g['messages_with_clitic_pct']:.1f}% of "
              f"messages; {g['clitic_hosts']} host positions, {g['clitic_hosts_forced_pct']:.1f}% of them forced to "
              f"keywords. ELECTRA top-K = {rep['config']['k']} (calibrated on validation, D8).",
              f"- Bytes per message on the wire (ciphertext + identifier): mean {mbs['mean']:.1f}, median {mbs['p50']:.0f}, "
              f"p95 {mbs['p95']:.0f}, range {mbs['min']}–{mbs['max']}; ours fixed {mbs['ours_fixed']} "
              f"({mbs['share_above_ours_pct']:.1f}% of B1 messages are longer). Plus {g['context_header_bytes']} bytes "
              "per conversation for the encrypted context ID. Bits per message: "
              f"{8 * mbs['mean']:.0f} (B1) vs {8 * mbs['ours_fixed']} (ours).",
              f"- Length leakage: Spearman(message bytes, real token count) = "
              f"{g['length_leak_spearman_bytes_vs_words']:.3f} (bytes = 16 + 2·tokens + 2·keywords + identifier). "
              f"Length-only attacker (mean bytes per message, real vs its own decoy): AUC "
              f"{fmt(res['len']['auc'], res['len']['auc_ci'])}, key guessing S@1 {res['len']['s1']:.3f} (all 100 "
              "candidates tie, ties count against the attacker) — chance by construction, because every decryption "
              "of a ciphertext has the same structure. The leakage is about "
              "the plaintext, not about telling candidates apart:",
              f"- Identifier leakage (presence + type + consistency of pronouns, keyword code, Yes/No status, length): "
              f"{g['anonymity_set']['unique_in_train_pct']:.1f}% of evaluated messages have an identifier signature that "
              f"no message of the {g['anonymity_set']['train_messages']} train messages has; "
              f"{g['anonymity_set']['le_10_pct']:.1f}% share it with ≤ 10; median anonymity set "
              f"{g['anonymity_set']['median']:.0f}.",
              f"- Public context list C: {g['context_list']['size']} entries from {g['context_list']['train_dialogs']} "
              f"train and {g['context_list']['evaluated_dialogs']} evaluated dialogs; **it contains the evaluated "
              "dialogs' own keyword sets in clear** (D2). Mean real context size "
              f"{g['context_list']['evaluated_context_size_mean']:.1f}.",
              f"- Round trip exact on {g['round_trip_exact_messages']} of {g['messages']} messages.", ""]
        log(f"{t} turns: summary section written", t0)

    k_used = json.loads((root / B1_DIRS[lens[0]] / "report.json").read_text(encoding="utf-8"))["config"]["k"]
    L += ["## Assumptions (docs/b1_assumptions.md)", "",
          "A1 tokenization (lowercase, punctuation split, rule-based detokenization) · A2 KeyBERT all-MiniLM-L6-v2, "
          "unigrams, English stop words, top_n = max(1, round(0.4 × content tokens)) · A3 one context ID per "
          "conversation over a public list C of keyword sets · A4 ELECTRA generator (google/electra-base-generator), "
          f"top-{k_used} (D8: calibrated on validation), left-to-right filling · A5 out-of-table / multi-wordpiece "
          "tokens forced to keywords · A6 Yes/No table (20 words) · A7/D3/D7 pronoun tables per case (subject / "
          "object / possessive), presence + case + consistency bit, pairmap of the previous message's pronoun · A8 "
          "16-bit seeds i + n·r (D4: 32-bit context ID) · A9 Argon2id + AES-256-CTR, no MAC, identifier in clear · "
          "A10 real side = B1-normalized plaintext · A11 no temperature calibration · D1 A_DTE degenerate, A_rank "
          "(S4r) comparable · D2 C contains the evaluated dialogs' keyword sets · D5 seed tables ASCII-only, no bad "
          "words, no apostrophe · D6 clitics copied in the identifier, host tables filtered to valid hosts.",
          f"S2 language model: {lm_name}.", ""]
    (root / "summary.md").write_text("\n".join(L), encoding="utf-8")
    log(f"wrote {root / 'summary.md'}", t0)


if __name__ == "__main__":
    main()
