"""outputs/b2_subset/summary.md from the b2sub_* outputs.

    python scripts/b2sub_report.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import b2sub_common as C  # noqa: E402
import eval_security as es  # noqa: E402

O = C.OUT
FIX_SEC = ROOT / "outputs/b2_fix/security"
FIX_C19 = ROOT / "outputs/b2_fix/cord19/eval"
ATT = {"S1": "A_stat", "S2": "A_PPL", "S4": "A_DTE"}
CHANCE = {"auc": 0.5, "adv": 0.0, "s1": 0.01}
FED_PAPER = ["turn/relevant", "turn/understandable", "turn/correct", "turn/fluent", "dialog/coherent",
             "dialog/error recovery", "dialog/depth", "dialog/diverse"]
B = 1000


def flag(lo, hi, chance):
    f = []
    if hi - lo > 0.20:
        f.append("wide")
    if lo <= chance <= hi:
        f.append("contains chance")
    return "**" + ", ".join(f) + "**" if f else ""


def ci(x, lo, hi):
    return f"{x:.3f} [{lo:.3f}, {hi:.3f}]"


def s1_ci(ranks, seed=C.SEED):
    """Bootstrap 95% CI of S@1 over the ranked genuine items (added for the CI flag rule; not in the original runs)."""
    r = np.asarray(ranks) == 1
    rng = np.random.default_rng(seed)
    v = [r[rng.integers(0, len(r), len(r))].mean() for _ in range(B)]
    return float(np.quantile(v, .025)), float(np.quantile(v, .975))


def md_table(path, heading_contains, row, nth=0):
    """Cells of `row` in the nth table under a heading containing `heading_contains`."""
    lines = path.read_text(encoding="utf-8").splitlines()
    hits = [i for i, l in enumerate(lines) if l.startswith("#") and heading_contains in l]
    i = hits[nth]
    while not lines[i].startswith("|"):
        i += 1
    head = [c.strip() for c in lines[i].strip("|").split("|")]
    for l in lines[i + 2:]:
        if not l.startswith("|"):
            break
        c = [x.strip() for x in l.strip("|").split("|")]
        if c[0] == row:
            return dict(zip(head, c))
    raise KeyError(row)


def kl_dd(summary, turns, row="B2"):
    """S3 table of an eval_security summary for one length: (rd, rd_null95, rd_p, dr, dr_null95, dr_p, floor)."""
    lines = summary.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"## {turns} turns")
    i = next(j for j in range(start, len(lines)) if lines[j].startswith("### S3 divergence"))
    while not lines[i].startswith("|"):
        i += 1
    for l in lines[i + 2:]:
        c = [x.strip() for x in l.strip("|").split("|")]
        if c[0] == row:
            return [float(x) for x in c[1:8]]
    raise KeyError(row)


def main():
    L = ["# B2 on the genuine conversations B2 can encrypt (encryptable subset)", ""]
    sub = {s: C.subset_ids(s) for s in ("dd8", "dd10", "seq8", "single")}
    L += ["## Subset, balance, provenance", "",
          "- Encryptable subset = genuine items whose every B2 message is `encrypted_ok` in "
          "outputs/genuine_check/genuine_flags.csv: DailyDialog 8 turns " f"{len(sub['dd8'])}/478, 10 turns {len(sub['dd10'])}/322, "
          f"CORD-19 sequence {len(sub['seq8'])}/478, single {len(sub['single'])}/1000.",
          "- **Primary** (used by the paper): subset genuine + the B2 decoys at the same index positions (decoy k pairs with "
          "the genuine item at position k of the stored real order; deterministic). **Sensitivity**: subset genuine + all "
          "saved B2 decoys.",
          "- Distinguishing, A_KL: eval_security.main() / cord19_eval.main() rerun unchanged on the stored feature caches with "
          "only the B2 rows restricted (scripts/b2sub_security.py, scripts/b2sub_cord19.py); all sources in the original "
          "order, seed 42. FED: eval_fed.summarize() on the stored per-dialogue scores, default_rng(42) (scripts/b2sub_fed.py).",
          "- Key guessing (main): sensitivity fit (subset genuine vs all decoys), each subset genuine item ranked against "
          "its original 99-decoy pool (eval_security.key_guessing with seed 42 + original index). Extra row: the primary "
          "run's built-in key guessing (pool = subset decoys, seed 42 + subset index).",
          "- **Caveat (10 turns, CORD-19 sequence):** the bootstrap generator of distinguish() is shared across sources and "
          "draws n values per resample, so B2's smaller n shifts the draws of everything computed after B2 at 8 turns "
          "(B2's own CIs at 10 turns; the A rows' CIs at 10 turns). In cord19_eval the single setting runs first, so the "
          "CIs of the sequence setting are shifted the same way. Point estimates are unaffected. advantage_ci, divergence "
          "and FED use their own generators per source.",
          "- CI flag: **wide** = upper − lower > 0.20; **contains chance** = CI contains AUC 0.5, Adv 0 or S@1 0.01. "
          "Flags only; no value dropped or altered. S@1 has no CI in the original runs: a bootstrap CI over the ranked "
          "genuine items (1000 resamples, default_rng(42)) is added here for the flag rule only, for old and new.",
          "- Adv and balanced accuracy use the fixed threshold 0.5 on the out-of-fold P(decoy), as in the original. In the "
          "sensitivity runs the classes are unbalanced (DailyDialog 351/478 and 230/322, CORD-19 55/478 and 699/1000 genuine/decoy); "
          "the original runs and the primary runs are balanced.",
          "- Inputs: outputs/b2_fix/security/{features.csv, distinguish.csv, kg.csv, summary.md}; "
          "outputs/b2_fix/fed{8,10}/{scores_conditional.csv, report.json}; outputs/b2_fix/cord19/eval/{features.csv, "
          "distinguish.csv, divergence.csv, kg.csv, part1.csv}; outputs/b2_fix/decoys/{dd8, dd10, cord19_seq/B2, "
          "cord19_single/B2}/decoys.jsonl; data/processed/{dialogs_test.jsonl, cord19/}; outputs/genuine_check/genuine_flags.csv.", ""]

    # ---------------- reproduction checks
    L += ["## Reproduction checks (A1–A4 rows of the reruns vs B2-fix)", ""]
    old_d = pd.read_csv(FIX_SEC / "distinguish.csv")
    point = ["auc", "acc", "ba", "adv", "adv_max", "s1", "s10", "mrr"]
    cis = [c for c in old_d.columns if c.endswith("_lo") or c.endswith("_hi")]
    L += ["| run | rows | max abs diff, point estimates (8 and 10 turns) | max abs diff, CIs at 8 turns | max abs diff, CIs at 10 turns (shifted stream) | A_KL rows max abs diff |",
          "|---|---|---|---|---|---|"]
    for mode in ("primary", "sensitivity"):
        new_d = pd.read_csv(O / "security" / mode / "distinguish.csv")
        m = old_d[old_d["scheme"] != "B2"].merge(new_d, on=["turns", "scheme", "attacker"], suffixes=("_o", "_n"))
        dp = max(float((m[c + "_o"] - m[c + "_n"]).abs().max()) for c in point)
        d8 = max(float((m.loc[m.turns == 8, c + "_o"] - m.loc[m.turns == 8, c + "_n"]).abs().max()) for c in cis)
        d10 = max(float((m.loc[m.turns == 10, c + "_o"] - m.loc[m.turns == 10, c + "_n"]).abs().max()) for c in cis)
        dk = max(abs(a - b) for t in (8, 10) for s in ("A1", "A2", "A3", "A4")
                 for a, b in zip(kl_dd(FIX_SEC / "summary.md", t, s), kl_dd(O / "security" / mode / "summary.md", t, s)))
        L.append(f"| DailyDialog security, {mode} | {len(m)} | {dp:.3g} | {d8:.3g} | {d10:.3g} | {dk:.3g} (3-decimal summary) |")
    old_c = pd.read_csv(FIX_C19 / "distinguish.csv")
    old_v = pd.read_csv(FIX_C19 / "divergence.csv")
    for mode in ("primary", "sensitivity"):
        new_c = pd.read_csv(O / "cord19" / mode / "eval" / "distinguish.csv")
        m = old_c[~old_c["scheme"].str.startswith("B2")].merge(new_c, on=["setting", "scheme", "attacker"], suffixes=("_o", "_n"))
        dp = max(float((m[c + "_o"] - m[c + "_n"]).abs().max()) for c in point)
        ds = max(float((m.loc[m.setting == "single", c + "_o"] - m.loc[m.setting == "single", c + "_n"]).abs().max()) for c in cis)
        dq = max(float((m.loc[m.setting == "sequence", c + "_o"] - m.loc[m.setting == "sequence", c + "_n"]).abs().max()) for c in cis)
        nv = pd.read_csv(O / "cord19" / mode / "eval" / "divergence.csv")
        mv = old_v[~old_v["scheme"].str.startswith("B2")].merge(nv, on=["setting", "scheme"], suffixes=("_o", "_n"))
        dk = max(float((mv[c + "_o"] - mv[c + "_n"]).abs().max()) for c in ("rd", "dr", "rd_null95", "rd_p", "dr_null95", "dr_p", "floor"))
        L.append(f"| CORD-19, {mode} | {len(m)} | {dp:.3g} | single: {ds:.3g} | sequence: {dq:.3g} (shifted stream) | {dk:.3g} |")
    fed = json.loads((O / "fed" / "fed.json").read_text(encoding="utf-8"))
    p1 = pd.read_csv(O / "cord19_ppl" / "part1_genuine.csv", index_col="set")
    old_p1 = pd.read_csv(FIX_C19 / "part1.csv", index_col="source")
    cols = ["dkl_ref_bits", "dkl_rev_bits", "medium_ppl_median", "large_ppl_median", "medium_ppl_mean", "large_ppl_mean"]
    dpp = max(abs(float(p1.loc["seq_all", c]) - float(old_p1.loc["real", c])) for c in cols)
    L += ["", f"- FED: the stored B2 rows reproduce from the stored per-dialogue scores with max abs diff "
          f"{fed['8']['reproduces_stored']:.2g} (8 turns), {fed['10']['reproduces_stored']:.2g} (10 turns) (CSV float rounding).",
          f"- CORD-19 genuine perplexity / D_KL recomputed on all 3,824 sequence messages vs the stored part1 real row: max abs diff {dpp:.3g}.", ""]

    # ---------------- item 1 + 2 + 3: DailyDialog
    kg_old = pd.read_csv(FIX_SEC / "kg.csv")
    sens_sc = pd.read_csv(O / "security" / "sensitivity" / "scores.csv", dtype={"dialog": str})
    for t in (8, 10):
        setting = f"dd{t}"
        K = json.loads((O / "security" / "sensitivity" / "subset.json").read_text())[str(t)]["positions"]
        rows = {mode: pd.read_csv(O / "security" / mode / "distinguish.csv").query("turns == @t and scheme == 'B2'").set_index("attacker")
                for mode in ("primary", "sensitivity")}
        o = old_d.query("turns == @t and scheme == 'B2'").set_index("attacker")
        n_all = 478 if t == 8 else 322
        n = len(sub[setting])
        L += [f"## DailyDialog {t} turns", "", f"### 1. Distinguishing (B2): ROC-AUC and Adv with 95% CI", "",
              f"n (genuine / decoy): old {n_all} / {n_all}; primary {n} / {n}; sensitivity {n} / {n_all}.", "",
              "| attacker | metric | old | primary | Δ primary | flag primary | sensitivity | Δ sensitivity | flag sensitivity |",
              "|---|---|---|---|---|---|---|---|---|"]
        for att, name in ATT.items():
            for met in ("auc", "adv"):
                ov = o.loc[att]
                cells = [ci(ov[met], ov[met + "_lo"], ov[met + "_hi"])]
                for mode in ("primary", "sensitivity"):
                    r = rows[mode].loc[att]
                    cells += [ci(r[met], r[met + "_lo"], r[met + "_hi"]), f"{r[met] - ov[met]:+.3f}",
                              flag(r[met + "_lo"], r[met + "_hi"], CHANCE[met])]
                L.append(f"| {name} | {'ROC-AUC' if met == 'auc' else 'Adv'} | " + " | ".join(cells) + " |")
        kg = C.kg_subset(es, sens_sc, t, "B2", K, with_ranks=True)
        stored = json.loads((O / "security" / "sensitivity" / "kg_subset.json").read_text())[str(t)]
        assert all(abs(kg[a]["s1"] - stored[a]["s1"]) < 1e-12 for a in ATT)
        L += ["", "### 2. Key guessing (B2), N = 100", "",
              f"n ranked genuine: old {n_all}, new {n}. Pool: 99 decoys from all {n_all} saved B2 decoys.", "",
              "| attacker | row | n | S@1 [bootstrap CI] | flag | S@10 | MRR | Δ S@1 | Δ S@10 | Δ MRR |", "|---|---|---|---|---|---|---|---|---|---|"]
        for att, name in ATT.items():
            ro = kg_old.query("turns == @t and scheme == 'B2' and attacker == @att")["rank"].to_numpy()
            os1, os10, omrr = float(np.mean(ro == 1)), float(np.mean(ro <= 10)), float(np.mean(1 / ro))
            assert abs(os1 - o.loc[att, "s1"]) < 1e-12
            lo, hi = s1_ci(ro)
            L.append(f"| {name} | old | {len(ro)} | {ci(os1, lo, hi)} | {flag(lo, hi, CHANCE['s1'])} | {os10:.3f} | {omrr:.3f} | | | |")
            k = kg[att]
            lo, hi = s1_ci(k["ranks"])
            L.append(f"| {name} | new: fit on subset genuine vs all decoys | {k['n']} | {ci(k['s1'], lo, hi)} | {flag(lo, hi, CHANCE['s1'])} | "
                     f"{k['s10']:.3f} | {k['mrr']:.3f} | {k['s1'] - os1:+.3f} | {k['s10'] - os10:+.3f} | {k['mrr'] - omrr:+.3f} |")
            pr = rows["primary"].loc[att]
            kp = pd.read_csv(O / "security" / "primary" / "kg.csv").query("turns == @t and scheme == 'B2' and attacker == @att")["rank"]
            lo, hi = s1_ci(kp.to_numpy())
            L.append(f"| {name} | extra: primary built-in (pool = {min(99, n)} of the {n} subset decoys) | {len(kp)} | {ci(pr['s1'], lo, hi)} | {flag(lo, hi, CHANCE['s1'])} | "
                     f"{pr['s10']:.3f} | {pr['mrr']:.3f} | {pr['s1'] - os1:+.3f} | {pr['s10'] - os10:+.3f} | {pr['mrr'] - omrr:+.3f} |")
        L += ["", "### 3. A_KL (B2), bits", "",
              "| quantity | old | primary | Δ primary | sensitivity | Δ sensitivity |", "|---|---|---|---|---|---|"]
        ok = kl_dd(FIX_SEC / "summary.md", t)
        nk = {mode: kl_dd(O / "security" / mode / "summary.md", t) for mode in ("primary", "sensitivity")}
        for j, q in enumerate(["KL(genuine ‖ decoy)", "null 95th pct", "p", "KL(decoy ‖ genuine)", "null 95th pct", "p",
                               "noise floor (genuine vs genuine)"]):
            L.append(f"| {q} | {ok[j]:.4g} | {nk['primary'][j]:.4g} | {nk['primary'][j] - ok[j]:+.3f} | "
                     f"{nk['sensitivity'][j]:.4g} | {nk['sensitivity'][j] - ok[j]:+.3f} |")
        L += ["", f"(n genuine / decoy: primary {n} / {n}, sensitivity {n} / {n_all}; values as printed by eval_security's summary, 3 decimals.)", ""]

        # item 4: FED
        f = fed[str(t)]
        L += ["### 4. FED (DialoGPT-large, conditional): B2 decoy − genuine, 95% bootstrap CI", "",
              f"n (genuine / decoy): old {f['n_real_all']} / {f['n_real_all']}; primary {f['primary']['n_real']} / {f['primary']['n_decoy']}; "
              f"sensitivity {f['sensitivity']['n_real']} / {f['sensitivity']['n_decoy']}. * = CI excludes 0.", "",
              "| quality | old | primary | Δ primary | sensitivity | Δ sensitivity |", "|---|---|---|---|---|---|"]

        def fc(e):
            lo, hi = e["minus_real_ci95"]
            return f"{e['minus_real']:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"
        for q in FED_PAPER:
            oe, pe, se = f["old"][q], f["primary"]["metrics"][q], f["sensitivity"]["metrics"][q]
            L.append(f"| {q} | {fc(oe)} | {fc(pe)} | {pe['minus_real'] - oe['minus_real']:+.3f} | {fc(se)} | "
                     f"{se['minus_real'] - oe['minus_real']:+.3f} |")
        L.append("")

    L += ["## 5. Model-free rejection of B2 decoys", "",
          "Decoy-only quantity (flags of the B2 decoys); the decoy set is unchanged, so the values are those already reported "
          "(DailyDialog 96.9% / 98.4% rejectable decoy dialogues at 8 / 10 turns; CORD-19 sequence 96.9%, single 30.6%). "
          "Not recomputed. In the primary pairing, a subset of the decoys enters the attacks; the rejection rate itself is "
          "reported over all saved decoys.", ""]

    # ---------------- item 6: CORD-19
    old_kg = pd.read_csv(FIX_C19 / "kg.csv")
    csc = pd.read_csv(O / "cord19" / "sensitivity" / "eval" / "scores.csv", dtype={"dialog": str})
    L += ["## 6. CORD-19", ""]
    for setting, key, turns, n_all in (("sequence", "seq8", 8, 478), ("single", "single", 1, 1000)):
        n = len(sub[key])
        K = json.loads((O / "cord19" / "sensitivity" / "subset.json").read_text())[key]["positions"]
        o = old_c.query("setting == @setting and scheme == 'B2'").set_index("attacker")
        rows = {mode: pd.read_csv(O / "cord19" / mode / "eval" / "distinguish.csv").query("setting == @setting and scheme == 'B2'").set_index("attacker")
                for mode in ("primary", "sensitivity")}
        L += [f"### {setting} setting", "",
              f"n (genuine / decoy): old {n_all} / {n_all}; primary {n} / {n}; sensitivity {n} / {n_all}.", "",
              "| attacker | metric | old | primary | width | flag | Δ primary | sensitivity | width | flag | Δ sensitivity |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for att, name in ATT.items():
            for met in ("adv", "auc"):
                ov = o.loc[att]
                cells = [ci(ov[met], ov[met + "_lo"], ov[met + "_hi"])]
                for mode in ("primary", "sensitivity"):
                    r = rows[mode].loc[att]
                    cells += [ci(r[met], r[met + "_lo"], r[met + "_hi"]), f"{r[met + '_hi'] - r[met + '_lo']:.3f}",
                              flag(r[met + "_lo"], r[met + "_hi"], CHANCE[met]), f"{r[met] - ov[met]:+.3f}"]
                L.append(f"| {name} | {'Adv' if met == 'adv' else 'ROC-AUC'} | " + " | ".join(cells) + " |")
        kg = C.kg_subset(es, csc, turns, "B2", K, with_ranks=True)
        L += ["", f"Key guessing S@1 (N = 100; new: fit on subset genuine vs all decoys, original pool per item; n ranked old {n_all}, new {n}; extra: primary built-in, pool = {min(99, n)} of the {n} subset decoys):", "",
              "| attacker | old S@1 [CI] | flag | new S@1 [CI] | width | flag | Δ | extra: primary built-in S@1 [CI] | flag |",
              "|---|---|---|---|---|---|---|---|---|"]
        for att, name in ATT.items():
            ro = old_kg.query("turns == @turns and scheme == 'B2' and attacker == @att")["rank"].to_numpy()
            os1 = float(np.mean(ro == 1))
            assert abs(os1 - o.loc[att, "s1"]) < 1e-12
            olo, ohi = s1_ci(ro)
            k = kg[att]
            lo, hi = s1_ci(k["ranks"])
            kp = pd.read_csv(O / "cord19" / "primary" / "eval" / "kg.csv").query("turns == @turns and scheme == 'B2' and attacker == @att")["rank"].to_numpy()
            plo, phi = s1_ci(kp)
            L.append(f"| {name} | {ci(os1, olo, ohi)} | {flag(olo, ohi, CHANCE['s1'])} | {ci(k['s1'], lo, hi)} | {hi - lo:.3f} | "
                     f"{flag(lo, hi, CHANCE['s1'])} | {k['s1'] - os1:+.3f} | {ci(float(np.mean(kp == 1)), plo, phi)} | {flag(plo, phi, CHANCE['s1'])} |")
        allk, subk = ("seq_all", "seq_subset") if key == "seq8" else ("single_all", "single_subset")
        L += ["", "Genuine side, Part 1 metrics (cord19_eval.ppl_stats / kl_both; no CI in the original):", "",
              "| quantity | old (all genuine) | new (subset) | Δ | messages old / new |", "|---|---|---|---|---|"]
        for c, q in (("medium_ppl_median", "median PPL, gpt2-medium"), ("large_ppl_median", "median PPL, gpt2-large"),
                     ("dkl_ref_bits", "D_KL(genuine ‖ train ref), bits"), ("dkl_rev_bits", "D_KL(train ref ‖ genuine), bits")):
            a, b = float(p1.loc[allk, c]), float(p1.loc[subk, c])
            L.append(f"| {q} | {a:.3f} | {b:.3f} | {b - a:+.3f} | {int(p1.loc[allk, 'messages'])} / {int(p1.loc[subk, 'messages'])} |")
        if key == "single":
            L.append("\n(The stored part1.csv has no single-message genuine row; old = all 1,000 single sentences, computed here.)")
        else:
            L.append("\n(Old = stored part1.csv real row, reproduced here on all 3,824 messages; see reproduction checks.)")
        L.append("")

    # ---------------- item 7: encryptability
    g = pd.read_csv(C.FLAGS, dtype={"dialogue": str}, low_memory=False)
    g = g[g["scheme"] == "B2"]
    L += ["## 7. B2 encryptability (correct-key run, outputs/genuine_check/genuine_flags.csv)", "",
          "| setting | basis | unencryptable messages | messages | % | dialogues with ≥ 1 unencryptable | dialogues | % |",
          "|---|---|---|---|---|---|---|---|"]
    for s, lab in (("dd8", "DailyDialog, 8 turns: evaluated dialogues (first 8 turns of the 478 test dialogues with ≥ 8 turns)"),
                   ("dd10", "DailyDialog, 10 turns: evaluated dialogues (first 10 turns of the 322 with ≥ 10 turns)"),
                   ("seq8", "CORD-19 sequence: 478 test abstracts × 8 sentences"),
                   ("single", "CORD-19 single: 1,000 test sentences")):
        x = g[g["setting"] == s]
        bad = ~x["encrypted_ok"].astype(str).eq("True")
        nd = x["dialogue"].nunique()
        bd = x.loc[bad, "dialogue"].nunique()
        L.append(f"| {s} | {lab} | {int(bad.sum())} | {len(x)} | {100 * bad.mean():.2f} | {bd} | {nd} | {100 * bd / nd:.1f} |")
    L += ["", "All unencryptable messages are SAAC out-of-support (no capacity, length or other cause).", "",
          "Provenance of the rates in the paper text:",
          "- \"3.3% on DailyDialog\" = 7 of 212 messages outside the SAAC support, DailyDialog **validation** split, 30 dialogues "
          "(outputs/runs/eval_b2_saac/report.json, saac_support: msg_in_support_pct 96.698; reproduced in "
          "outputs/cord19/capacity/saac_check.md and docs/cord19_assumptions.md). It does not match the test-set rates above "
          "(4.13% at 8 turns, 3.76% at 10 turns).",
          "- \"24.4% of the test sentences\" (CORD-19) = 933 of 3,824 test sequence messages (outputs/cord19/capacity/b2_test.json; "
          "table \"SAAC rejection rate (B2)\" of outputs/cord19/summary.md and outputs/b2_fix/cord19/summary.md). It matches "
          "the CORD-19 sequence row above (933 / 3,824 = 24.40%).", ""]

    # ---------------- commands, runtime
    rt = (O / "logs" / "runtime.log").read_text(encoding="utf-8").strip().splitlines()
    L += ["## Commands and runtime", "", "```",
          "python scripts/b2sub_security.py primary",
          "python scripts/b2sub_security.py sensitivity",
          "python scripts/b2sub_cord19.py primary",
          "python scripts/b2sub_cord19.py sensitivity",
          "python scripts/b2sub_fed.py",
          "python scripts/b2sub_cord19_ppl.py      # only model run: gpt2-medium / gpt2-large NLL of genuine CORD-19 messages",
          "python scripts/b2sub_report.py", "```", "", *[f"- {x}" for x in rt], ""]
    (O / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {O / 'summary.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
