"""outputs/b2_ref/summary.md from the B2-ref lanes and scripts/b2ref_eval.py.

    python scripts/b2ref_report.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import b2sub_common as C  # noqa: E402
from b2sub_report import ci, flag, kl_dd, s1_ci  # noqa: E402

O = ROOT / "outputs" / "b2_ref"
E = O / "eval"
FIX = ROOT / "outputs" / "b2_fix"
ATT = {"S1": "A_stat", "S2": "A_PPL", "S4": "A_DTE"}
CHANCE = {"auc": 0.5, "adv": 0.0, "s1": 0.01}
FED_PAPER = ["turn/relevant", "turn/understandable", "turn/correct", "turn/fluent", "dialog/coherent",
             "dialog/error recovery", "dialog/depth", "dialog/diverse"]
DEC = {"B2": {8: FIX / "decoys/dd8", 10: FIX / "decoys/dd10"}, "B2-ref": {8: O / "l1/decoys/dd8", 10: O / "l2/decoys/dd10"}}
CAUSES = ["saac_out_of_support", "capacity_over_1024_bits", "capacity_seed_exhausted", "capacity_empty_interval",
          "over_256_tokens", "message_ids_error", "reference_arithmetic_error"]
FLAGS = ["truncated", "non_canonical", "non_normalized", "empty"]


def b(x):
    return x.astype(str).eq("True")


def main():
    L = ["# B2-ref: B2 with the reference SAAC coder (sensitivity analysis)", ""]
    L += ["## Variant", "",
          "- **B2-ref** = B2 (GPT-2 medium, no fine-tuning, no context, prompt `[<|endoftext|>]`, T = 1, δ = 0.01, min top-k 50, "
          "1024-bit seed, max 256 tokens, B2's MessageVocab grammar of the fixed src/dte.py with special ids excluded, stop at "
          "the first terminal \"…\\n\" token), except the per-step truncation and arithmetic, which are the N3 port of the "
          "reference saac.py in scripts/b2val_coders.py, imported (`_n3_cdf`, `_n3_update`): rule #4 nucleus size "
          "k = max(50, adaptive), adaptive = first probability-sorted index with cumulative mass ≥ 2^−δ, so the "
          "threshold-crossing token is dropped (B2 keeps it); rule #5 low-probability cap (p < 1/range); rule #6 26-bit "
          "sliding window with round(), overfill trimmed, residual mass to the last kept token, seed consumed bit by bit "
          "(utils.num_same_from_beg). Coder: scripts/b2ref_coder.py (B2Ref, a subclass of dte.DTE overriding decode/encode only).",
          "- **The one deliberate deviation from the reference code:** B2's message grammar is applied to the logits "
          "(disallowed tokens → −1e20 before `_n3_cdf`) and decoding stops at the first terminal \"…\\n\" token, so a chat "
          "decoy has message boundaries. The reference masks only `<|endoftext|>` and \"\\n\\n\" and stops when the seed bits "
          "are consumed.",
          "- Decoded status: eom (terminal token), exhausted (all 1,024 seed bits consumed before a terminal), max_tokens (256 steps).",
          "- Encryption: port of n3_encode (= decode_saac without its BPE-fix branch) on B2's canonical message ids; rank ≥ k → "
          "out-of-support; > 256 tokens or > 1,024 encoded bits → rejected; seed = encoded bits + uniform fill from Random(42); "
          "then decrypted with B2Ref.decode.",
          "- **A_DTE (S4) ignores the SAAC truncation for both B2 and B2-ref**: eval_security's S4 scores every candidate with "
          "untruncated GPT-2 medium bits (the existing approximation of the B2 rows); the same function is used for B2-ref.", ""]

    n3 = json.loads((O / "l1/check/n3_match.json").read_text(encoding="utf-8"))
    L += ["## N3 match check", "",
          f"B2Ref.decode_ids in N3 mode (no grammar, no terminal stop, 256 steps) vs b2val_coders.n3_decode on the same recorded "
          f"logits, {n3['seeds']} seeds ({n3['seed_source']}): **{n3['identical']}/{n3['seeds']} identical token-id sequences "
          f"({n3['match_pct']:.1f}%)**, {n3['tokens_compared']} tokens.", ""]

    # ---------------- reproduction checks
    old_d = pd.read_csv(FIX / "security/distinguish.csv")
    ctl = pd.read_csv(E / "security_control/distinguish.csv")
    full = pd.read_csv(E / "security_full/distinguish.csv")
    num = [c for c in old_d.columns if c not in ("turns", "scheme", "attacker")]
    m = old_d.merge(ctl, on=["turns", "scheme", "attacker"], suffixes=("_o", "_n"))
    d_ctl = max(float((m[c + "_o"] - m[c + "_n"]).abs().max()) for c in num)
    d_ctl_b2 = max(float((m.loc[m.scheme == "B2", c + "_o"] - m.loc[m.scheme == "B2", c + "_n"]).abs().max()) for c in num)
    m2 = old_d[old_d.scheme != "B2"].merge(full, on=["turns", "scheme", "attacker"], suffixes=("_o", "_n"))
    d_full_a = max(float((m2[c + "_o"] - m2[c + "_n"]).abs().max()) for c in num)
    kl_a = max(abs(x - y) for t in (8, 10) for s in ("A1", "A2", "A3", "A4")
               for x, y in zip(kl_dd(FIX / "security/summary.md", t, s), kl_dd(E / "security_full/summary.md", t, s)))
    kl_c = max(abs(x - y) for t in (8, 10) for s in ("A1", "A2", "A3", "A4", "B2")
               for x, y in zip(kl_dd(FIX / "security/summary.md", t, s), kl_dd(E / "security_control/summary.md", t, s)))
    rs = json.loads((E / "real_side_check.json").read_text(encoding="utf-8"))
    L += ["## Reproduction checks", "",
          "| check | rows | max abs diff (all values incl. CIs) |", "|---|---|---|",
          f"| control rerun (B2-fix inputs) vs outputs/b2_fix/security, all rows | {len(m)} | {d_ctl:.3g} |",
          f"| control rerun, B2 rows only (= stored B2 values) | {int((m.scheme == 'B2').sum())} | {d_ctl_b2:.3g} |",
          f"| B2-ref rerun, A1–A4 rows vs outputs/b2_fix/security (both lengths, CIs included) | {len(m2)} | {d_full_a:.3g} |",
          f"| A_KL rows: B2-ref rerun A1–A4 / control A1–A4 + B2 (3-decimal summaries) | – | {kl_a:.3g} / {kl_c:.3g} |",
          f"| B2 real-side features recomputed vs stored ({rs['matched']} dialogs; S1, S2, S4) | – | "
          f"{max(v for k, v in rs.items() if k.startswith('max_abs_diff')):.3g} |", "",
          "B2-ref occupies B2's slot with the same n (478 / 322 balanced), so the CV folds and all bootstrap streams are those "
          "of the B2-fix run.", ""]

    # ---------------- item 1+4: decoys
    L += ["## 1. Wrong-key decoys and 4. decoy length", "",
          "Seeds: the B2 decoy streams (8 turns: 300 dialogs Random(43) + 178 dialogs Random(1043), merged with ids +300; "
          "10 turns: 322 dialogs Random(43)), so decoy k of B2-ref and of B2 come from the same seed bytes.", "",
          "| turns | quantity | B2 | B2-ref | difference |", "|---|---|---|---|---|"]
    for t in (8, 10):
        dc = {s: pd.read_csv(DEC[s][t] / "decoy.csv") for s in DEC}
        def q(d):
            g = d.groupby("dialog")["rejectable"].any()
            return {"dialogues": d["dialog"].nunique(), "messages": len(d),
                    "tokens per message, mean": d["n_tokens"].mean(), "tokens per message, median": d["n_tokens"].median(),
                    "seed exhausted (% of messages)": 100 * (d["status"] == "exhausted").mean(),
                    "max_tokens (% of messages)": 100 * (d["status"] == "max_tokens").mean(),
                    **{f"{c} (% of messages)": 100 * b(d[c]).mean() for c in FLAGS},
                    "rejectable messages (%)": 100 * b(d["rejectable"]).mean(),
                    "rejectable decoy dialogues (%)": 100 * g.astype(str).eq("True").mean()}
        a, r = q(dc["B2"]), q(dc["B2-ref"])
        for k in a:
            L.append(f"| {t} | {k} | {a[k]:.3f} | {r[k]:.3f} | {r[k] - a[k]:+.3f} |" if isinstance(a[k], float)
                     else f"| {t} | {k} | {a[k]} | {r[k]} | {r[k] - a[k]:+d} |")
    L.append("")

    # ---------------- item 2: genuine encryption
    gm = pd.read_csv(O / "l3/genuine/messages.csv", dtype={"dialogue": str}, low_memory=False)
    gf = pd.read_csv(C.FLAGS, dtype={"dialogue": str}, low_memory=False)
    gf = gf[gf["scheme"] == "B2"]
    L += ["## 2. Encryption of genuine messages (correct key)", "",
          "Every message on its own (B2 has no history); 8 turns = first 8 turns of the 478 test dialogues with ≥ 8 turns, "
          "10 turns = first 10 turns of the 322 with ≥ 10. B2 = outputs/genuine_check (same procedure with dte.DTE).", "",
          "| turns | quantity | B2 | B2-ref | difference |", "|---|---|---|---|---|"]
    for t, s in ((8, "dd8"), (10, "dd10")):
        x, y = gf[gf["setting"] == s], gm[gm["setting"] == s]
        nd = x["dialogue"].nunique()
        def row(k, a, r, pct_of=None):
            if pct_of:
                L.append(f"| {t} | {k} | {a} ({100 * a / pct_of:.2f}%) | {r} ({100 * r / pct_of:.2f}%) | {r - a:+d} |")
            else:
                L.append(f"| {t} | {k} | {a} | {r} | {r - a:+d} |")
        row("messages", len(x), len(y))
        for c in CAUSES:
            row(f"rejected: {c}", int((x["cause"] == c).sum()), int((y["cause"] == c).sum()), len(x))
        ye = y[b(y["encrypted_ok"])]
        xe = x[b(x["encrypted_ok"])]
        row("encrypted", len(xe), len(ye), len(x))
        row("silent corruption: text differs", int((~b(xe["exact_recovery"])).sum()), int((ye["corruption"] == "silent_text").sum()), len(x))
        row("silent corruption: status differs (same text)", 0, int((ye["corruption"] == "silent_status").sum()), len(x))
        bad_x = (~b(x["encrypted_ok"]) | ~b(x["exact_recovery"].fillna(False))).groupby(x["dialogue"]).any()
        bad_y = (~b(y["encrypted_ok"]) | ~b(y["exact_recovery"].fillna(False))).groupby(y["dialogue"]).any()
        rej_x, rej_y = (~b(x["encrypted_ok"])).groupby(x["dialogue"]).any(), (~b(y["encrypted_ok"])).groupby(y["dialogue"]).any()
        cor_y = y["corruption"].notna().groupby(y["dialogue"]).any()
        row("dialogues with ≥ 1 rejected message", int(rej_x.sum()), int(rej_y.sum()), nd)
        row("dialogues with ≥ 1 silently corrupted message", 0, int(cor_y.sum()), nd)
        row("dialogues with ≥ 1 rejected or corrupted message", int(bad_x.sum()), int(bad_y.sum()), nd)
        row("messages needing > 1,024 bits (encodable tokens)", int((x["cause"] == "capacity_seed_exhausted").sum()),
            int((y["cause"] == "capacity_over_1024_bits").sum()), len(x))
    L += ["", "B2's capacity is checked inside dte.DTE.encode (seed exhausted = more than 1,024 bits); out-of-support messages "
          "have no bit count under either scheme. B2-ref encoded bits per encrypted message: "
          f"mean {gm.loc[b(gm['encrypted_ok']) & (gm['setting'] == 'dd8'), 'bits'].mean():.1f}, "
          f"max {gm.loc[b(gm['encrypted_ok']), 'bits'].max():.0f} (8 turns).", ""]

    # ---------------- item 3: metrics
    both = {t: len(json.loads((E / "subset_b2_primary/subset.json").read_text())[str(t)]["positions"]) for t in (8, 10)}
    kg_sub = json.loads((E / "subset_kg.json").read_text(encoding="utf-8"))
    fed = json.loads((E / "fed.json").read_text(encoding="utf-8"))
    for t in (8, 10):
        nfull = 478 if t == 8 else 322
        L += [f"## 3. Metrics, DailyDialog {t} turns", "",
              f"Rows: **full** = all {nfull} genuine dialogues and {nfull} decoys (the paper's B2 rows); **both encrypt** = the "
              f"{both[t]} genuine dialogues that B2 encrypts and B2-ref encrypts and recovers exactly, with the decoys at the "
              "same positions (primary pairing, as outputs/b2_subset).", "",
              "### Distinguishing: ROC-AUC and Adv, 95% CI", "",
              "| row | n (genuine / decoy) | attacker | metric | B2 | B2-ref | difference | flag B2-ref |", "|---|---|---|---|---|---|---|---|"]
        srcs = {"full": (FIX / "security/distinguish.csv", E / "security_full/distinguish.csv", f"{nfull} / {nfull}"),
                "both encrypt": (E / "subset_b2_primary/distinguish.csv", E / "subset_b2ref_primary/distinguish.csv",
                                 f"{both[t]} / {both[t]}")}
        for rname, (pa, pb, n) in srcs.items():
            A = pd.read_csv(pa).query("turns == @t and scheme == 'B2'").set_index("attacker")
            R = pd.read_csv(pb).query("turns == @t and scheme == 'B2'").set_index("attacker")
            for att, name in ATT.items():
                for met in ("auc", "adv"):
                    a, r = A.loc[att], R.loc[att]
                    L.append(f"| {rname} | {n} | {name} | {'ROC-AUC' if met == 'auc' else 'Adv'} | {ci(a[met], a[met + '_lo'], a[met + '_hi'])} | "
                             f"{ci(r[met], r[met + '_lo'], r[met + '_hi'])} | {r[met] - a[met]:+.3f} | {flag(r[met + '_lo'], r[met + '_hi'], CHANCE[met])} |")
        L += ["", "### Key guessing (N = 100)", "",
              "full: built-in (each genuine dialogue against 99 of the full decoy pool, seed 42 + index). both encrypt: fit on subset "
              "genuine vs all decoys, original 99-decoy pool (seed 42 + original index); extra row: primary built-in "
              "(pool = 99 of the subset decoys).", "",
              "| row | n | attacker | B2 S@1 | B2-ref S@1 | difference | B2 MRR | B2-ref MRR | difference |", "|---|---|---|---|---|---|---|---|---|"]
        Af = pd.read_csv(FIX / "security/distinguish.csv").query("turns == @t and scheme == 'B2'").set_index("attacker")
        Rf = pd.read_csv(E / "security_full/distinguish.csv").query("turns == @t and scheme == 'B2'").set_index("attacker")
        Ap = pd.read_csv(E / "subset_b2_primary/distinguish.csv").query("turns == @t and scheme == 'B2'").set_index("attacker")
        Rp = pd.read_csv(E / "subset_b2ref_primary/distinguish.csv").query("turns == @t and scheme == 'B2'").set_index("attacker")
        for att, name in ATT.items():
            L.append(f"| full | {nfull} | {name} | {Af.loc[att, 's1']:.3f} | {Rf.loc[att, 's1']:.3f} | {Rf.loc[att, 's1'] - Af.loc[att, 's1']:+.3f} | "
                     f"{Af.loc[att, 'mrr']:.3f} | {Rf.loc[att, 'mrr']:.3f} | {Rf.loc[att, 'mrr'] - Af.loc[att, 'mrr']:+.3f} |")
            ka, kr = kg_sub["B2"][str(t)][att], kg_sub["B2REF"][str(t)][att]
            L.append(f"| both encrypt: fit on subset genuine vs all decoys | {ka['n']} | {name} | {ka['s1']:.3f} | {kr['s1']:.3f} | "
                     f"{kr['s1'] - ka['s1']:+.3f} | {ka['mrr']:.3f} | {kr['mrr']:.3f} | {kr['mrr'] - ka['mrr']:+.3f} |")
            L.append(f"| both encrypt: extra, primary built-in | {both[t]} | {name} | {Ap.loc[att, 's1']:.3f} | {Rp.loc[att, 's1']:.3f} | "
                     f"{Rp.loc[att, 's1'] - Ap.loc[att, 's1']:+.3f} | {Ap.loc[att, 'mrr']:.3f} | {Rp.loc[att, 'mrr']:.3f} | "
                     f"{Rp.loc[att, 'mrr'] - Ap.loc[att, 'mrr']:+.3f} |")
        L += ["", "### A_KL: KL(genuine ‖ decoy) − null 95th percentile (bits)", "",
              "| row | B2: KL / null95 / p | B2-ref: KL / null95 / p | B2 KL − null95 | B2-ref KL − null95 | difference |",
              "|---|---|---|---|---|---|"]
        for rname, (pa, pb) in {"full": (FIX / "security/summary.md", E / "security_full/summary.md"),
                                "both encrypt": (E / "subset_b2_primary/summary.md", E / "subset_b2ref_primary/summary.md")}.items():
            ka, kr = kl_dd(pa, t), kl_dd(pb, t)
            L.append(f"| {rname} | {ka[0]:.3f} / {ka[1]:.3f} / {ka[2]:.4f} | {kr[0]:.3f} / {kr[1]:.3f} / {kr[2]:.4f} | "
                     f"{ka[0] - ka[1]:+.3f} | {kr[0] - kr[1]:+.3f} | {(kr[0] - kr[1]) - (ka[0] - ka[1]):+.3f} |")
        L += ["", "### FED (DialoGPT-large, conditional): decoy − genuine, 95% bootstrap CI (* = CI excludes 0)", "",
              "| row | quality | B2 | B2-ref | difference |", "|---|---|---|---|---|"]

        def fc(e):
            lo, hi = e["minus_real_ci95"]
            return f"{e['minus_real']:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ''}"
        for rname, key, nkey in (("full", "full", "full_n"), ("both encrypt", "subset", "subset_n")):
            fa, fr = fed[f"B2|{t}"], fed[f"B2REF|{t}"]
            for qn in FED_PAPER:
                L.append(f"| {rname} (n = {fa[nkey]} / {fr[nkey]}) | {qn} | {fc(fa[key][qn])} | {fc(fr[key][qn])} | "
                         f"{fr[key][qn]['minus_real'] - fa[key][qn]['minus_real']:+.3f} |")
        L += ["", "### Model-free check: rejectable dialogues (%)", "",
              "| row | set | B2 | B2-ref | difference |", "|---|---|---|---|---|"]
        for rname in ("full", "both encrypt"):
            vals = {}
            for s in DEC:
                d = pd.read_csv(DEC[s][t] / "decoy.csv")
                if rname == "both encrypt":
                    K = json.loads((E / "subset_b2_primary/subset.json").read_text())[str(t)]["positions"]
                    d = d[d["dialog"].isin(K)]
                vals[s] = 100 * d.groupby("dialog")["rejectable"].any().astype(str).eq("True").mean()
            L.append(f"| {rname} | decoys | {vals['B2']:.1f} | {vals['B2-ref']:.1f} | {vals['B2-ref'] - vals['B2']:+.1f} |")
        ids = {t2: C.subset_ids(f"dd{t2}") for t2 in (8, 10)}
        for rname in ("full", "both encrypt"):
            x = gf[gf["setting"] == f"dd{t}"]
            y = gm[gm["setting"] == f"dd{t}"]
            if rname == "both encrypt":
                keep = set(pd.read_csv(E / "subset_b2_primary/features.csv", dtype={"dialog": str})
                           .query("turns == @t and scheme == 'B2' and kind == 'real'")["dialog"])
                x, y = x[x["dialogue"].isin(keep)], y[y["dialogue"].isin(keep)]
            vx = 100 * b(x["rejectable"]).groupby(x["dialogue"]).any().mean()
            vy = 100 * b(y["rejectable"]).groupby(y["dialogue"]).any().mean()
            L.append(f"| {rname} | genuine correct-key decryptions (encrypted messages; dialogues = {x['dialogue'].nunique()}) | "
                     f"{vx:.1f} | {vy:.1f} | {vy - vx:+.1f} |")
        fl = gm[(gm["setting"] == f"dd{t}") & b(gm["encrypted_ok"])]
        L += ["", "Genuine B2-ref flags (encrypted messages, " f"n = {len(fl)}): " +
              ", ".join(f"{c} {int(b(fl[c]).sum())}" for c in FLAGS) + f"; rejectable {int(b(fl['rejectable']).sum())}.", ""]

    # ---------------- runtime
    L += ["## Provenance, commands, runtime", "",
          "- B2: outputs/b2_fix/{security, fed8, fed10, decoys/dd8, decoys/dd10}; genuine B2: outputs/genuine_check/genuine_flags.csv.",
          "- B2-ref: outputs/b2_ref/l1/{check, decoys/dd8_main, decoys/dd8_extra, decoys/dd8, fed8}, l2/{decoys/dd10, fed10}, "
          "l3/genuine; evaluation outputs/b2_ref/eval/{features_b2ref.csv, security_control, security_full, subset_*, fed.json}.",
          "- Real side of every metric reused (FED: outputs/fed_478 / fed_t10 progress.jsonl; security: stored B2-fix real rows).", "",
          "```", "bash scripts/b2ref_lanes.sh l1   # N3 check, 8-turn decoys, merge, FED 8",
          "bash scripts/b2ref_lanes.sh l2   # 10-turn decoys, FED 10", "bash scripts/b2ref_lanes.sh l3   # genuine encryption",
          "python scripts/b2ref_eval.py features && python scripts/b2ref_eval.py security",
          "python scripts/b2ref_eval.py subset && python scripts/b2ref_eval.py fed", "python scripts/b2ref_report.py", "```", ""]
    for lane in ("l1", "l2", "l3"):
        L += [f"- {lane}: " + "; ".join(l[22:] for l in (O / lane / "logs/lane.log").read_text(encoding="utf-8").splitlines()
                                       if l[22:].startswith("done"))]
    if (E / "runtime.log").exists():
        L += [f"- {l}" for l in (E / "runtime.log").read_text(encoding="utf-8").splitlines()]
    (O / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {O / 'summary.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
