"""B2-Liu summary: outputs/b2_liu/summary.md from the stored outputs only (numbers, no conclusions).

    python scripts/b2liu_report.py [--root outputs/b2_liu]
"""
import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

TURNS = {"dd8": 8, "dd10": 10}
ATT = {"S1": "A_stat", "S2": "A_PPL", "S4": "A_DTE"}
FED_Q = ["turn/relevant", "turn/understandable", "turn/correct", "turn/fluent", "dialog/coherent",
         "dialog/error recovery", "dialog/depth", "dialog/diverse"]
SEC = {"B2": "outputs/b2_fix/security", "B2-ref": "outputs/b2_ref/eval/security_full"}
FED = {"B2": {8: "outputs/b2_fix/fed8", 10: "outputs/b2_fix/fed10"},
       "B2-ref": {8: "outputs/b2_ref/l1/fed8", 10: "outputs/b2_ref/l2/fed10"}}
DEC = {"B2": {8: "outputs/b2_fix/decoys/dd8", 10: "outputs/b2_fix/decoys/dd10"},
       "B2-ref": {8: "outputs/b2_ref/l1/decoys/dd8", 10: "outputs/b2_ref/l2/decoys/dd10"}}


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join(f(v) for v in r) + " |")
    return "\n".join(out)


def f(v):
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 1000 else f"{v:.1f}"
    return str(v)


def ci(x, lo, hi, d=3):
    return f"{x:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def pct(n, d):
    return f"{n} ({100 * n / d:.2f}%)" if d else "–"


def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def kl_rows(summary_md):
    """B2 row of the S3 table per length from an eval_security summary.md: rd, rd_null95, rd_p, dr, dr_null95, dr_p."""
    out, t = {}, None
    for line in Path(summary_md).read_text(encoding="utf-8").splitlines():
        m = re.match(r"## (\d+) turns", line)
        if m:
            t, sec = int(m.group(1)), None
        if line.startswith("### "):
            sec = line
        if t and line.startswith("| B2 |") and sec and sec.startswith("### S3"):
            v = [float(x) for x in line.strip("|").split("|")[1:]]
            out[t] = dict(zip(["rd", "rd_null95", "rd_p", "dr", "dr_null95", "dr_p", "floor"], v))
    return out


def lane_times(root):
    out = []
    for p in sorted((root / "logs").glob("*/lane.log")):
        out += [f"- {p.parent.name}: " + l.split("] ", 1)[1] for l in p.read_text(encoding="utf-8").splitlines()
                if "] done " in l and " in " in l]
    return out


def build(root):
    E = root / "eval"
    L = ["# B2-Liu: Liu et al.'s method as in the reference SAAC code, on DailyDialog", "",
         "Numbers only. B2 = the paper's B2 (outputs/b2_fix, outputs/genuine_check); B2-ref = B2 with the reference "
         "coder (outputs/b2_ref); B2-Liu = this run (outputs/b2_liu).", ""]
    # ---------------- definition and decisions
    L += ["## Definition", "",
          "- Official StegaText `saac.py` / `utils.py` (commit 125f1b23, unmodified; clone `git status` clean), run in "
          "`.venv-stegatext` through `scripts/b2val_official.py` exactly as the Liu-faithful run "
          "(`scripts/b2val_b3_official.py`): gpt2-medium (same local weights), δ = 0.01 (nucleus 2^−0.01), topk 50, "
          "precision 26, temp 1, context \"\" (prompt `[<|endoftext|>]`), TF32 off, one warm-up decode per process. "
          "Its own masking (`<|endoftext|>`, `\\n\\n` token 628), nucleus rule, arithmetic and stopping rule (all L "
          "bits consumed, or 256 steps). No message grammar, no terminal token, no fixed seed length.",
          "- Every turn is encrypted on its own, without conversational context.",
          "- Encryption: raw turn text → `decode_saac` → L bits → AES-256-CTR (Argon2id key, `src/cipher.py`) → "
          "ciphertext whose length depends on L.",
          "- Correct-key decryption: AES-CTR decryption (bits identical, asserted) → `encode_saac` on the L bits; the "
          "text is `enc.decode(ids)` exactly as returned.",
          "- Wrong-key decryption: L uniformly random bits → `encode_saac` → decoy turn, as returned (newlines "
          "included, nothing cleaned or cut). Decoy dialogue k has, turn by turn, the L of genuine dialogue k.", "",
          "## Decisions forced by the chat setting (approved)", "",
          "- D1 plaintext: the normalized utterance of `data/processed/dialogs_test.jsonl` (no leading space, no "
          "\"\\n\"), as Shen's stripped lines.",
          "- D2 recovery: exact = decrypted text == genuine text; prefix = decrypted text starts with the genuine text; "
          "tail = the rest (characters; tokens = len(ids) − the smallest m with decode(ids[:m]) == genuine). "
          "Measurements only.",
          "- D3 crashes of `decode_saac` (no L): the dialogue is dropped from every row of a setting on both sides when "
          "the crash is among that setting's turns (per setting: a crash at turn 9 drops the dialogue from dd10 "
          "only). With fewer dialogues the CV folds and bootstrap draws of the B2-Liu rows are not those of the B2 "
          "runs (same functions and seeds).",
          "- D4 ciphertext: nonce (16 B) || AES-256-CTR(L bits zero-padded to ceil(L/8) bytes) || 1 byte = number of "
          "pad bits; wire length 17 + ceil(L/8) bytes.",
          "- D5 password and salt per dialogue from `b1.dialog_seed(42, id, \"password\")` as B1; default KDFParams; "
          "nonces from `dialog_seed(42, id, \"b2liu-nonce\")`.",
          "- D6 wrong-key bits: `random.Random(42).getrandbits(L)` per turn, L-bit string MSB first; one stream per "
          "setting (dd8: 478 × 8 turns, dd10: 322 × 10 turns), dialogues in FED order (decoy k ↔ genuine k).",
          "- D7 model-free flags: `genuine_check_run.run_flags` → `eval_dte.decoys()` unchanged. Main row: canonical = "
          "Liu's own tokenization (enc.encode(text) with 628 → 198 198, as decode_saac), status eom = all bits "
          "consumed, max_tokens = 256-step stop. Second row (literal): B2's dte and the official stop names as "
          "status, i.e. the existing flags as they are.",
          "- D8 A_DTE: B2's S4 function unchanged (gpt2-medium, B2's message grammar and `\" {text}\\n\"`, no SAAC "
          "truncation); tokens outside the grammar are scored unmasked (fallback tokens).",
          "- D9 distinguishing: `eval_security.main()` with B2-Liu in B2's slot (n, folds and bootstrap streams of the "
          "B2 runs). Key guessing: `eval_b1.grouped_oof` (StratifiedGroupKFold by dialogue, all pairs of the "
          "setting) + `kg_ranks`; 95% CIs `eval_security.boot_ci` over dialogues (1000).",
          "- D10 unigram reference: all messages of dialogs_train.jsonl + dialogs_attack_train.jsonl.",
          "- D11 genuine row \"correct-key\": B2 real rows (S1, S2, S4) and eval_security's real set (S3) replaced by "
          "the correct-key decryptions; only the B2-Liu row of that run is reported.",
          "- D12 FED genuine side: raw genuine text through `--reuse-real`, as for B2.",
          "- D13 B2's ciphertext is a constant 144 bytes, so its length correlation is undefined.", ""]

    gm = pd.read_csv(E / "genuine_messages.csv", dtype={"dialogue": str})
    crashed = set(gm.loc[gm["crash"], "dialogue"])
    L += [f"Dialogues with a crashed turn: {len(crashed)}" + (f" ({', '.join(sorted(crashed))})" if crashed else "")]
    for s_, T_ in TURNS.items():
        x_ = gm[(gm["setting"] == s_) & gm["crash"]]
        L.append(f"- {s_}: dropped {x_['dialogue'].nunique()} → kept {gm[gm['setting'] == s_]['dialogue'].nunique() - x_['dialogue'].nunique()}; "
                 + ", ".join(f"{r.dialogue} turn {r.turn}" for r in x_.itertuples()))
    L.append("")

    # ---------------- item 1
    gc = pd.read_csv(ROOT / "outputs/genuine_check/genuine_flags.csv", dtype={"dialogue": str}, low_memory=False)
    gc = gc[(gc["scheme"] == "B2") & (gc["dataset"] == "dd")]
    rf = pd.read_csv(ROOT / "outputs/b2_ref/l3/genuine/messages.csv", dtype={"dialogue": str}, low_memory=False)
    L += ["## 1. Encryption of genuine turns (correct key)", "",
          "Every message on its own; 8 turns = first 8 turns of the 478 test dialogues, 10 turns = first 10 turns of "
          "the 322 with ≥ 10 turns. B2 / B2-ref: their unencryptable messages (out of SAAC support) are rejected at "
          "encryption; B2-Liu's decode_saac never rejects (it prints \"Unable to fix BPE error\" and substitutes "
          "rank 0).", ""]
    for s, T in TURNS.items():
        x = gm[gm["setting"] == s]
        n, nd = len(x), x["dialogue"].nunique()
        dx = x[x["decrypted"]]
        b2 = gc[gc["setting"] == s]
        br = rf[rf["setting"] == s]
        prob = (x["unable"] | x["crash"] | (x["exact"] != True) | (x["max_step_warning"] == True))
        tail = dx[dx["prefix"] == True]
        rows = [
            ("messages", str(len(b2)), str(len(br)), str(n)),
            ("dialogues", str(b2["dialogue"].nunique()), str(br["dialogue"].nunique()), str(nd)),
            ("unencryptable (B2/B2-ref: rejected, out of support) / B2-Liu: \"Unable to fix BPE error\"",
             pct(int((b2["encrypted_ok"].astype(str) != "True").sum()), len(b2)),
             pct(int((br["encrypted_ok"].astype(str) != "True").sum()), len(br)), pct(int(x["unable"].sum()), n)),
            ("B2-Liu: steps with the true token outside the truncated set (messages with ≥ 1)", "–", "–",
             pct(int((x["events"] > 0).sum()), n)),
            ("crashes", "0", "0", pct(int(x["crash"].sum()), n)),
            ("genuine messages above 256 tokens (Liu tokenization)", "0", "0", pct(int((x["genuine_tokens"] > 256).sum()), n)),
            ("correct-key decryption hit 256 steps", "–", "–", pct(int((dx["max_step_warning"] == True).sum()), n)),
            ("exact recovery", pct(int((b2["exact_recovery"].astype(str) == "True").sum()), len(b2)),
             pct(int((br["exact_recovery"].astype(str) == "True").sum()), len(br)), pct(int((dx["exact"] == True).sum()), n)),
            ("silent corruption: text differs (decrypted, not exact)", "0 (0.00%)", "0 (0.00%)",
             pct(int((dx["exact"] != True).sum()), n)),
            ("prefix recovery (decryption starts with the genuine text)", "–", "–", pct(int((dx["prefix"] == True).sum()), n)),
            ("tail tokens, mean / median (prefix-recovered, token boundary found: "
             f"{int(tail['tail_tokens'].notna().sum())})", "–", "–",
             f"{tail['tail_tokens'].mean():.2f} / {tail['tail_tokens'].median():.1f}"),
            ("tail characters, mean / median (prefix-recovered)", "–", "–",
             f"{tail['tail_chars'].mean():.2f} / {tail['tail_chars'].median():.1f}"),
            ("tail contains a newline (of prefix-recovered)", "–", "–",
             pct(int((tail["tail_newline"] == True).sum()), len(tail))),
            ("decrypted tokens per message, mean / median", "–", "–",
             f"{dx['decrypted_tokens'].mean():.2f} / {dx['decrypted_tokens'].median():.1f}"),
            ("L bits per message, mean / median / max", "–", "–",
             f"{x['L'].mean():.2f} / {x['L'].median():.1f} / {x['L'].max():.0f}"),
            ("dialogues with ≥ 1 unencryptable / Unable message",
             pct(int(b2.groupby("dialogue")["encrypted_ok"].apply(lambda v: (v.astype(str) != "True").any()).sum()), b2["dialogue"].nunique()),
             pct(int(br.groupby("dialogue")["encrypted_ok"].apply(lambda v: (v.astype(str) != "True").any()).sum()), br["dialogue"].nunique()),
             pct(int(x.groupby("dialogue")["unable"].any().sum()), nd)),
            ("dialogues with ≥ 1 problem (Unable, crash, not exact, or 256 steps)", "127 (26.57%)" if T == 8 else "92 (28.57%)",
             "127 (26.57%)" if T == 8 else "92 (28.57%)", pct(int(prob.groupby(x["dialogue"]).any().sum()), nd)),
        ]
        L += [f"### {T} turns", "", md(pd.DataFrame(rows, columns=["quantity", "B2", "B2-ref", "B2-Liu"])), ""]
    L += ["B2 / B2-ref \"dialogues with ≥ 1 problem\" = dialogues with ≥ 1 rejected or corrupted message "
          "(outputs/b2_ref/summary.md section 2).", ""]
    # ---------------- items 2 and 9
    dl = pd.read_csv(E / "decoy_lengths.csv")
    L += ["## 2 and 9. Wrong-key decoys: count and length", "",
          "One decoy per genuine dialogue (D6). Tokens = token ids as each scheme generated them (B2 / B2-ref: "
          "decoy.csv n_tokens; B2-Liu: encode_saac ids). Sentences: `b2val_b3_report.n_sent` (split after . ! ? + "
          "whitespace and at newlines, segments with a word character).", ""]
    rows = []
    for s in TURNS:
        for sc in ("B2", "B2-ref", "B2-Liu"):
            g = dl[(dl["setting"] == s) & (dl["scheme"] == sc)]
            rows.append({"setting": s, "scheme": sc, "decoy turns": len(g),
                         "tokens mean / median": f"{g['tokens'].mean():.2f} / {g['tokens'].median():.1f}",
                         "sentences mean / median": f"{g['sentences'].mean():.2f} / {g['sentences'].median():.1f}",
                         "turns with a newline": pct(int(g["newline"].sum()), len(g)),
                         "256-step stop": pct(int((g["max_steps"] == True).sum()), len(g)) if sc == "B2-Liu" else "–"})
    L += [md(pd.DataFrame(rows)), ""]
    # ---------------- item 3
    L += ["## 3. Distinguishing attack: ROC-AUC and Adv (TPR − FPR at 0.5), 95% bootstrap CI", "",
          "B2 = outputs/b2_fix/security, B2-Ref = outputs/b2_ref/eval/security_full (both vs the raw genuine text). "
          "B2-Liu rows: genuine side = raw genuine text (`security_raw`) or the correct-key decryptions as returned "
          "(`security_ck`).", ""]
    dist = {"B2": pd.read_csv(ROOT / SEC["B2"] / "distinguish.csv"), "B2-ref": pd.read_csv(ROOT / SEC["B2-ref"] / "distinguish.csv"),
            "B2-Liu (genuine = raw text)": pd.read_csv(E / "security_raw" / "distinguish.csv"),
            "B2-Liu (genuine = correct-key decryptions)": pd.read_csv(E / "security_ck" / "distinguish.csv")}
    feats = {k: pd.read_csv(E / f"features_{k}.csv", dtype={"dialog": str}) for k in ("raw", "ck")}
    rows = []
    for T in TURNS.values():
        for name, dd in dist.items():
            for att, an in ATT.items():
                r = dd[(dd["turns"] == T) & (dd["scheme"] == "B2") & (dd["attacker"] == att)].iloc[0]
                if name.startswith("B2-Liu"):
                    g = feats["raw"][(feats["raw"]["turns"] == T) & (feats["raw"]["scheme"] == "B2")]["kind"].value_counts()
                    nn = f"{g['real']} / {g['decoy']}"
                else:
                    nn = "478 / 478" if T == 8 else "322 / 322"
                rows.append({"turns": T, "scheme / genuine side": name, "n (genuine / decoy)": nn,
                             "attacker": an, "ROC-AUC": ci(r.auc, r.auc_lo, r.auc_hi), "Adv": ci(r.adv, r.adv_lo, r.adv_hi)})
    L += [md(pd.DataFrame(rows)), ""]
    kl = {"B2": kl_rows(ROOT / SEC["B2"] / "summary.md"), "B2-ref": kl_rows(ROOT / SEC["B2-ref"] / "summary.md"),
          "B2-Liu (genuine = raw text)": kl_rows(E / "security_raw" / "summary.md"),
          "B2-Liu (genuine = correct-key decryptions)": kl_rows(E / "security_ck" / "summary.md")}
    rows = []
    for T in TURNS.values():
        for name, k in kl.items():
            v = k[T]
            rows.append({"turns": T, "scheme / genuine side": name, "KL(genuine ‖ decoy) bits": v["rd"],
                         "null 95th": v["rd_null95"], "p": f"{v['rd_p']:.4f}", "KL − null95": v["rd"] - v["rd_null95"],
                         "KL(decoy ‖ genuine)": v["dr"], "null 95th ": v["dr_null95"], "p ": f"{v['dr_p']:.4f}"})
    L += ["### A_KL (eval_security S3: unigram [a-z']+, add-one smoothing; 1000 label permutations)", "",
          md(pd.DataFrame(rows)), ""]
    rows = []
    for T in TURNS.values():
        for k, fe in feats.items():
            g = fe[(fe["turns"] == T) & (fe["scheme"] == "B2")].groupby("kind")
            rows.append({"turns": T, "B2-Liu genuine side": k, "bits/msg genuine": g["bits_per_msg"].mean()["real"],
                         "bits/msg decoy": g["bits_per_msg"].mean()["decoy"],
                         "fallback tokens genuine / decoy": f"{int(g['fallback_tokens'].sum()['real'])} / {int(g['fallback_tokens'].sum()['decoy'])}"})
    L += ["### A_DTE inputs (B2's S4 function)", "", md(pd.DataFrame(rows)), ""]
    o = pd.read_csv(ROOT / SEC["B2"] / "distinguish.csv")
    parts = []
    for k in ("raw", "ck"):
        n_ = pd.read_csv(E / f"security_{k}" / "distinguish.csv")
        m_ = o[o["scheme"] != "B2"].merge(n_[n_["scheme"] != "B2"], on=["turns", "scheme", "attacker"])
        cols = [c for c in o.columns if c not in ("turns", "scheme", "attacker")]
        for T in (8, 10):
            g_ = m_[m_["turns"] == T]
            pt = max((g_[c + "_x"] - g_[c + "_y"]).abs().max() for c in cols if not c.endswith(("_lo", "_hi")))
            cc = max((g_[c + "_x"] - g_[c + "_y"]).abs().max() for c in cols if c.endswith(("_lo", "_hi")))
            parts.append(f"{k}, {T} turns ({len(g_)} rows): point estimates {pt:.3g}, CI bounds {cc:.3g}")
    L += ["Reproduction check, A1–A4 rows of both B2-Liu runs vs outputs/b2_fix/security/distinguish.csv (max abs "
          "diff): " + "; ".join(parts) + ". eval_security draws the AUC / accuracy CIs of all rows from one shared "
          "generator in the order (8 turns: A1–A4, B2; 10 turns: A1–A4, B2); B2's smaller n after D3 changes the "
          "number of draws at 8 turns, so the CI bounds of the later 10-turn rows shift.", ""]
    # ---------------- item 4
    kg = json.loads((E / "kg.json").read_text(encoding="utf-8"))
    L += ["## 4. Key guessing (N = 100 candidates per ciphertext)", "",
          "B2-Liu: 100 dialogues, `random.Random(42).sample` of the 322 with ≥ 10 turns; for each, its own ciphertext "
          "decrypted under the correct key (cand 0), the item-2 decoy key (cand 1) and 98 further wrong keys (own bit "
          "stream per key, `kg.json`); 8 turns = the first 8 turns of the same decryptions (except cand 1 = the dd8 "
          "decoy). Fit: grouped_oof on all genuine/decoy pairs of the setting; ranks by P(real), ties against the "
          "attacker. B2 / B2-ref: eval_security's built-in key guessing (each of the 478 / 322 genuine dialogues "
          "against 99 decoys drawn from the shared decoy pool), no CI. Random guessing: S@1 0.010, S@10 0.100, "
          "MRR 0.052.", ""]
    rows = []
    for s, T in TURNS.items():
        for att, an in ATT.items():
            for name in ("B2", "B2-ref"):
                r = dist[name][(dist[name]["turns"] == T) & (dist[name]["scheme"] == "B2") & (dist[name]["attacker"] == att)].iloc[0]
                rows.append({"turns": T, "attacker": an, "scheme / genuine side": f"{name} (shared pool)",
                             "n": 478 if T == 8 else 322, "S@1": f"{r.s1:.3f}", "S@10": f"{r.s10:.3f}", "MRR": f"{r.mrr:.3f}"})
            for row, lab in (("ck", "correct-key decryptions"), ("raw", "raw text")):
                r = kg["results"][f"{row}|{s}|{att}"]
                rows.append({"turns": T, "attacker": an, "scheme / genuine side": f"B2-Liu (own ciphertext; genuine = {lab})",
                             "n": r["n"], "S@1": ci(r["s1"], *r["s1_ci"]), "S@10": ci(r["s10"], *r["s10_ci"]),
                             "MRR": ci(r["mrr"], *r["mrr_ci"])})
    L += [md(pd.DataFrame(rows)), "",
          "Candidates per subset dialogue (min): " + ", ".join(sorted({str(v["candidates"]) for v in kg["results"].values()}))
          + "; fit pairs: " + ", ".join(sorted({str(v["fit_pairs"]) for v in kg["results"].values()}))
          + ". Max abs feature difference of cand 0/1 between the key-guessing and the security feature runs "
          + "(same texts, other batches): " + ", ".join(f"{k} {v:.2g}" for k, v in kg["check_max_abs_diff_cand01"].items()), ""]
    # ---------------- item 5
    L += ["## 5. FED (DialoGPT-large, conditional): decoy − genuine, 95% bootstrap CI (* = CI excludes 0)", "",
          "Genuine side = raw genuine text, reused from outputs/fed_478 / fed_t10 (`--reuse-real`), as for B2. "
          "B2-Liu: eval_fed.summarize (rng 42) on the genuine dialogues kept by D3 and the B2-Liu decoys "
          "(eval/fed.json); n = genuine / decoy.", ""]
    fed = {**{k: {T: json.loads((ROOT / v[T] / "report.json").read_text(encoding="utf-8")) for T in v} for k, v in FED.items()},
           }
    fl5 = json.loads((E / "fed.json").read_text(encoding="utf-8"))
    rows = []
    for T in (8, 10):
        for q in FED_Q:
            row = {"turns": T, "quality": q}
            for k in list(fed) + ["B2-Liu"]:
                if k == "B2-Liu":
                    b = fl5[str(T)]
                    m, lab = b["metrics"][q], f"B2-Liu (n = {b['n_genuine']} / {b['n_decoy']})"
                else:
                    b = fed[k][T]["scores"]["conditional"]["B2"]
                    m, lab = b["metrics"][q], f"{k} (n = {b['n']} / {b['n']})"
                lo, hi = m["minus_real_ci95"]
                row[lab] = f"{m['minus_real']:+.3f} [{lo:+.3f}, {hi:+.3f}]" + ("*" if lo > 0 or hi < 0 else "")
            rows.append(row)
    L += [md(pd.DataFrame(rows).fillna("–")), ""]
    # ---------------- item 6
    fl = json.loads((E / "flags.json").read_text(encoding="utf-8"))
    L += ["## 6. Model-free check (eval_dte.decoys flags): rejectable messages and dialogues (%)", "",
          "Main row: D7 adapter (Liu's own tokenization, status eom = all bits consumed). Literal row: the existing "
          "flags as they are (B2's grammar; status ≠ eom for every B2-Liu turn). B2 / B2-ref decoys: their decoy "
          "reports; B2 / B2-ref genuine correct-key decryptions: 0.0% (outputs/b2_ref/summary.md).", ""]
    rows = []
    for s, T in TURNS.items():
        for name in ("B2", "B2-ref"):
            r = json.loads((ROOT / DEC[name][T] / "report.json").read_text(encoding="utf-8"))["decoy"][0]
            rows.append({"turns": T, "set": f"{name} decoys", "messages": r["messages"], "truncated": r["truncated_pct"],
                         "non_canonical": r["non_canonical_pct"], "non_normalized": r["non_normalized_pct"],
                         "empty": r["empty_pct"], "rejectable msgs": r["rejectable_pct"],
                         "rejectable dialogues": r["dialog_rejectable_pct"]})
        for kind, lab in (("decoys", "B2-Liu decoys"), ("genuine", "B2-Liu genuine correct-key decryptions")):
            for v, vl in (("liu", "main (Liu tokenization)"), ("literal", "literal (existing flags as they are)")):
                r = fl[f"{kind}_{s}|{v}"]
                rows.append({"turns": T, "set": f"{lab}, {vl}", "messages": r["messages"], "truncated": r["truncated_pct"],
                             "non_canonical": r["non_canonical_pct"], "non_normalized": r["non_normalized_pct"],
                             "empty": r["empty_pct"], "rejectable msgs": r["rejectable_pct"],
                             "rejectable dialogues": r["dialog_rejectable_pct"]})
    L += [md(pd.DataFrame(rows)), ""]
    # ---------------- item 7
    ll = pd.read_csv(E / "length_leak.csv")
    b1 = {T: json.loads((ROOT / p / "report.json").read_text(encoding="utf-8"))["diagnostics"]["length_leak_spearman_bytes_vs_words"]
          for T, p in ((8, "outputs/b1"), (10, "outputs/b1/t10"))}
    L += ["## 7. Length leakage: Spearman correlation per message", "",
          "B2-Liu: wire bytes = 17 + ceil(L/8) (D4); genuine tokens = Liu tokenization of the genuine text; words = "
          "lexical_longrange.tokens. B1: diagnostics.length_leak_spearman_bytes_vs_words (Spearman of message bytes vs words) from outputs/b1(/t10)/report.json. "
          "B2: constant 144 bytes per message (undefined).", ""]
    rows = []
    for r in ll.itertuples(index=False):
        T = TURNS[r.setting]
        rows.append({"turns": T, "messages": r.messages, "B1 ρ(bytes, words)": b1[T], "B2": "undefined (constant)",
                     "B2-Liu ρ(wire bytes, GPT-2 tokens)": r[2], "B2-Liu ρ(L bits, GPT-2 tokens)": r[3],
                     "B2-Liu ρ(wire bytes, words)": r[4]})
    L += [md(pd.DataFrame(rows)), ""]
    # ---------------- item 8
    lm = pd.read_csv(E / "liu_metrics.csv")
    info = json.loads((E / "liu_info.json").read_text(encoding="utf-8"))
    L += ["## 8. Liu et al.'s metrics: PPL under gpt2-medium and unigram D_KL vs DailyDialog training messages", "",
          "Code of the Liu-faithful run: `b2val_ours.forward_logits` + `step_stats` NLL (full gpt2-medium softmax given "
          "<|endoftext|>), `b2val_report.ppl_block` (mean / median of per-message PPL, corpus PPL), "
          "`b2val_report.unigram` / `kl_uni` (lowercase `\\w+|[^\\w\\s]`, add-one smoothing over the joint vocabulary). "
          f"Reference: {info['train_messages']} training messages. Token ids: B2-Liu decoys and correct-key "
          "decryptions as returned by encode_saac; raw genuine text and B2 / B2-ref decoy texts in Liu's "
          "tokenization. Liu-faithful run on Shen's COVID-19 data: PPL mean 44.54, unigram D(decoy‖data) 0.96 bits.", ""]
    L += [md(lm), ""]
    # ---------------- provenance
    L += ["## Provenance, commands, runtime", "",
          "- Inputs: data/processed/dialogs_test.jsonl (FED orders outputs/fed_478, outputs/fed_t10); outputs/b2_liu/"
          "inputs (prep), encode/, aes/, decrypt/, decoys/{dd8,dd10}/, kg/shard{0,1}_of2/, fed8/, fed10/, eval/.",
          "- Comparison rows: outputs/b2_fix/{security, fed8, fed10, decoys}, outputs/genuine_check/genuine_flags.csv, "
          "outputs/b2_ref/{eval/security_full, l1, l2, l3/genuine}, outputs/b1(/t10)/report.json.", "",
          "```", "bash scripts/b2liu_lanes.sh g     # prep, encode, AES, decrypt, decoys dd8 / dd10, key guessing shard 0/2",
          "bash scripts/b2liu_lanes.sh k     # key guessing shard 1/2", "bash scripts/b2liu_lanes.sh f8    # FED 8 turns",
          "bash scripts/b2liu_lanes.sh f10   # FED 10 turns",
          "python scripts/b2liu_eval.py flags && python scripts/b2liu_eval.py features && python scripts/b2liu_eval.py security",
          "python scripts/b2liu_eval.py kg && python scripts/b2liu_eval.py liu && python scripts/b2liu_eval.py lengths",
          "python scripts/b2liu_eval.py fed",
          "python scripts/b2liu_report.py", "```", ""]
    L += lane_times(root) + [""]
    sm = root / "logs" / "smoke.md"
    if sm.exists():
        L += [sm.read_text(encoding="utf-8"), ""]
    sc = root / "logs" / "scheduling.md"
    if sc.exists():
        L += [sc.read_text(encoding="utf-8"), ""]
    rg = root / "logs" / "regression.md"
    if rg.exists():
        L += [rg.read_text(encoding="utf-8"), ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/b2_liu")
    a = p.parse_args()
    root = ROOT / a.root
    (root / "summary.md").write_text(build(root), encoding="utf-8")
    print("written", root / "summary.md")


if __name__ == "__main__":
    main()
