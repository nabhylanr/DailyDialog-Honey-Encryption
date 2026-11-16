"""outputs/genuine_check/summary.md and genuine_flags.csv from the lane outputs (scripts/genuine_check_lanes.sh).

    python scripts/genuine_check_report.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import pandas as pd  # noqa: E402

G = ROOT / "outputs" / "genuine_check"
if len(sys.argv) > 2 and sys.argv[1] == "--root":  # smoke test of the report on another folder
    G = ROOT / sys.argv[2]
SMOKE = G.name != "genuine_check"
LANES = {"dd": ["dd_B1", "dd_A1", "dd_A2", "dd_A3", "dd_A4", "dd_B2"], "c19a": ["cord19_A1", "cord19_A2"],
         "c19b": ["cord19_A4", "cord19_B2"]}
NAME = {"A1": "V1", "A2": "V2", "A3": "V3", "A4": "V4", "B1": "B1", "B2": "B2"}
SETTING = {"dd8": "DailyDialog, 8 turns", "dd10": "DailyDialog, 10 turns", "seq8": "CORD-19, sequence (8 sentences)",
           "single": "CORD-19, single message"}
PAPER = {("dd8", "A1"): 5.9, ("dd8", "A2"): 3.8, ("dd8", "A3"): 4.2, ("dd8", "A4"): 4.4, ("dd8", "B1"): 0.0, ("dd8", "B2"): 96.9,
         ("dd10", "A1"): 8.1, ("dd10", "A2"): 5.0, ("dd10", "A3"): 6.8, ("dd10", "A4"): 5.6, ("dd10", "B1"): 0.0,
         ("dd10", "B2"): 98.4, ("seq8", "A4"): 24.5}
CAUSES = ["saac_out_of_support", "capacity_seed_exhausted", "capacity_empty_interval", "over_256_tokens",
          "message_ids_error", "not_reached"]
CAUSE_LABEL = {"saac_out_of_support": "SAAC out-of-support", "capacity_seed_exhausted": "capacity > 1024 bits (seed exhausted)",
               "capacity_empty_interval": "capacity > 1024 bits (empty interval)", "over_256_tokens": "> 256 tokens",
               "message_ids_error": "other (message_ids error)", "not_reached": "not reached (after the first failure)"}
FLAGS = {"B1": ["non_normalized", "empty", "unk"]}
FLAGS_DTE = ["truncated", "non_canonical", "non_normalized", "empty"]
ALL_FLAGS = FLAGS_DTE + ["unk"]


def pct(a, b):
    return f"{100 * a / b:.1f}" if b else "–"


def decoy_file_value(setting, s):
    """(value %, source) of the decoy rejection already reported."""
    if setting in ("dd8", "dd10"):
        t10 = setting == "dd10"
        if s == "B1":
            p = "outputs/b1/t10/report.json" if t10 else "outputs/b1/report.json"
        elif s == "B2":
            p = f"outputs/b2_fix/decoys/{'dd10' if t10 else 'dd8'}/report.json"
        else:
            p = f"outputs/temperature/{'t10/' if t10 else ''}decoys_a/{s}/report.json"
        r = json.loads((ROOT / p).read_text(encoding="utf-8"))
        return float(r["decoy"][0]["dialog_rejectable_pct"]), p + " (decoy.dialog_rejectable_pct)"
    text = (ROOT / "outputs/b2_fix/cord19/summary.md").read_text(encoding="utf-8").splitlines()
    starts = [i for i, l in enumerate(text) if l.startswith("### Model-free rejection of decoys")]
    i = starts[0] if setting == "single" else starts[1]  # single-message section first, then sequence
    for l in text[i + 3:]:
        if not l.startswith("|"):
            break
        c = [x.strip() for x in l.strip("|").split("|")]
        if c[0] == s:
            return float(c[-1]), "outputs/b2_fix/cord19/summary.md (Rejectable " + ("items" if setting == "single" else "sequences") + ")"
    return None, None


def load():
    msgs, reps = [], {}
    for lane, jobs in LANES.items():
        for j in jobs:
            d = G / lane / j
            if SMOKE and not (d / "report.json").exists():
                continue
            reps[j] = json.loads((d / "report.json").read_text(encoding="utf-8"))
            m = pd.read_csv(d / "messages.csv", dtype={"dialogue": str})
            m["lane"] = lane
            msgs.append(m)
    return pd.concat(msgs, ignore_index=True), reps


def main():
    m, reps = load()
    for c in ["truncated", "non_canonical", "non_normalized", "empty", "unk", "rejectable", "exact_recovery", "encrypted_ok"]:
        if c in m:
            m[c] = m[c].map(lambda x: None if pd.isna(x) else bool(x) if not isinstance(x, str) else x == "True").astype("boolean")
    cols = ["scheme", "dataset", "setting", "turns", "dialogue", "turn", "encrypted_ok", "cause", "exact_recovery",
            "truncated", "non_canonical", "non_normalized", "empty", "unk", "rejectable", "status"]
    m[cols].to_csv(G / "genuine_flags.csv", index=False)

    L = ["# Model-free check on genuine conversations (false-rejection rate)", "",
         "Genuine = plaintext as returned by correct-key decryption. Per-turn flags are those of the decoys, computed by the "
         "same code (scripts/eval_dte.py decoys() called with the stored correct-key decryptions; B1: scripts/b1_decoys.py "
         "flags()). A dialogue is rejectable if any checked turn is. Messages that could not be encrypted never reach the "
         "check and are not counted as passes.", "",
         "- False-rejection rate (FRR) = rejectable dialogues / fully encrypted dialogues; pass rate (fully encrypted) = 100 − FRR.",
         "- Overall pass rate = fully encrypted dialogues with no flagged turn / all dialogues of the test set (dialogues "
         "not fully encrypted count as failures).",
         "- Decoy − genuine = decoy rejectable dialogues (decoy file value) − FRR, in percentage points.", ""]

    # main table
    L += ["## Main table", "",
          "| setting | scheme | dialogues | messages | not encrypted msgs | dialogues with ≥1 not encrypted | fully encrypted dialogues | "
          "messages checked | rejectable msgs (%) | rejectable dialogues (fully encrypted) | FRR (%) | pass rate, fully encrypted (%) | "
          "overall pass rate (%) | exact recovery | decoy rejectable (file, %) | decoy (paper, %) | decoy − genuine (pp) |",
          "|" + "---|" * 17]
    rows_detail, mismatches, flagtab, causetab, partial = [], [], [], [], []
    order = [("dd8", s) for s in ("A1", "A2", "A3", "A4", "B1", "B2")] + [("dd10", s) for s in ("A1", "A2", "A3", "A4", "B1", "B2")] \
        + [("seq8", s) for s in ("A1", "A2", "A4", "B2")] + [("single", s) for s in ("A1", "B2")]
    for setting, s in order:
        g = m[(m["setting"] == setting) & (m["scheme"] == s)]
        if not len(g):
            continue
        nd = g["dialogue"].nunique()
        enc = g[g["encrypted_ok"]]
        per_d = g.groupby("dialogue").agg(full=("encrypted_ok", "all"), anyflag=("rejectable", lambda x: bool(x.fillna(False).any())),
                                          anyfail=("encrypted_ok", lambda x: not x.all()))
        full = per_d[per_d["full"]]
        rej_full = int(full["anyflag"].sum())
        frr = 100 * rej_full / len(full) if len(full) else float("nan")
        overall = 100 * int((~full["anyflag"]).sum()) / nd
        exact = int(enc["exact_recovery"].sum())
        dv, dsrc = decoy_file_value(setting, s)
        pv = PAPER.get((setting, s))
        dv_r = None if dv is None else round(dv + 1e-9, 1)
        mm = pv is not None and dv_r is not None and abs(dv_r - pv) > 1e-9
        if mm:
            mismatches.append((setting, s, dv, pv, dsrc))
        L.append(f"| {SETTING[setting]} | {NAME[s]} | {nd} | {len(g)} | {len(g) - len(enc)} | {int(per_d['anyfail'].sum())} | "
                 f"{len(full)} | {len(enc)} | {int(enc['rejectable'].sum())} ({pct(int(enc['rejectable'].sum()), len(enc))}) | "
                 f"{rej_full} | {frr:.1f} | {100 - frr:.1f} | {overall:.1f} | {exact}/{len(enc)} | "
                 f"{'–' if dv is None else f'{dv:.3f}'} | {'–' if pv is None else f'{pv:.1f}'}{' **MISMATCH**' if mm else ''} | "
                 f"{'–' if dv is None else f'{dv - frr:+.1f}'} |")
        flist = FLAGS.get(s, FLAGS_DTE)
        nflags = enc[flist].fillna(False).astype(int).sum(axis=1)
        flagtab.append(f"| {SETTING[setting]} | {NAME[s]} | {len(enc)} | " + " | ".join(
            f"{int(enc[c].sum())} ({pct(int(enc[c].sum()), len(enc))})" if c in flist else "–" for c in ALL_FLAGS) +
            f" | {int((nflags > 1).sum())} | {int(enc['rejectable'].sum())} |")
        ne = g[~g["encrypted_ok"]]
        causetab.append(f"| {SETTING[setting]} | {NAME[s]} | " + " | ".join(
            f"{int((ne['cause'] == c).sum())}" for c in CAUSES) + f" | {int((ne['cause'].isna()).sum() + (~ne['cause'].isin(CAUSES) & ne['cause'].notna()).sum())} | "
            f"{len(ne)} | {ne['dialogue'].nunique()} |")
        part = per_d[~per_d["full"]]
        if len(part):
            partial.append(f"| {SETTING[setting]} | {NAME[s]} | {len(part)} | {int(part['anyflag'].sum())} | "
                           f"{int(g[g['dialogue'].isin(part.index) & g['encrypted_ok']].shape[0])} |")
        bad = enc[~enc["exact_recovery"]]
        for r in bad.itertuples():
            rows_detail.append(f"| {SETTING[setting]} | {NAME[s]} | {r.dialogue} | {r.turn} |")
    L += ["", "Flags of B1: non-normalized, empty, [unk] (no truncated / non-canonical).", ""]

    L += ["## Not encrypted (never reach the check)", "",
          "| setting | scheme | " + " | ".join(CAUSE_LABEL[c] for c in CAUSES) + " | any other | total messages | dialogues with ≥ 1 |",
          "|" + "---|" * (len(CAUSES) + 5)] + causetab + [""]
    L += ["## Partially encrypted dialogues (own row, never counted as passes)", "",
          "| setting | scheme | partial dialogues | of which with a flagged checked turn | checked messages in them |",
          "|---|---|---|---|---|"] + (partial or ["| – | – | 0 | 0 | 0 |"]) + [""]
    L += ["## Flags on checked genuine messages: count (% of checked)", "",
          "| setting | scheme | checked | truncated | non-canonical | non-normalized | empty | [unk] | messages with > 1 flag | rejectable |",
          "|---|---|---|---|---|---|---|---|---|---|"] + flagtab + [""]
    L += ["## Exact recovery mismatches (correct-key decryption ≠ plaintext)", ""]
    L += (["| setting | scheme | dialogue | turn |", "|---|---|---|---|"] + rows_detail) if rows_detail else ["None."]
    L += [""]

    L += ["## Decoy values: files vs paper", ""]
    L += [f"- **MISMATCH** {SETTING[a]} {NAME[b]}: file {c:.3f} ({e}) vs paper {d:.1f}" for a, b, c, d, e in mismatches] \
        if mismatches else ["All paper values listed equal the file values rounded to one decimal."]
    srcs = sorted({decoy_file_value(st, s)[1] for st, s in order if decoy_file_value(st, s)[1]})
    L += ["", "Sources: " + "; ".join(srcs), ""]

    # failing examples
    L += ["## Failing genuine messages (up to 10 per scheme and setting)", ""]
    anyfail = False
    for setting, s in order:
        g = m[(m["setting"] == setting) & (m["scheme"] == s) & (m["rejectable"] == True)]  # noqa: E712
        if not len(g):
            continue
        anyfail = True
        lane = g["lane"].iloc[0]
        full = pd.read_csv(G / lane / f"{g['dataset'].iloc[0]}_{s}" / "messages.csv", dtype={"dialogue": str})
        full = full[(full["setting"] == setting) & (full["rejectable"] == True)].head(10)  # noqa: E712
        L += [f"### {SETTING[setting]}, {NAME[s]}", "", "| dialogue | turn | flags | text | encoded ids vs message_ids(text) |",
              "|---|---|---|---|---|"]
        for r in full.itertuples():
            fl = [c for c in FLAGS.get(s, FLAGS_DTE) if getattr(r, c, False) is True or getattr(r, c, "") == "True"]
            ids = f"{r.ids} vs {r.message_ids if isinstance(r.message_ids, str) and r.message_ids != 'null' else getattr(r, 'message_ids_error', '')}" \
                if "non_canonical" in fl else ""
            L.append(f"| {r.dialogue} | {r.turn} | {', '.join(fl)} | {str(r.text).replace('|', '\\|')} | {ids} |")
        L.append("")
    if not anyfail:
        L += ["None: no checked genuine message is flagged.", ""]

    # checks
    L += ["## Sanity: imported flag code on 20 saved decoys per scheme (re-decoded from their seeds; B1: saved text)", "",
          "| job | setting | decoy dir | dialogs | messages | flags identical | texts identical (dialogs) |", "|---|---|---|---|---|---|---|"]
    for j, r in reps.items():
        for s in r["sanity"]:
            L.append(f"| {j} | {s['setting']} | {s['decoy_dir']} | {s['dialogs']} | {s['messages']} | "
                     f"{s['messages_flags_identical']}/{s['messages']} | {s.get('dialogs_text_identical', '– (text input)')} |")
    L += ["", "## Shortcut check (DailyDialog V schemes): 5 of the 322 dialogues encrypted directly at 8 turns vs the first "
          "8 turns of the 10-turn run (decrypted text, ids, status, all flags)", "", "| job | dialogues | messages | identical |",
          "|---|---|---|---|"]
    for j, r in reps.items():
        if r.get("shortcut"):
            sc = r["shortcut"]
            L.append(f"| {j} | {', '.join(sc['dialogs'])} | {sc['messages']} | {sc['identical']} |")
    b1 = reps["dd_B1"]["decryption_checks"] if "dd_B1" in reps else {}
    L += ["", "## B1 decryptions", "",
          "Source: outputs/b1{,/t10}/progress.jsonl, candidate 0 = correct-key decryption (batch 1, as at encryption). "
          "outputs/b1/real_b1.jsonl holds the B1-normalized plaintext, not the decryption; it is used as the reference.", "",
          "| setting | dialogues | messages | candidate 0 = real_b1 (dialogues) | round_trip true (messages) |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['dialogs']} | {v['messages']} | {v['candidate0_equals_real_b1']} | {v['round_trip_messages_true']} |" for k, v in b1.items()]

    # settings and runtime
    L += ["", "## Settings and data", "",
          "| job | model | adapter | T | seed bits | SAAC δ | top-k | encoding | minutes (enc/dec) | minutes (total) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for j, r in reps.items():
        if j == "dd_B1":
            L.append(f"| {j} | ELECTRA-base generator, K = 5 (stored run) | – | – | – | – | – | stored | – | {r['minutes']:.1f} |")
            continue
        c, d = r["config"], r["config"]["dte"]
        L.append(f"| {j} | {c['model']} | {c['adapter'] or '–'} | {d['temperature']} | {d['seed_bits']} | {d['saac_delta'] or '–'} | "
                 f"{d['saac_topk']} | {'per message' if r['per_message'] else 'encode_prefix / decode_dialog'} | "
                 f"{r['minutes_encrypt_decrypt']:.1f} | {r['minutes']:.1f} |")
    L += ["", "- DailyDialog: the 478 test dialogues with ≥ 8 turns (real ids of outputs/fed_478/scores_conditional.csv), text "
          "from data/processed/dialogs_test.jsonl; 10 turns: the 322 with ≥ 10 turns (all inside the 478). V schemes encrypt "
          "the 322 at 10 turns and use their first 8 turns for the 8-turn setting; the other 156 are encrypted at 8 turns.",
          "- CORD-19: data/processed/cord19/dialogs_test.jsonl (478 abstracts × 8 sentences) and single_test.jsonl (1,000 sentences); "
          "T* from outputs/cord19/seed_bits.json.",
          "- k = 2, max entities 10, spaCy extractor, max 256 tokens, precision 32, min range 16 bits, rng seed 42 (seed choice "
          "inside the interval only).",
          "- Lane runtimes: outputs/genuine_check/<lane>/logs/lane.log.", "",
          "## Commands", "", "```",
          "bash scripts/genuine_check_lanes.sh dd     # B1, DailyDialog A1-A4, B2",
          "bash scripts/genuine_check_lanes.sh c19a   # CORD-19 A1, A2",
          "bash scripts/genuine_check_lanes.sh c19b   # CORD-19 A4, B2",
          "python scripts/genuine_check_report.py", "```", ""]
    lanes = []
    for lane in LANES:
        if SMOKE and not (G / lane / "logs" / "lane.log").exists():
            continue
        log = (G / lane / "logs" / "lane.log").read_text(encoding="utf-8").splitlines()
        lanes.append(f"| {lane} | {log[0][1:20]} | {log[-1][1:20]} |")
    L += ["| lane | start | end |", "|---|---|---|"] + lanes + [""]
    (G / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {G / 'summary.md'} ({len(L)} lines)")


if __name__ == "__main__":
    main()
