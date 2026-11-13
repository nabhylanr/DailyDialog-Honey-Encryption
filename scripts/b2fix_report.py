"""outputs/b2_fix/summary.md: every B2 number of the earlier summaries, old value, new value and difference.

    python scripts/b2fix_report.py

Markdown summaries are compared table by table: tables are paired by their heading path and position under it, cells
by row label and column name (sample sizes "(n=...)" stripped). A cell is a B2 number if its row label starts with
"B2" or its column name contains "B2"; tables under a heading that names B2 are taken whole. Δ = new − old of the first
number in the cell (the point estimate) and, for FED cells "mean (delta [CI])", of the delta.
"""
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"
N = O / "b2_fix"
NUM = re.compile(r"[-+−]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def num(s):
    m = NUM.search(s.replace("−", "-"))
    return float(m.group()) if m else None


def paren(s):
    i = s.find("(")
    return num(s[i:]) if i >= 0 else None


def clean(s):
    return re.sub(r"\s*\(n=\d+\)", "", s.replace("**", "")).strip()


def tables(path):
    """[(heading path, index under it, header, rows)] of a markdown file."""
    out, heads, cur, k = [], {}, None, {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^(#+)\s+(.*)", line)
        if m:
            lvl = len(m.group(1))
            heads = {l: h for l, h in heads.items() if l < lvl} | {lvl: m.group(2).strip()}
            cur = None
            continue
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cur is None:
                hp = " / ".join(heads[l] for l in sorted(heads))
                k[hp] = k.get(hp, -1) + 1
                cur = (hp, k[hp], [clean(c) for c in cells], [])
                out.append(cur)
            elif not set(line.replace("|", "").strip()) <= set("-: "):
                cur[3].append(cells)
        else:
            cur = None
    return out


def compare(old, new, only=None, whole=("(B2)",)):
    """Rows (table, row, column, old, new, Δ, Δ delta) for every B2 cell present in both summaries."""
    nt = {(hp, i): (h, r) for hp, i, h, r in tables(new)}
    rows = []
    for hp, i, h, r in tables(old):
        if only and not any(o in hp for o in only):
            continue
        if (hp, i) not in nt:
            rows.append({"table": hp, "row": "(table missing in new summary)", "column": "", "old": "", "new": "",
                         "Δ": None, "Δ delta": None})
            continue
        nh, nr = nt[hp, i]
        nmap = {clean(x[0]): x for x in nr}
        take_all = any(w in hp for w in whole)
        for cells in r:
            key = clean(cells[0])
            b2row = key.startswith("B2") or take_all
            for j, col in enumerate(h[1:], 1):
                if not (b2row or "B2" in col) or j >= len(cells):
                    continue
                if col not in nh or key not in nmap:
                    rows.append({"table": hp, "row": key, "column": col, "old": cells[j], "new": "(missing)",
                                 "Δ": None, "Δ delta": None})
                    continue
                occ = h[:j].count(col)  # repeated column names (e.g. S@1 per attacker): k-th occurrence
                idx = [q for q, c in enumerate(nh) if c == col]
                if occ >= len(idx):
                    continue
                nv = nmap[key][idx[occ]]
                a, b = num(cells[j]), num(nv)
                pa, pb = paren(cells[j]), paren(nv)
                rows.append({"table": hp, "row": key, "column": col, "old": cells[j], "new": nv,
                             "Δ": None if a is None or b is None else b - a,
                             "Δ delta": None if pa is None or pb is None else pb - pa})
    return rows


def non_b2(old, new):
    """(cells compared, differing cells) over the cells that are not B2 numbers, in tables present in both files."""
    nt = {(hp, i): (h, r) for hp, i, h, r in tables(new)}
    n, diff = 0, []
    for hp, i, h, r in tables(old):
        if (hp, i) not in nt or "(B2)" in hp:
            continue
        nh, nr = nt[hp, i]
        nmap = {clean(x[0]): x for x in nr}
        for cells in r:
            key = clean(cells[0])
            if key.startswith("B2") or key not in nmap:
                continue
            for j, col in enumerate(h[1:], 1):
                if "B2" in col or j >= len(cells):
                    continue
                idx = [q for q, c in enumerate(nh) if c == col]
                occ = h[:j].count(col)
                if occ >= len(idx) or idx[occ] >= len(nmap[key]):
                    continue
                n += 1
                if cells[j] != nmap[key][idx[occ]]:
                    diff.append(f"{hp[-60:]} | {key} | {col}: {cells[j]} → {nmap[key][idx[occ]]}")
    return n, diff


def md(rows, delta_col=False):
    if not rows:
        return ["(no B2 cells)", ""]
    cols = ["table", "row", "column", "old", "new", "Δ"] + (["Δ delta"] if delta_col else [])
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        f = lambda v: "" if v is None else (f"{v:+.4f}" if isinstance(v, float) else str(v).replace("|", "\\|"))
        L.append("| " + " | ".join(f(r[c]) for c in cols) + " |")
    return L + [""]


def advantage_rows():
    """Old: outputs/security/adversarial_advantage.csv (T = 1); new: outputs/b2_fix/security/distinguish.csv."""
    old = pd.read_csv(O / "security/adversarial_advantage.csv")
    old = old[(old["T"] == "T=1") & (old["scheme"] == "B2")]
    new = pd.read_csv(N / "security/distinguish.csv")
    new = new[new["scheme"] == "B2"]
    out = []
    for _, o in old.iterrows():
        n = new[(new["turns"] == o["turns"]) & (new["attacker"] == o["attacker"])].iloc[0]
        for k in ("auc", "ba", "adv", "adv_max"):
            ci = (lambda r: f" [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]" if k + "_lo" in r and not pd.isna(r[k + "_lo"])
                  else "")
            out.append({"table": f"{int(o['turns'])} turns", "row": o["attacker"], "column": k,
                        "old": f"{o[k]:.3f}{ci(o)}", "new": f"{n[k]:.3f}{ci(n)}", "Δ": float(n[k] - o[k]),
                        "Δ delta": None})
    return out


def json_rows(old, new, pick, label):
    a, b = pick(json.loads(Path(old).read_text(encoding="utf-8"))), pick(json.loads(Path(new).read_text(encoding="utf-8")))
    return [{"table": label, "row": k, "column": "", "old": a.get(k), "new": b.get(k),
             "Δ": (b[k] - a[k]) if isinstance(a.get(k), (int, float)) and isinstance(b.get(k), (int, float)) else None,
             "Δ delta": None} for k in a]


def main():
    proof = N / "proof"
    mc = json.loads((proof / "masks_compare.json").read_text(encoding="utf-8"))
    a4 = json.loads((proof / "a4_redecode_compare.json").read_text(encoding="utf-8"))
    rec = json.loads((proof / "recovery_a" / "report.json").read_text(encoding="utf-8"))
    sp = json.loads((N / "decoys/special_tokens.json").read_text(encoding="utf-8"))
    L = ["# B2 special-token fix: old vs new B2 numbers", "",
         "Fix: src/dte.py MessageVocab excludes tokenizer.all_special_ids and added tokens from the body, terminal and "
         "first-token sets. Old = the earlier summaries; new = the same scripts on B2 decoys regenerated with the "
         "fixed mask (same seeds and settings), real side reused. Δ = new − old of the point estimate (first number of "
         "a cell; for FED cells also of the delta to real). CIs as printed by each summary.", "",
         "## Proof that the proposed scheme is unchanged", "",
         "| check | result |", "|---|---|"]
    for k, v in mc.items():
        L.append(f"| MessageVocab {k} | identical {v['identical']}; {v['before']} → {v['after']} ids; removed "
                 f"{v['removed']}; added {v['added']} |")
    L += [f"| A4 T* decoys (DailyDialog, 8 turns, seed 42, T 0.922), first 20 re-decoded | {a4['identical']}/{a4['n']} "
          "identical to outputs/temperature/decoys_a/A4 |"]
    L += [f"| exact recovery {r['variant']} (5 test dialogs, {r['messages']} messages) | {r['exact_recovery_pct']:.1f}%; "
          f"fresh process {rec['cross_process_identical'][r['variant']]} |" for r in rec["exact_recovery"]]
    L += ["", "## Special tokens in the new B2 decoys", "", "| set | dialogs | with special | messages | with special |",
          "|---|---|---|---|---|"]
    L += [f"| {k} | {v['dialogs']} | {v['dialogs_with_special']} | {v['messages']} | {v['messages_with_special']} |"
          for k, v in sp.items() if isinstance(v, dict)]
    L += ["", f"Strings checked: {sp['special_strings_checked']} special/added tokens of GPT-2 and Qwen2.5 plus any "
          "\"<|...|>\". Decoy texts are decoded without skip_special_tokens, so a decoded special id would appear as "
          "its literal string.", ""]

    sec = [("DailyDialog 8 turns", "8 turns", O / "fed_478/summary.md", N / "fed8/summary.md"),
           ("DailyDialog 10 turns", "10 turns", O / "fed_t10/summary.md", N / "fed10/summary.md")]
    for title, h, fo, fn in sec:
        L += [f"## {title}", "", "### FED (eval_fed.py; old outputs/" + fo.parent.name + ")", ""]
        L += md(compare(fo, fn), delta_col=True)
        L += ["### Security (eval_security.py; old outputs/security/summary.md)", ""]
        L += md(compare(O / "security/summary.md", N / "security/summary.md", only=[h]))
        L += ["### Adversarial advantage (old outputs/security/adversarial_advantage.csv, T = 1; new "
              "outputs/b2_fix/security/distinguish.csv)", ""]
        L += md([r for r in advantage_rows() if r["table"] == h])
        L += ["### Lexical long-range (lexical_longrange.py; old outputs/length_analysis/lexical.md)", ""]
        L += md(compare(O / "length_analysis/lexical.md", N / "lexical/lexical.md", only=[h]))
        L += ["### B1 comparison rows (eval_b1.py; old outputs/b1/summary.md, new outputs/b2_fix/b1/summary.md)", ""]
        L += md(compare(O / "b1/summary.md", N / "b1/summary.md", only=[h]), delta_col=True)
    L += ["### DailyDialog B2 exact recovery, SAAC support, capacity (old outputs/runs/eval_b2_saac, validation)", ""]
    pick = lambda r: {**{f"recovery {k}": v for k, v in r["exact_recovery"][0].items() if k != "variant"},
                      "cross_process_identical": r["cross_process_identical"]["B2"],
                      **{f"saac {k}": v for k, v in r["saac_support"]["B2"].items()},
                      **{f"capacity {k}": v for k, v in r["capacity"][0].items() if k != "variant"},
                      **{f"decoy {k}": v for k, v in r["decoy"][0].items() if k != "variant"}}
    L += md(json_rows(O / "runs/eval_b2_saac/report.json", N / "runs/eval_b2_saac/report.json", pick, "eval_b2_saac"))
    L += ["## CORD-19 (cord19_eval.py; old outputs/cord19/summary.md, new outputs/b2_fix/cord19/summary.md)", ""]
    L += md(compare(O / "cord19/summary.md", N / "cord19/summary.md"), delta_col=True)
    L += ["## Reproduction check: cells that are not B2 numbers (A1-A4, B1, real), old vs new summary", "",
          "| summaries | cells compared | differing |", "|---|---|---|"]
    detail = []
    for a, b in ((O / "security/summary.md", N / "security/summary.md"), (O / "fed_478/summary.md", N / "fed8/summary.md"),
                 (O / "fed_t10/summary.md", N / "fed10/summary.md"),
                 (O / "length_analysis/lexical.md", N / "lexical/lexical.md"), (O / "b1/summary.md", N / "b1/summary.md"),
                 (O / "cord19/summary.md", N / "cord19/summary.md")):
        n, d = non_b2(a, b)
        L.append(f"| {a.relative_to(O)} vs {b.relative_to(O)} | {n} | {len(d)} |")
        detail += d
    L += [""] + [f"- {x}" for x in detail[:40]] + ([""] if detail else [])
    L += ["## Real side: B2 real-dialog features recomputed vs stored (max |new − old| over matched dialogs)", "",
          "S1/S2 do not depend on the scheme; S4 for B2 uses MessageVocab, so the fixed mask can change it.", "",
          "| run | real rows old / new / matched | " + " | ".join(f"{c}" for c in ("words", "logppl", "bits_per_msg",
                                                                                 "bits_per_token", "fallback_tokens")) + " |",
          "|---|---|---|---|---|---|---|"]
    for name, p in (("DailyDialog (8 + 10 turns)", N / "security/real_side_check.json"),
                    ("CORD-19 (sequence + single)", N / "cord19/eval/real_side_check.json")):
        c = json.loads(p.read_text(encoding="utf-8"))
        L.append(f"| {name} | {c['real_rows_old']} / {c['real_rows_new']} / {c['matched']} | " + " | ".join(
            f"{c['max_abs_diff_' + k]:.3g}" for k in ("words", "logppl", "bits_per_msg", "bits_per_token",
                                                      "fallback_tokens")) + " |")
    s1max = {p: max(v for k, v in json.loads(p.read_text(encoding="utf-8")).items() if k.startswith("max_abs_diff_")
                    and k[13:] in ("words", "distinct_1", "distinct_2", "question", "word_len", "punct"))
             for p in (N / "security/real_side_check.json", N / "cord19/eval/real_side_check.json")}
    L += ["", "Max |Δ| over all six S1 features: " + ", ".join(f"{p.parent.name} {v:.3g}" for p, v in s1max.items()), ""]
    (N / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
