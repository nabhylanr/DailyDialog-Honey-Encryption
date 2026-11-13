"""Merge the two 8-turn B2 decoy parts and check every new B2 decoy set for special tokens.

    python scripts/b2fix_merge.py merge   # outputs/b2_fix/decoys/dd8/{decoys.jsonl, decoy.csv, report.json}
    python scripts/b2fix_merge.py check   # outputs/b2_fix/decoys/special_tokens.json

merge: as scripts/merge_fed_478.py, the 178 extra dialogs (seed 1042) follow the 300 main ones (seed 42) with their
"dialog" shifted by 300; decoy.csv is merged the same way and report.json carries eval_dte.py's decoy summary
recomputed over the 478 dialogs (the input of eval_security.level0).
check: every special or added token string of the GPT-2 and Qwen tokenizers, and any "<|...|>" pattern, in the decoy
texts. The texts are DTE.text_of(ids) = tokenizer.decode without skip_special_tokens, so a decoded special id appears
as its literal string; the text check therefore also covers ids.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "outputs" / "b2_fix" / "decoys"
N_OLD = 300
SETS = {"DailyDialog 8 turns": D / "dd8", "DailyDialog 10 turns": D / "dd10", "CORD-19 sequence": D / "cord19_seq/B2",
        "CORD-19 single": D / "cord19_single/B2"}


def summary(decoy):
    g = decoy.groupby("variant")
    return pd.DataFrame({
        "messages": g.size(),
        **{f"{c}_pct": g[c].mean() * 100 for c in ("truncated", "non_canonical", "non_normalized", "empty", "rejectable")},
        "dialog_rejectable_pct": decoy.groupby(["variant", "dialog"])["rejectable"].any().groupby("variant").mean() * 100,
        "decoy_tokens_mean": g["n_tokens"].mean(),
    }).round(3).reset_index().to_dict("records")  # as eval_dte.records


def merge():
    out = D / "dd8"
    out.mkdir(parents=True, exist_ok=True)
    main, extra = D / "dd8_main", D / "dd8_extra"
    rows = [json.loads(l) for l in (main / "decoys.jsonl").read_text(encoding="utf-8").splitlines()]
    more = [json.loads(l) for l in (extra / "decoys.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 300 and len(more) == 178 and all(int(r["dialog"]) < N_OLD for r in rows)
    for r in more:
        r["dialog"] = int(r["dialog"]) + N_OLD
    (out / "decoys.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows + more),
                                      encoding="utf-8")
    a, b = pd.read_csv(main / "decoy.csv"), pd.read_csv(extra / "decoy.csv")
    b["dialog"] += N_OLD
    dc = pd.concat([a, b], ignore_index=True)
    dc.to_csv(out / "decoy.csv", index=False)
    cfg = {p.name: json.loads((p / "report.json").read_text(encoding="utf-8"))["config"] for p in (main, extra)}
    (out / "report.json").write_text(json.dumps({"config": cfg, "decoy": summary(dc), "merged_from": list(cfg)},
                                                indent=2, default=float), encoding="utf-8")
    print(f"{out}: {len(rows)} + {len(more)} dialogs, {len(dc)} messages")


def check():
    from transformers import AutoTokenizer
    specials = set()
    for m in ("gpt2-medium", "Qwen/Qwen2.5-0.5B"):
        t = AutoTokenizer.from_pretrained(m)
        specials |= {str(v) for v in t.added_tokens_decoder.values()} | set(t.all_special_tokens)
    generic = re.compile(r"<\|[^<>|\s]{1,40}\|>")
    res = {}
    for name, d in SETS.items():
        nd = nm = hd = hm = 0
        for r in map(json.loads, open(d / "decoys.jsonl", encoding="utf-8")):
            nd += 1
            h = [u for u in r["utterances"] if any(s in u for s in specials) or generic.search(u)]
            nm += len(r["utterances"])
            hm += len(h)
            hd += bool(h)
        res[name] = {"dialogs": nd, "dialogs_with_special": hd, "messages": nm, "messages_with_special": hm}
    res["special_strings_checked"] = len(specials)
    (D / "special_tokens.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    {"merge": merge, "check": check}[sys.argv[1]]()
