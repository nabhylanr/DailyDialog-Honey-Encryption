"""Check that B2's SAAC rejections on CORD-19 are genuine (outputs/cord19/capacity/b2.csv), not a pipeline bug.

1. For --n rejected validation messages (seed 42): replays the DTE loop (gpt2-medium, BOS prompt, MessageVocab mask,
   SAAC delta = 0.01, top-k 50) and prints the first message token outside the truncated set: position, rank among
   the allowed tokens, probability (full softmax and renormalized over the allowed tokens), truncation size and the
   kept mass at that step.
2. Tokenization: the B2 prompt and the first message tokens of CORD-19 and DailyDialog messages come from the same
   code path (DialogueState B2 prompt, DTE.message_ids of " {text}\\n").
3. Reproduces the DailyDialog support rate of outputs/runs/eval_b2_saac (30 validation dialogs, seed 42) with the
   same check as cord19_capacity.py, so the 3.3% and the CORD-19 rate are measured identically.
4. Rejection rate on CORD-19 validation by sentence position (1st vs 2-8) and by length (words).

Writes outputs/cord19/capacity/saac_check.{json,md}.
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dte import DTE, CapacityError, DTEConfig, HFCausalLM, OutOfSupportError, saac_mask, set_deterministic
set_deterministic()

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

import sft
from context import DialogueState, variants
from cord19 import DATA_DIR, OUT_DIR
from dailydialog import PROCESSED_DIR as DD_DIR
from lora import load_model

OUT = OUT_DIR / "capacity"
DELTA, TOPK = 0.01, 50


def first_rejection(dte, prompt, text):
    ids = dte.message_ids(text)
    logits = dte.lm.start(prompt)
    for pos, t in enumerate(ids):
        mask = dte.vocab.mask(pos)
        keep = saac_mask(logits, mask, DELTA, TOPK)
        if not keep[t]:
            x = logits.astype(np.float64)
            p_full = np.exp(x - x.max())
            p_full /= p_full.sum()
            p_allowed = np.where(mask, p_full, 0)
            p_allowed /= p_allowed.sum()
            rank = int((p_allowed > p_allowed[t]).sum()) + 1
            kept_mass = float(p_allowed[keep].sum())
            return {"text": text, "n_tokens": len(ids), "pos": pos, "token": dte.tok.decode([t]),
                    "context": dte.tok.decode(ids[:pos]), "rank": rank, "p_full": float(p_full[t]),
                    "p_allowed": float(p_allowed[t]), "truncation_size": int(keep.sum()),
                    "kept_mass": kept_mass, "allowed_size": int(mask.sum())}
        logits = dte.lm.step(t)
    return None


def support_rate(dte, prompt, texts):
    ok = 0
    for text in texts:
        try:
            dte.encode(prompt, text, random.Random(0))
            ok += 1
        except OutOfSupportError:
            pass
    return ok, len(texts)


def main():
    tok = AutoTokenizer.from_pretrained("gpt2-medium")
    model = load_model("gpt2-medium")
    cfg = DTEConfig(saac_delta=DELTA)
    bits = -(-(cfg.max_tokens * (cfg.precision + 1) + cfg.min_range_bits) // 8) * 8
    dte = DTE(HFCausalLM(model), tok, DTEConfig(seed_bits=bits, saac_delta=DELTA, saac_topk=TOPK))
    prompt = DialogueState(variants()["B2"], tok).prompt_ids()

    # CORD-19 validation texts and the B2 capacity results
    sft.PROCESSED_DIR = DATA_DIR
    val = {d["id"]: d["utterances"] for d in sft.load_dialogs("validation")}
    b2 = pd.read_csv(OUT / "b2.csv")
    b2["text"] = [val[d][t] for d, t in zip(b2["dialog"], b2["turn"])]
    b2["words"] = b2["text"].str.split().str.len()
    b2["rejected"] = b2["status"] == "out_of_support"

    rej = b2[b2["rejected"]].sample(10, random_state=42)
    examples = [first_rejection(dte, prompt, t) for t in rej["text"]]

    # DailyDialog: same prompt and tokenization path; reproduce eval_b2_saac's support rate
    sft.PROCESSED_DIR = DD_DIR
    dd_sample = random.Random(42).sample(sft.load_dialogs("validation"), 30)
    dd_texts = [u for d in dd_sample for u in d["utterances"]]
    dd_ok, dd_n = support_rate(dte, prompt, dd_texts)
    tok_check = {"b2_prompt_ids": prompt, "bos_is_endoftext": tok.decode(prompt) == "<|endoftext|>",
                 "examples": [{"source": src, "text": t, "first_tokens": tok.convert_ids_to_tokens(dte.message_ids(t)[:4]),
                               "first_starts_with_space": tok.convert_ids_to_tokens(dte.message_ids(t)[:1])[0].startswith("Ġ")}
                              for src, t in [("cord19", x) for x in rej["text"][:3]] + [("dailydialog", x) for x in dd_texts[:3]]]}
    all_space = all(tok.convert_ids_to_tokens(dte.message_ids(t)[:1])[0].startswith("Ġ") for t in list(b2["text"]) + dd_texts)

    bins = pd.cut(b2["words"], [7, 12, 17, 22, 27, 32, 40], labels=["8-12", "13-17", "18-22", "23-27", "28-32", "33-40"])
    by_len = b2.groupby(bins, observed=True)["rejected"].agg(["size", "mean"])
    by_pos = b2.groupby(np.where(b2["turn"] == 0, "1st", "2-8"))["rejected"].agg(["size", "mean"])
    by_turn = b2.groupby(b2["turn"] + 1)["rejected"].agg(["size", "mean"])
    res = {"examples": examples, "tokenization": tok_check, "all_first_tokens_start_with_space": all_space,
           "dailydialog_reproduced": {"messages": dd_n, "in_support": dd_ok, "rejected_pct": 100 * (1 - dd_ok / dd_n),
                                      "reference": "outputs/runs/eval_b2_saac: 96.7% in support of 212"},
           "cord19_validation": {"messages": len(b2), "rejected": int(b2["rejected"].sum()),
                                 "rejected_pct": 100 * b2["rejected"].mean()},
           "by_position": {k: {"messages": int(r["size"]), "rejected_pct": 100 * r["mean"]} for k, r in by_pos.iterrows()},
           "by_turn": {int(k): {"messages": int(r["size"]), "rejected_pct": 100 * r["mean"]} for k, r in by_turn.iterrows()},
           "by_words": {str(k): {"messages": int(r["size"]), "rejected_pct": 100 * r["mean"]} for k, r in by_len.iterrows()}}
    (OUT / "saac_check.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    L = ["# SAAC (B2) rejection check", "",
         f"CORD-19 validation: {res['cord19_validation']['rejected']} of {len(b2)} messages rejected "
         f"({res['cord19_validation']['rejected_pct']:.1f}%). DailyDialog reproduced with the same check: "
         f"{dd_n - dd_ok} of {dd_n} rejected ({res['dailydialog_reproduced']['rejected_pct']:.1f}%; eval_b2_saac: 3.3% of 212).",
         f"B2 prompt ids {prompt} (<|endoftext|>: {tok_check['bos_is_endoftext']}); every first message token starts "
         f"with a space (Ġ): {all_space}.", "",
         "## First token outside the SAAC support (10 rejected validation messages, seed 42)", "",
         "| Message | Pos | Token | Rank | p (full) | p (allowed) | Truncation size | Kept mass |", "|---|---|---|---|---|---|---|---|"]
    for e in examples:
        L.append(f"| {e['context']}**{e['token']}**… | {e['pos']} | `{e['token']}` | {e['rank']} | {e['p_full']:.2e} | "
                 f"{e['p_allowed']:.2e} | {e['truncation_size']} | {e['kept_mass']:.4f} |")
    L += ["", "## Rejection rate by sentence position", "", "| Position | Messages | Rejected % |", "|---|---|---|"]
    L += [f"| {k} | {v['messages']} | {v['rejected_pct']:.1f} |" for k, v in res["by_position"].items()]
    L += ["", "| Sentence | Messages | Rejected % |", "|---|---|---|"]
    L += [f"| {k} | {v['messages']} | {v['rejected_pct']:.1f} |" for k, v in res["by_turn"].items()]
    L += ["", "## Rejection rate by length", "", "| Words | Messages | Rejected % |", "|---|---|---|"]
    L += [f"| {k} | {v['messages']} | {v['rejected_pct']:.1f} |" for k, v in res["by_words"].items()]
    (OUT / "saac_check.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(json.dumps(tok_check, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
