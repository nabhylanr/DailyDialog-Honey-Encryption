"""CORD-19 genuine-side perplexity and D_KL on the B2 encryptable subset (cord19_eval.nll_per_message, ppl_stats, kl_both).

    python scripts/b2sub_cord19_ppl.py

Message sets (genuine texts of data/processed/cord19): all 3,824 sequence messages (reproduction of the stored part1
"real" row), the 440 messages of the 55 subset sequences, all 1,000 single sentences, the 699 subset single sentences.
GPT-2 medium and large as in cord19_eval.part1; D_KL against the train unigram counts as there.
Writes outputs/b2_subset/cord19_ppl/part1_genuine.csv.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import b2sub_common as C  # noqa: E402
import cord19_eval as ce  # noqa: E402
import sft  # noqa: E402
from cord19 import DATA_DIR, use_cord19  # noqa: E402
from lexical_longrange import tokens  # noqa: E402


def main():
    use_cord19()
    out = C.OUT / "cord19_ppl"
    out.mkdir(parents=True, exist_ok=True)
    seq = [(d["id"], d["utterances"]) for d in sft.load_dialogs("test")]
    with open(DATA_DIR / "single_test.jsonl", encoding="utf-8") as f:
        single = [(r["id"], r["text"]) for r in map(json.loads, f)]
    sseq, ssin = C.subset_ids("seq8"), C.subset_ids("single")
    msgs = {"seq_all": [u for _, us in seq for u in us], "seq_subset": [u for i, us in seq if i in sseq for u in us],
            "single_all": [t for _, t in single], "single_subset": [t for i, t in single if i in ssin]}
    ref = pd.Series([w for d in sft.load_dialogs("train") for u in d["utterances"] for w in tokens(u)]).value_counts()
    rows = {k: {"messages": len(v), **ce.kl_both(v, ref)} for k, v in msgs.items()}
    for name, label in (("gpt2-medium", "medium"), ("gpt2-large", "large")):
        tok = AutoTokenizer.from_pretrained(name)
        lm = AutoModelForCausalLM.from_pretrained(name).to("cuda").eval()
        for k, v in msgs.items():
            rows[k] |= {f"{label}_{m}": x for m, x in ce.ppl_stats(ce.nll_per_message(lm, tok, v, "cuda")).items()}
        del lm
        torch.cuda.empty_cache()
        print(f"{name} done", flush=True)
    df = pd.DataFrame(rows).T.rename_axis("set")
    df.to_csv(out / "part1_genuine.csv")
    print(df.to_string())


if __name__ == "__main__":
    main()
