"""CORD-19 COVID-19 subset -> data/processed/cord19/ in the DailyDialog processed format (src/cord19.py).

Stages, each skipped when its output exists:
  filter   metadata.csv -> covid_abstracts.jsonl.gz: abstract present, published >= 2020, COVID-19 / SARS-CoV-2 /
           2019-nCoV in title or abstract (case-insensitive), English (heuristic), deduplicated by abstract text.
           Also records the size and SHA-256 of metadata.csv (raw_file.json).
  split    Abstracts in a seed-42 shuffled order are sentence-split with spaCy (en_core_web_sm parser) and cleaned
           (section labels, DailyDialog normalize, 8-40 words, DTE token grammar under the Qwen2.5 and GPT-2
           tokenizers). An abstract is eligible if it has 8 consecutive kept sentences; the first such window is its
           sequence. Eligible abstracts are taken until the split sizes are filled, then shuffled and split by abstract.
           Writes dialogs_{split}.jsonl, single_test.jsonl (1,000 single messages) and sentence_log.json.
  graph    Cached spaCy facts per turn, graph/spacy_{split}.jsonl (input of LoRA training with context dropout).
  report   outputs/cord19/data_report.{json,md}.

    python scripts/cord19_prepare.py
"""
import gzip
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from cord19 import (DATA_DIR, MAX_WORDS, MIN_WORDS, N_SINGLE, OUT_DIR, RAW_DIR, TURNS, URL, check_disk, clean_sentence,
                    is_covid, is_english, prepare_abstract, split_sizes, year)
from dte import DTE, MessageVocab
from graph import EXTRACTORS

RAW = RAW_DIR / "metadata.csv"
SUBSET = DATA_DIR / "covid_abstracts.jsonl.gz"
SPLIT_ORDER = ("train", "attack_train", "validation", "test")
TOKENIZERS = {"qwen": "Qwen/Qwen2.5-0.5B", "gpt2": "gpt2-medium"}  # gpt2-large shares the gpt2 tokenizer (checked)
SEED = 42


def log(s):
    print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- filter

def filter_stage():
    from spacy.lang.en.stop_words import STOP_WORDS
    raw_info = DATA_DIR / "raw_file.json"
    if not raw_info.exists():
        raw_info.write_text(json.dumps({"url": URL, "bytes": RAW.stat().st_size, "sha256": sha256(RAW)}, indent=2),
                            encoding="utf-8")
    funnel = {"rows": 0, "with_abstract": 0, "year_ge_2020": 0, "covid_mention": 0, "english": 0, "deduplicated": 0}
    seen, kept = set(), []
    cols = ["cord_uid", "title", "abstract", "publish_time", "source_x", "doi"]
    for chunk in pd.read_csv(RAW, usecols=cols, dtype=str, chunksize=100_000, keep_default_na=False):
        for r in chunk.itertuples(index=False):
            funnel["rows"] += 1
            ab = prepare_abstract(r.abstract or "")
            if not ab:
                continue
            funnel["with_abstract"] += 1
            y = year(r.publish_time)
            if y is None or y < 2020:
                continue
            funnel["year_ge_2020"] += 1
            if not is_covid(r.title, ab):
                continue
            funnel["covid_mention"] += 1
            if not is_english(ab, STOP_WORDS):
                continue
            funnel["english"] += 1
            if ab in seen:
                continue
            seen.add(ab)
            funnel["deduplicated"] += 1
            kept.append({"cord_uid": r.cord_uid, "title": r.title, "abstract": ab, "publish_time": r.publish_time,
                         "source": r.source_x, "doi": r.doi})
        log(f"filter: {funnel['rows']} rows read, {len(kept)} kept")
    with gzip.open(SUBSET, "wt", encoding="utf-8") as f:
        for k in kept:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
    (DATA_DIR / "funnel.json").write_text(json.dumps(funnel, indent=2), encoding="utf-8")
    log(f"filter done: {funnel}")


# ---------------------------------------------------------------- split

def grammar_checkers():
    """Per tokenizer, DTE.message_ids itself (round trip + MessageVocab grammar), without loading a model."""
    out = {}
    for name, model in TOKENIZERS.items():
        tok = AutoTokenizer.from_pretrained(model)
        d = DTE.__new__(DTE)
        d.tok, d.vocab = tok, MessageVocab(tok, max(len(tok), tok.vocab_size))
        out[name] = d
    if AutoTokenizer.from_pretrained("gpt2-large").get_vocab() != out["gpt2"].tok.get_vocab():
        sys.exit("gpt2-large and gpt2-medium tokenizers differ")
    return out


def split_stage():
    import spacy
    with gzip.open(SUBSET, "rt", encoding="utf-8") as f:
        abstracts = [json.loads(l) for l in f]
    random.Random(SEED).shuffle(abstracts)
    sizes = split_sizes()
    need = sum(sizes.values())
    checkers = grammar_checkers()
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer", "attribute_ruler", "tagger"])

    reasons = {"kept": 0, "boilerplate": 0, "control_char": 0, "too_short": 0, "too_long": 0,
               **{f"grammar_{n}": 0 for n in checkers}}
    eligible, examined, kept_per_abstract = [], 0, []
    batch = 500
    for start in range(0, len(abstracts), batch):
        chunk = abstracts[start:start + batch]
        for ab, doc in zip(chunk, nlp.pipe([a["abstract"] for a in chunk], batch_size=64)):
            examined += 1
            sents = []  # (text or None if dropped)
            for s in doc.sents:
                text, why = clean_sentence(s.text)
                if why is None:
                    for n, d in checkers.items():
                        try:
                            d.message_ids(text)
                        except ValueError:
                            why = f"grammar_{n}"
                            break
                reasons[why or "kept"] += 1
                sents.append((text, why))
            kept_per_abstract.append(sum(w is None for _, w in sents))
            run = []
            for i, (text, why) in enumerate(sents):
                run = run + [(i, text)] if why is None else []
                if len(run) == TURNS:
                    eligible.append({**ab, "sentences_total": len(sents), "first_sentence_index": run[0][0],
                                     "utterances": [t for _, t in run]})
                    break
            if len(eligible) == need:
                break
        log(f"split: {examined} abstracts examined, {len(eligible)} eligible")
        if len(eligible) == need:
            break
    if len(eligible) < need:
        sys.exit(f"only {len(eligible)} eligible abstracts, need {need}")

    random.Random(SEED + 1).shuffle(eligible)
    out, i = {}, 0
    for s in SPLIT_ORDER:
        out[s] = eligible[i:i + sizes[s]]
        i += sizes[s]
    for s, ds in out.items():
        with open(DATA_DIR / f"dialogs_{s}.jsonl", "w", encoding="utf-8") as f:
            for j, d in enumerate(ds):
                rec = {"id": f"{s}-{j:05d}", "utterances": d["utterances"],
                       "speakers": ["AB"[t % 2] for t in range(TURNS)], "cord_uid": d["cord_uid"],
                       "publish_time": d["publish_time"], "source": d["source"], "doi": d["doi"],
                       "first_sentence_index": d["first_sentence_index"], "sentences_total": d["sentences_total"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Single messages: turn 0 of every test abstract, plus extra sentences drawn from turns 1-7 of the same abstracts.
    test = [{"id": f"test-{j:05d}", "utterances": d["utterances"]} for j, d in enumerate(out["test"])]
    single = [{"id": f"{d['id']}|0", "dialog": d["id"], "turn": 0, "text": d["utterances"][0]} for d in test]
    rest = [(d["id"], t, d["utterances"][t]) for d in test for t in range(1, TURNS)]
    for did, t, text in random.Random(SEED).sample(rest, N_SINGLE - len(single)):
        single.append({"id": f"{did}|{t}", "dialog": did, "turn": t, "text": text})
    with open(DATA_DIR / "single_test.jsonl", "w", encoding="utf-8") as f:
        for r in single:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log_ = {"abstracts_in_subset": len(abstracts), "abstracts_examined": examined, "eligible": len(eligible),
            "eligible_rate": len(eligible) / examined, "sentence_outcomes": reasons,
            "kept_sentences_per_examined_abstract": {"mean": float(np.mean(kept_per_abstract)),
                                                     "median": float(np.median(kept_per_abstract))},
            "split_sizes": sizes}
    (DATA_DIR / "sentence_log.json").write_text(json.dumps(log_, indent=2), encoding="utf-8")
    log(f"split done: {sizes}")


# ---------------------------------------------------------------- graph

def graph_stage():
    ext = EXTRACTORS["spacy"]()
    (DATA_DIR / "graph").mkdir(exist_ok=True)
    for s in SPLIT_ORDER:
        with open(DATA_DIR / f"dialogs_{s}.jsonl", encoding="utf-8") as f:
            ds = [json.loads(l) for l in f]
        facts = ext.pipe([u for d in ds for u in d["utterances"]])
        with open(DATA_DIR / "graph" / f"spacy_{s}.jsonl", "w", encoding="utf-8") as f:
            for j, d in enumerate(ds):
                f.write(json.dumps({"id": d["id"], "facts": [x.to_dict() for x in facts[j * TURNS:(j + 1) * TURNS]]},
                                   ensure_ascii=False) + "\n")
        log(f"graph {s} done")


# ---------------------------------------------------------------- report

def describe(x):
    x = np.asarray(x, float)
    return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()),
            **{f"p{q}": float(np.percentile(x, q)) for q in (5, 25, 50, 75, 95)}, "max": float(x.max())}


def report_stage():
    funnel = json.loads((DATA_DIR / "funnel.json").read_text(encoding="utf-8"))
    slog = json.loads((DATA_DIR / "sentence_log.json").read_text(encoding="utf-8"))
    raw = json.loads((DATA_DIR / "raw_file.json").read_text(encoding="utf-8"))
    toks = {n: AutoTokenizer.from_pretrained(m) for n, m in TOKENIZERS.items()}
    splits, all_sents = {}, {}
    for s in SPLIT_ORDER:
        with open(DATA_DIR / f"dialogs_{s}.jsonl", encoding="utf-8") as f:
            ds = [json.loads(l) for l in f]
        sents = [u for d in ds for u in d["utterances"]]
        all_sents[s] = sents
        splits[s] = {"abstracts": len(ds), "sentences": len(sents),
                     "words_per_sentence": describe([len(u.split()) for u in sents]),
                     **{f"{n}_tokens_per_sentence": describe([len(t.encode(f" {u}\n")) for u in sents])
                        for n, t in toks.items()}}
    train = set(all_sents["train"])
    with open(DATA_DIR / "single_test.jsonl", encoding="utf-8") as f:
        single = [json.loads(l) for l in f]
    rep = {"raw": raw, "funnel": funnel, "sentence_split": slog, "splits": splits,
           "single_test": {"messages": len(single), "turn0": sum(r["turn"] == 0 for r in single),
                           "words_per_sentence": describe([len(r["text"].split()) for r in single])},
           "overlap": {s: sum(u in train for u in all_sents[s]) for s in ("attack_train", "validation", "test")}}
    (OUT_DIR / "data_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    f = lambda d: f"{d['mean']:.1f} ± {d['sd']:.1f} (p5 {d['p5']:.0f}, median {d['p50']:.0f}, p95 {d['p95']:.0f}, max {d['max']:.0f})"
    L = ["# CORD-19 COVID-19 subset: data report", "",
         f"Source: {raw['url']} ({raw['bytes']:,} bytes, SHA-256 {raw['sha256']}).", "",
         "## Filter", "", "| Step | Abstracts |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in funnel.items()]
    so = slog["sentence_outcomes"]
    L += ["", "## Sentences", "",
          f"Abstracts examined (shuffled, seed 42) until the splits were filled: {slog['abstracts_examined']:,}; "
          f"eligible (8 consecutive kept sentences): {slog['eligible']:,} ({100 * slog['eligible_rate']:.1f}%).", "",
          "| Sentence outcome (examined abstracts) | Sentences |", "|---|---|"]
    L += [f"| {k} | {v:,} |" for k, v in so.items()]
    L += ["", "## Splits (8 sentences per abstract)", "",
          "| Split | Abstracts | Sentences | Words / sentence | Qwen tokens / message | GPT-2 tokens / message |",
          "|---|---|---|---|---|---|"]
    L += [f"| {s} | {d['abstracts']:,} | {d['sentences']:,} | {f(d['words_per_sentence'])} | "
          f"{f(d['qwen_tokens_per_sentence'])} | {f(d['gpt2_tokens_per_sentence'])} |" for s, d in splits.items()]
    st = rep["single_test"]
    L += ["", f"Single-message test set: {st['messages']} messages ({st['turn0']} first sentences); words / sentence "
          f"{f(st['words_per_sentence'])}.",
          "Sentences also in train: " + ", ".join(f"{k} {v}" for k, v in rep["overlap"].items()) + "."]
    (OUT_DIR / "data_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    check_disk()
    if not SUBSET.exists():
        filter_stage()
    check_disk()
    if not (DATA_DIR / "single_test.jsonl").exists():
        split_stage()
    if not (DATA_DIR / "graph" / "spacy_test.jsonl").exists():
        graph_stage()
    check_disk()
    report_stage()


if __name__ == "__main__":
    main()
