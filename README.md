# Graph-Based Stateful Distribution-Transforming Encoders for Multi-Turn Honey Encryption of Chat Messages

Research code for *Graph-Based Stateful Distribution-Transforming Encoders for Multi-Turn Honey Encryption of Chat Messages* (proposal: [docs/proposal.pdf](docs/proposal.pdf)), using the [DailyDialog](https://doi.org/10.48550/arXiv.1710.03957) dataset.

Research questions, ablation variants (A1–A5), baselines (B1–B2) and metrics are defined in [docs/experiment_design.md](docs/experiment_design.md).

## Structure

```
data/
  raw/                  DailyDialog CSV (untouched)
  processed/            output of 02_preprocessing (gitignored, regenerate)
    graph/              per-message graph facts from 03_graph_extraction, per extractor and split
notebooks/
  01_eda.ipynb          exploratory analysis tied to RQ1–RQ3
  02_preprocessing.ipynb  cleaning, attack_train split, normalization, tokenization checks, export
  03_graph_extraction.ipynb  rule-based vs spaCy graph extractor: determinism, coverage, size, latency
  04_dte.ipynb          DTE validation: exact recovery (A1–A5), cross-process determinism, seed capacity, random-seed decoys
  05_aes.ipynb          AES-256-CTR layer: known-answer test, round-trip, wrong-key behavior and uniformity (CPU only)
src/
  dailydialog.py        shared parsing, normalization, splits and transcript format
  graph.py              deterministic dialogue-graph extraction and prompt serialization
  context.py            per-turn LM prompt for the ablation variants and baseline B2, built from decoded text
  dte.py                arithmetic-coding DTE: message <-> fixed-length seed, model-agnostic; optional SAAC truncation (B2)
  cipher.py             AES-256-CTR over seeds (no tag, no padding), key from Argon2id
scripts/
  eval_dte.py           exact recovery, capacity and wrong-key decoys for one model (--decoys-only: decoy texts only)
  eval_fed.py           FED (DialoGPT-large) on decoys vs real test conversations
  eval_security.py      distinguishing and key-guessing attacks (S1-S4) on decoys vs real test conversations
  lexical_longrange.py, length_analysis.py   lexical long-range measures and A4 - A2 by dialog length
  temperature_select.py, temperature_decoy.py, temperature_compare.py   DTE temperature: choice on validation, test comparison with T = 1
  select_config.py, train_lora.py, overnight.py   config selection and LoRA fine-tuning
outputs/
  eda/                  EDA caches (LM bit estimates)
  preprocessing/        preprocessing report
  graph/                extractor comparison results and example graphs
  dte/                  DTE validation report, bit distribution, decoy examples
  aes/                  AES validation report
docs/
  proposal.pdf
  experiment_design.md  RQs, ablation, baselines, metrics
```

Normalization and the transcript format live in `src/` because EDA, preprocessing, fine-tuning and the DTE must use exactly the same text, or exact message recovery breaks.

## Data splits

| Split | Used for |
|---|---|
| `train` | LoRA fine-tuning |
| `validation` | LoRA early stopping / tuning |
| `attack_train` | Training distinguishers and attackers. Held out from `train` and never seen by LoRA |
| `test` | Final evaluation (RQ1–RQ3) |

No utterance of 8 or more words is shared between splits.

## Dialogue graph

The graph for turn *i* is built from the decoded text of turns before *i*, one message at a time and append-only, and is serialized into the prompt as a `[DialogueGraph]` block (topics, entities, `(subject, verb, object)` relations). Extraction never looks at other messages, so encoder and decoder build the same graph whenever earlier turns were recovered exactly. Two extractors are compared in `03_graph_extraction.ipynb`:

- `rule` (baseline): capitalized spans and acronyms as entities, non-stopwords as topics, no relations
- `spacy` (main): `en_core_web_sm` NER, noun lemmas, dependency-parse relations

spaCy and the model are pinned in `requirements.txt` because the graph must be bit-identical across runs. Results and the chosen extractor are summarized at the end of the notebook.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in order. `01_eda.ipynb` downloads Qwen2.5-0.5B-Instruct and takes about 10 minutes the first time (LM bit estimates). Reruns read from the cache in `outputs/eda/`. `03_graph_extraction.ipynb` takes about 5 minutes (spaCy over all splits).
