# Stateful Distribution-Transforming Encoders based on Language Models for Multi-Turn Honey Encryption of Chat Messages

Research code for *Stateful Distribution-Transforming Encoders based on Language Models for Multi-Turn Honey Encryption of Chat Messages* (proposal: [docs/proposal.pdf](docs/proposal.pdf)), using the [DailyDialog](https://doi.org/10.48550/arXiv.1710.03957) dataset.

## Structure

```
data/
  raw/                  DailyDialog CSV (untouched)
  processed/            output of 02_preprocessing (gitignored, regenerate)
notebooks/
  01_eda.ipynb          exploratory analysis tied to RQ1–RQ3
  02_preprocessing.ipynb  cleaning, normalization, tokenization checks, export
src/
  dailydialog.py        shared parsing, normalization and transcript format
outputs/
  eda/                  EDA caches (LM bit estimates)
  preprocessing/        preprocessing report
docs/                   proposal
```

Normalization and the transcript format live in `src/` because EDA, preprocessing, fine-tuning and the DTE must use exactly the same text, or exact message recovery breaks.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in order. `01_eda.ipynb` downloads Qwen2.5-0.5B-Instruct and takes about 10 minutes the first time (LM bit estimates). Reruns read from the cache in `outputs/eda/`.
