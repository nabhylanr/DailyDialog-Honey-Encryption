"""Shared DailyDialog utilities: parsing, canonical normalization, and transcript format.

Normalization and transcript formatting must be identical across EDA, preprocessing,
fine-tuning and the DTE itself, otherwise exact message recovery breaks.
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"

SPLITS = ["train", "validation", "test"]  # raw CSV splits
# Processed splits. attack_train is held out from train and never used for LoRA fine-tuning:
# it trains the distinguisher/attackers (RQ2) on plaintext the LM has not seen.
PROCESSED_SPLITS = ["train", "attack_train", "validation", "test"]
ACT = {1: "inform", 2: "question", 3: "directive", 4: "commissive"}
EMO = {0: "no_emotion", 1: "anger", 2: "disgust", 3: "fear", 4: "happiness", 5: "sadness", 6: "surprise"}

# The `dialog` column is a numpy array repr: no commas between items, mixed ' and " quoting, escaped quotes.
_UTT_RE = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"")


def parse_dialog(s):
    return [(a or b).replace("\\'", "'").replace('\\"', '"').strip() for a, b in _UTT_RE.findall(s)]


def parse_labels(s):
    return [int(x) for x in s.strip("[]").split()]


def load_raw(split):
    """Raw CSV parsed into lists; `raw` keeps the original string for exact-duplicate checks."""
    df = pd.read_csv(RAW_DIR / f"{split}.csv")
    d = pd.DataFrame({
        "raw": df["dialog"],
        "utts": df["dialog"].map(parse_dialog),
        "acts": df["act"].map(parse_labels),
        "emos": df["emotion"].map(parse_labels),
    })
    d["n_turns"] = d["utts"].str.len()
    if not ((d["n_turns"] == d["acts"].str.len()) & (d["n_turns"] == d["emos"].str.len())).all():
        raise ValueError(f"{split}: utterance/label count mismatch")
    return d


def normalize(s):
    """Undo DailyDialog's pre-tokenization (space before punctuation, split apostrophes, glued sentences)."""
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("。", ".")
    s = re.sub(r"(\w) ?' ?(s|m|t|re|ve|ll|d)\b", r"\1'\2", s, flags=re.I)        # I ’ m -> I'm, Let ' s -> Let's
    s = re.sub(r"'(S|M|T|Re|Ve|Ll|D)\b", lambda m: "'" + m.group(1).lower(), s)  # I'Ve -> I've
    s = re.sub(r"([a-z])([.!?])([A-Z])", r"\1\2 \3", s)                        # right.But -> right. But
    s = re.sub(r" +([.,!?;:%])", r"\1", s)                                      # "Jim , how" -> "Jim, how"
    s = re.sub(r"\$ +(\d)", r"$\1", s)
    return re.sub(r"\s+", " ", s).strip()


# Transcript format shared by fine-tuning and the DTE: a fixed header, then one "A: ...\n" line per turn.
HEADER = "The following is a conversation between A and B.\n"


def speaker(turn):
    return "AB"[turn % 2]


def speaker_prefix(turn):
    """Deterministic part of a turn; not encoded into the seed."""
    return f"{speaker(turn)}:"


def message_text(text):
    """Encoded part of a turn; the trailing newline marks end-of-message."""
    return f" {text}\n"


def format_transcript(utterances):
    return HEADER + "".join(speaker_prefix(i) + message_text(u) for i, u in enumerate(utterances))
