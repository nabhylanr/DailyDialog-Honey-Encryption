"""CORD-19 (COVID-19 subset) as a second dataset, in the processed format of DailyDialog (docs/cord19_assumptions.md).

An abstract plays the role of a dialog: its consecutive kept sentences are the turns, so the existing DTE, context,
fine-tuning and attack code runs unchanged. The transcript header and A:/B: tags are kept byte-for-byte.

use_cord19() points the modules that read data/processed/ at data/processed/cord19/ instead, at runtime, so no existing
file is edited and their defaults stay exactly as they were.
"""
import re
import shutil
import sys
import unicodedata
from pathlib import Path

from dailydialog import normalize

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "cord19"
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = ROOT / "outputs" / "cord19"
URL = "https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2022-06-02/metadata.csv"

TURNS = 8
MIN_WORDS, MAX_WORDS = 8, 40
# DailyDialog processed split sizes (dialogs); CORD-19 uses the same proportions with test = 478 abstracts.
DD_SPLITS = {"train": 8779, "attack_train": 966, "validation": 970, "test": 996}
N_TEST = 478
N_SINGLE = 1000
MIN_FREE_GB = 5.0

COVID_RE = re.compile(r"covid-?19|sars-?cov-?2|2019-?ncov", re.I)
# Section labels of structured abstracts, removed from the start of a sentence: any case when followed by ":",
# or all caps followed by a space ("BACKGROUND The ..."). "Abstract" at the very start of an abstract is removed too.
_LABELS = (r"abstract|background|backgrounds|introduction|objectives?|aims?|aims? and objectives?|purpose|methods?|"
           r"materials and methods|methods and materials|methodology|results?|findings|conclusions?|"
           r"conclusions? and relevance|interpretation|discussion|context|design|setting|settings|participants|"
           r"patients|measurements|main outcome measures?|interventions?|summary|significance|importance|"
           r"rationale|limitations|implications|trial registration|funding|case presentation|case report|"
           r"observations?|evidence acquisition|evidence synthesis|study design|key points|highlights")
_LABEL_COLON = re.compile(rf"^(?:(?:{_LABELS})\s*[:：]\s*)+", re.I)
_LABEL_CAPS = re.compile(rf"^(?:(?:{_LABELS.upper()})\s+)+(?=[A-Z0-9])")
_ABSTRACT_START = re.compile(r"^\s*abstract\s*[:.]?\s+", re.I)
_BOILERPLATE = re.compile(r"©|\bcopyright\b|all rights reserved|protected by copyright|\bpublished by\b|"
                          r"\bthis article is\b.*\bopen access\b", re.I)


def split_sizes():
    """train / attack_train / validation / test abstracts in the DailyDialog proportions, test = N_TEST."""
    scale = N_TEST / DD_SPLITS["test"]
    return {s: N_TEST if s == "test" else round(n * scale) for s, n in DD_SPLITS.items()}


def year(publish_time):
    m = re.match(r"\s*(\d{4})", str(publish_time))
    return int(m.group(1)) if m else None


def is_covid(title, abstract):
    return bool(COVID_RE.search(f"{title or ''} {abstract or ''}"))


def is_english(text, stop_words):
    """Heuristic (no language-ID package): >= 90% of letters ASCII and >= 20% of words English stop words."""
    letters = [c for c in text if c.isalpha()]
    words = re.findall(r"[a-z]+", text.lower())
    if not letters or not words:
        return False
    return (sum(c.isascii() for c in letters) / len(letters) >= 0.9
            and sum(w in stop_words for w in words) / len(words) >= 0.2)


def prepare_abstract(text):
    """Abstract text before sentence splitting: NFC, one line, leading "Abstract" removed."""
    text = unicodedata.normalize("NFC", text)
    return _ABSTRACT_START.sub("", re.sub(r"\s+", " ", text)).strip()


def clean_sentence(s):
    """Sentence label removal and the DailyDialog normalization; returns (text, reason) with reason None if kept."""
    s = s.strip()
    prev = None
    while prev != s:  # "BACKGROUND: METHODS: ..." and mixed forms
        prev = s
        s = _LABEL_CAPS.sub("", _LABEL_COLON.sub("", s)).strip()
    s = normalize(s)
    if _BOILERPLATE.search(s):
        return s, "boilerplate"
    if any(unicodedata.category(c) in ("Cc", "Cf") for c in s):
        return s, "control_char"
    n = len(s.split())
    if n < MIN_WORDS:
        return s, "too_short"
    if n > MAX_WORDS:
        return s, "too_long"
    return s, None


def check_disk(min_gb=MIN_FREE_GB, path=ROOT):
    free = shutil.disk_usage(path).free / 2**30
    if free < min_gb:
        sys.exit(f"STOP: only {free:.1f} GB free on the disk of {path} (< {min_gb} GB)")
    return free


def use_cord19():
    """Point the already imported modules that read data/processed/ at data/processed/cord19/."""
    for name in ("dailydialog", "sft", "eval_security", "temperature_decoy", "lexical_longrange"):
        mod = sys.modules.get(name)
        if mod is not None and hasattr(mod, "PROCESSED_DIR"):
            mod.PROCESSED_DIR = DATA_DIR
