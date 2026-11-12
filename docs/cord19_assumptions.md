# CORD-19 (COVID-19 subset): assumptions

Liu et al. (NaNA 2025, baseline B2) state only that "COVID-19, which is a subset of research papers related to COVID-19
in the CORD-19 dataset, … is used in the calculation of DKL", and report SAAC (GPT-2 345M, δ = 0.01) PPL 71.82 and
DKL 2.6955 (Table I; Table IV "message before text transcription"). They do not give the number of messages, the PPL
scoring model or how DKL is computed. Every choice below is ours where Liu is silent. Code: `src/cord19.py`,
`scripts/cord19_*.py`.

## Source

- File: `metadata.csv` of the final CORD-19 release (2022-06-02), official AI2 bucket:
  https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2022-06-02/metadata.csv
- Size 1,648,942,196 bytes, SHA-256 `ec2e3c55f698f01f2faa2bf7d80fd72d488bb762270565c9967b54f82bf31ae5`
  (downloaded 2026-11-11). Only abstracts are used: no full text, PDF or JSON parses.
- The CSV was deleted after filtering. The filtered subset is kept in `data/processed/cord19/covid_abstracts.jsonl.gz`
  (gitignored with the rest of `data/processed/`).

## COVID-19 subset

1. Abstract present (whitespace collapsed, Unicode NFC, a leading "Abstract" removed).
2. `publish_time` year ≥ 2020.
3. Title or abstract matches `covid-?19|sars-?cov-?2|2019-?ncov` (case-insensitive).
4. English, by heuristic (no language-ID package installed, none added): ≥ 90% of the letters are ASCII and ≥ 20% of
   the words are spaCy English stop words.
5. Deduplicated by exact abstract text (after step 1); the first occurrence in file order is kept.

Counts: 1,056,660 rows → 821,121 with an abstract → 737,226 from ≥ 2020 → 505,960 mentioning COVID-19 → 497,378
English → 421,474 after deduplication.

## Messages

- Sentence split: spaCy `en_core_web_sm` 3.8.0 dependency parser (NER, tagger, lemmatizer disabled).
- Per sentence, in this order: leading section labels of structured abstracts removed (a fixed list such as
  BACKGROUND / Methods / Results / Conclusions, any case followed by ":", or all caps followed by a space, repeated);
  `dailydialog.normalize` (curly quotes, space before punctuation, etc.); dropped if it contains ©, "copyright", "all
  rights reserved", "published by" (boilerplate) or a control/format character; kept only with 8–40 whitespace words;
  must pass the DTE token grammar (`DTE.message_ids`) under both the Qwen2.5 and GPT-2 tokenizers (gpt2-large shares
  the gpt2-medium tokenizer; checked). No sentence failed the grammar check.
- Residue: 399 of the 44,968 sentences in the four splits (0.9%) still start with a label followed by ":" (e.g.
  "Material and Methods:", "Expert opinion:", "Keywords:"), or with the rest of a compound label the all-caps rule cut
  in half ("PATIENTS AND METHODS:" → "AND METHODS: …"); some all-caps or title-case labels without ":" remain too
  ("Main Outcomes and Measures Nationwide …"). A broader rule (labels of 1–7 words from a label-word vocabulary)
  was tried and changed which abstracts are eligible (18,895 instead of 18,867 examined), so the split would have
  changed; the residue is kept and the original rule is the one in `src/cord19.py`.

## Sequences and splits

- An abstract plays the role of a dialog. It is eligible if it has 8 *consecutive* kept sentences (no dropped
  sentence in between); its sequence is the first such window. Abstracts with fewer are not used in any split.
- Abstracts are shuffled (seed 42) and sentence-split in that order until 5,621 eligible ones are found (18,867
  examined, 29.8% eligible); the eligible ones are shuffled again (seed 43) and split by abstract.
- Split sizes follow the DailyDialog processed proportions (8779 : 966 : 970 : 996) with test fixed at 478
  sequences (as the 8-turn DailyDialog run): train 4,213, attack_train 464, validation 466, test 478 abstracts, each
  cut to 8 sentences. Train is also used whole, cut to 8 sentences, for LoRA (33,704 sentences).
- Single-message setting: the first sentence of each of the 478 test sequences, plus 522 sentences drawn (seed 42)
  from sentences 2–8 of the same test sequences, 1,000 messages (`single_test.jsonl`). Each single message is
  encoded as turn 0 of its own sequence. B2 (bare `<|endoftext|>` prompt) encodes a sentence identically in both
  settings; A1 has no previous-turn context but its prompt ends with the speaker tag of the turn ("A:" / "B:"), so a
  sentence at an odd position is encoded differently in the sequence setting. The recovery check therefore also
  covers 100 single messages for A1 and B2.
- Exact sentences shared with train: attack_train 32, validation 42, test 24 (boilerplate-like sentences recurring
  across abstracts). Kept, not removed.

## Seed capacity (validation, `outputs/cord19/capacity/`)

- B2 (final): the real DTE (gpt2-medium, SAAC δ = 0.01, no context) with a seed wide enough for any 256-token message.
  2,760 of 3,728 validation messages (74.0%) lie inside the SAAC support; 968 (26.0%) do not and cannot be encoded at
  any seed length; 13.3% of validation abstracts have all 8 sentences in support. Every in-support message needs
  ≤ 640 bits, so 1024 bits fits all of them.
- The rejections were checked (`scripts/cord19_saac_check.py`, `outputs/cord19/capacity/saac_check.md`): the same
  check reproduces DailyDialog's 3.3% (7 of 212, as `outputs/runs/eval_b2_saac`); the B2 prompt is `<|endoftext|>`
  and every first message token carries the leading space, as on DailyDialog; in 10 sampled rejections the first
  rejected token ranks beyond the truncation size, with the kept mass at 2^-0.01 = 0.9931. Rejection grows with
  length (15.2% at 8–12 words, 35% at 28–40) and is 31.8% for first sentences vs 25.1% for sentences 2–8.
- B2 exact-recovery check: every message of the 100 sampled test sequences is encoded on its own (B2 has no
  context, so this is the same encoding as inside a sequence); recovery must be 100% on the encodable ones, and the
  rejected count and rate are reported.
- B2 real side: the attacks use all real messages, as on DailyDialog; a sensitivity row in the single-message setting
  restricts the real side to B2-encodable messages.
- A1/A2/A4: untuned Qwen2.5-0.5B at T = 1, teacher-forced, as a preliminary estimate only (max need 623 / 527 / 524
  bits). The seed length for all schemes is fixed after T* with the CORD-19 adapter (`cord19_capacity.py final`),
  before any test encoding.

## LoRA, T* and the seed length

- LoRA: `scripts/train_lora.py` unchanged via `scripts/cord19_train.py` (Qwen2.5-0.5B, r = 16, lr 1e-4, 2 epochs,
  context dropout over A1–A5, G ∈ {5, 10, 20}, seed 42) on the 4,213 train abstracts; best validation 113.99
  bits/msg at epoch 1.0 (untuned 131.77), early stop at epoch 2.0. Adapter: `outputs/cord19/runs/lora_r16_lr0.0001`.
- T*: criterion of `temperature_decoy.py select` (pooled decoy bits/token = pooled real bits/token), grid
  T ∈ {1.0, 0.9, 0.8, 0.7}, 100 validation decoys of 8 sentences per variant and T (seed 2042, 1024-bit seeds), real
  side the 466 validation abstracts. T* = A1 0.9656, A2 0.9249, A4 0.9208. B2 at T = 1.
- Seed length: **1024 bits** for all schemes. At T* every validation message fits (max need A1 577, A2 519, A4 508
  bits, teacher-forced; none exceeded the 800-bit screen, so none needed the exact re-encode); B2 max 640 bits.

## Prompt format

The transcript format is unchanged byte for byte: header "The following is a conversation between A and B." and
alternating "A:"/"B:" tags, and the graph block's speaker fields, as evaluated on DailyDialog. **The conversation
header and the speaker alternation do not match abstract sentences** (one author, no turns); they are kept so the
scheme is exactly the one evaluated on DailyDialog, and LoRA fine-tuning on CORD-19 train sees the same format.

## Reuse of the existing code

`src/cord19.use_cord19()` repoints the `PROCESSED_DIR` variable of already imported modules (`sft`, …) to
`data/processed/cord19/` at runtime; no existing file is edited and their defaults are unchanged.
