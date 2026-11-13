# B2 (Liu et al. 2025) vs the official SAAC code (Shen et al. 2020)

Numbers only. Scripts: `scripts/b2val_convert_weights.py`, `b2val_official.py` (official code, .venv-stegatext),
`b2val_oldlogits.py` (all coders on the official logits, .venv-stegatext), `b2val_coders.py` (coders, shared),
`b2val_ours.py` (.venv), `b2val_report.py` (this file's tables). Raw outputs: `outputs/b2_validation/{official,
official_logits,ours}/`, logs in `logs/`.

## Provenance

- Official code and data: https://github.com/mickeysjm/StegaText, commit `125f1b23b2ff0316320ad5aa3a7db1f029129a1d`
  (2020-10-01, "add dataset and update code"), cloned to `data/processed/stegatext/StegaText` (unmodified; `git status`
  clean after all runs). Files used: `saac.py` (sha256 89f411f1…), `utils.py` (3bb22de3…); settings taken from
  `run_batch_encode.py` / `run_single_end2end.py` / `run_all.sh` (`-encode saac -delta 0.01`, precision 26 default).
- Datasets: `datasets/drug/plaintext.txt` (57f0c276…), `datasets/cnn_dm/plaintext.txt` (a371a216…),
  `datasets/covid_19/plaintext.txt` (b9e751ee…); lines stripped, empty lines dropped, as `run_batch_encode.py` does.
  `message_bits.txt` (Shen's cached encryptions) is not used: decoys come from uniformly random seeds.
- Model: gpt2-medium, HF snapshot `6dcaa7a952f72f9298047fd5137cd6e4f05f41da` (`model.safetensors`), written as
  `pytorch_model.bin` for transformers 2.8 (`data/processed/stegatext/gpt2-medium/`, tensor sha256 in
  `weights_check.json`); both venvs load the same tensors.

## Environments

- `.venv` (project, unchanged): Python 3.12.2, torch 2.8.0+cu126, transformers 4.57.6 (`pip_freeze_venv_before.txt`,
  `pip_freeze_venv_after.txt`).
- `.venv-stegatext` (new, gitignored by its own `.gitignore`): Python 3.8.20 (uv-managed, in
  `data/processed/stegatext/python/`), **torch 1.8.1+cu111 instead of the pinned 1.4.0** (the one deviation: torch 1.4
  has no build for Python ≥ 3.9 or for the RTX 3060's sm_86), transformers 2.8.0 as pinned, tokenizers 0.5.2,
  bitarray 2.9.3 (`pip_freeze_venv_stegatext.txt`). TF32 disabled in this venv so fp32 matmuls match torch 1.4.
- GPU: NVIDIA GeForce RTX 3060 (12 GB), driver 610.88.

## Settings

Official: `encode_saac` (bits → text) and `decode_saac` (text → bits) with `context = encode_context("") =
[<|endoftext|>]`, temp 1, precision 26, topk 50, nucleus 2^-0.01 = 0.99309. B2: `src/dte.py` with DTEConfig(seed_bits
1024, saac_delta 0.01, saac_topk 50; precision 32, min_range_bits 16, max_tokens 256), prompt `[<|endoftext|>]`
(`context.py` variant B2). Seeds: Part A 200 × 1024 bits from `random.Random(42).randbytes(128)`; Part B 12,409 × 1024
bits from `random.Random(43)` in dataset order (Drug 3,972, News 6,437, COVID-19 2,000); the official Part B decoder
runs on the first 1,000 of each dataset block. Seed bit order: the 1024-bit seed as a big-endian integer is the MSB-first
bit list the official code consumes, so both decoders get the same bit string.

## Differences between the two implementations (from reading the code)

The official function names are reversed relative to ours: `encode_saac` = our `DTE.decode`, `decode_saac` = our
`DTE.encode`.

| # | Aspect | Official (`saac.py`) | Our B2 (`src/dte.py`) |
|---|---|---|---|
| 1 | Prompt | `[<\|endoftext\|>] + encode(context)`; the batch script's default context is a Washington paragraph | `[<\|endoftext\|>]`; identical with `context=""` (used here) |
| 2 | Masked tokens | only `<\|endoftext\|>` and `"\n\n"` (628) | MessageVocab: no `\n`, `\r`, `\t` or double space inside a token, terminal token = one final `\n`, first token starts with a space |
| 3 | Distribution for the nucleus | softmax over the full vocabulary (2 tokens masked) | softmax renormalized over the allowed tokens |
| 4 | Nucleus size | `k = max(50, i)`, i = first index with cumulative mass ≥ 2^-δ: **excludes** the crossing token, so the kept mass can be < 2^-δ | `searchsorted(...) + 1`: **includes** it, kept mass ≥ 2^-δ |
| 5 | Low-probability cap | `k = min(max(2, first p < 1/range), ...)`, range = current 26-bit window | none; every kept token gets ≥ 1 slot |
| 6 | Arithmetic | sliding 26-bit window, `round()`, overfill trimmed, remainder to the **last** kept token | exact big-integer interval, 2^32 quantization `floor(p(2^32−k))+1`, remainder to the **argmax** token |
| 7 | Stopping | until all message bits are consumed, max 256 steps; no end-of-message token | first terminal (`\n`) token |
| 8 | Ties | `torch.sort` on GPU | stable, by token id |
| 9 | Text → bits | never raises: out-of-set token → BPE fix, else prints "Unable to fix BPE error" and uses rank 0 | raises OutOfSupportError / ValueError |
| 10 | Message format | raw sentence | `" {text}\n"` |
| 11 | Bit order | MSB first | big-endian integer (same bit string) |
| 12 | CDF order | tokens in descending probability | tokens in token-id order |

Difference #12 was found while implementing N1 (not listed at Step 0). It does not change the distribution, only which
seed maps to which token.

**#4 vs the paper's definition.** The paper defines the truncation as the smallest k with D_KL = −log2 Z_K ≤ δ, i.e.
the smallest k with Z_K ≥ 2^-δ. Our B2 (`searchsorted + 1`, the crossing token included) matches that definition; the
official code (`k = i`, crossing token excluded) keeps one token fewer whenever the nucleus term binds, which gives
Z_K < 2^-δ. How often the official kept set violates the bound is measured below (A.1 and B.4, "−log2 Z_K > δ").

## Coders used for the equivalence tests

- **B2**: our scheme unchanged (src/dte.py).
- **N1**: our exact coder and quantization (dte.quantize, dte.saac_mask) with the official conventions that are not part
  of SAAC itself neutralized: mask only `<|endoftext|>` and `"\n\n"` (#2, which also makes #3 the same distribution),
  probability-ordered CDF (#12), the 1024 seed bits followed by 64 zero bits, stop when 1024 leading bits are fixed or
  after 256 tokens (#7).
- **N2**: N1 + the official nucleus size rule (#4).
- **N2_id**: N2 with our token-id CDF order (#12 alone).
- **N3**: line-by-line port of the saac.py arithmetic (#5, #6, its `num_same_from_beg`) on the given logits. On the
  official logits it checks the port; on .venv logits it isolates the effect of the logits.

Arithmetic decoding expands an offset ε in the CDF by 2^(bits consumed). Two coders whose quantizations are not
bit-identical (#5, #6), or that see logits differing in the last float32 bits, select the same tokens only until about
log2(1/ε) bits are fixed; the "bits fixed at divergence" column reports this.

## Assumptions

- PPL: decoy token ids as generated, conditioned on `<|endoftext|>`, full gpt2-medium softmax, in .venv. B2 decoys:
  NLL from the logits the decoder used. Official decoys: one batched forward pass in .venv. "Shen-style" = saac.py's
  ppl (exp of mean NLL with `<|endoftext|>` and `"\n\n"` masked), per message, averaged.
- −log2 Z_K for the official decoys: kept set = top-k of P (2 tokens masked) with k from `encode_saac`'s `topk_list`
  (k before the overfill trim), on .venv logits.
- Unigram KL: lowercase, tokens `\w+|[^\w\s]`, add-one smoothing over the joint vocabulary. Decoys of a dataset block
  vs that dataset's sentences; pooled vs the union of the three.
- Official rejections: see A.2. B2 rejections: `DTE.encode` with a seed wide enough for 256 tokens.
- A.2 sentence sample: shuffled with `random.Random(42)` among sentences accepted by the official code (no out-of-set
  step, round trip ok) and by B2; the first 200 also accepted by N2 and N3 on .venv logits; the same ids are re-run on
  the official logits.

## Results

### A.0 Reproducibility of the official decoder itself

Official `encode_saac` run twice on the 200 seeds (stored run vs a repeat in a fresh process, both in .venv-stegatext): identical 99.5% (199/200); differing seeds: A0 (first divergence at token 2). The first decode after loading the model can differ from later calls (CUDA warm-up); A0 was the first call of the stored run, and all measured coders below run after a warm-up decode.

### A.1 Decoding (seed → text) on the official logits (main result): 200 random 1024-bit seeds (seed 42), every coder run in .venv-stegatext with the official model object and forward loop; official = `encode_saac`

| coder | identical (same ids, same length) | exact prefix (no divergence) | first divergence: median [min, max] token | bits fixed at divergence: median [min, max] | length: median | identical to official repeat run (A.0) |
|---|---|---|---|---|---|---|
| B2 | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | – | 35 | 0.0% (0/200) |
| N1 | 0.0% (0/200) | 0.0% (0/200) | 2 [0, 33] | 11 [0, 23] | 204 | 0.0% (0/200) |
| N2 | 0.0% (0/200) | 0.0% (0/200) | 3 [1, 34] | 16 [2, 26] | 196 | 0.0% (0/200) |
| N2_id | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | 0 [0, 0] | 198 | 0.0% (0/200) |
| N3 | 99.5% (199/200) | 99.5% (199/200) | 2 [2, 2] | 17 [17, 17] | 203 | 100.0% (200/200) |

Official decoded length: median 204, 17/200 stopped at max_step 256.

Cause of the first divergence (counts):

- **B2**: #2 grammar: first token must start with a space: 200
- **N1**: #4/#5 truncation size (N1 k ≠ official k): 198 (k − k_official = +1: 195, +811: 1, +1552: 1, +2991: 1); #6 quantization / interval boundary (same k): 2
- **N2**: #6 quantization / interval boundary (same k): 192; #5 1/range cap or overfill trim (N2 k ≠ official k): 7 (k − k_official = +222: 1, +810: 1, +963: 1, +1551: 1, +1641: 1, +2663: 1, +9091: 1); official stored run not reproducible at this seed (A.0): 1
- **N2_id**: #12 CDF order (token id vs probability): 200
- **N3**: official stored run not reproducible at this seed (A.0): 1

Examples (first 5 seeds, token at the first divergence, official vs ours):

- A0 B2: pos 0, official 7085 'Many' vs 1875 ' >' — #2 grammar: first token must start with a space
- A0 N2: pos 2, official 826 ' right' vs 1981 ' individual' — official stored run not reproducible at this seed (A.0)
- A0 N3: pos 2, official 826 ' right' vs 22600 ' airports' — official stored run not reproducible at this seed (A.0)
- A1 B2: pos 0, official 5960 'Des' vs 12813 ' "/' — #2 grammar: first token must start with a space
- A1 N2: pos 3, official 423 ' have' vs 761 ' need' — #6 quantization / interval boundary (same k)
- A2 B2: pos 0, official 11649 'Share' vs 1279 ' <' — #2 grammar: first token must start with a space
- A2 N2: pos 3, official 1338 ' Sp' vs 5947 ' Defense' — #6 quantization / interval boundary (same k)
- A3 B2: pos 0, official 1212 'This' vs 366 ' "' — #2 grammar: first token must start with a space
- A3 N2: pos 3, official 18644 ' upward' vs 717 ' first' — #6 quantization / interval boundary (same k)
- A4 B2: pos 0, official 14282 'Former' vs 2312 ' These' — #2 grammar: first token must start with a space
- A4 N2: pos 1, official 7870 ' Foot' vs 19229 ' Nuclear' — #6 quantization / interval boundary (same k)

Truncated distribution along the official token path (40635 steps over the 200 official decodes):

| coder | kept set == official | |k| − k_official: mean | |k| − k_official: median | |k| = k_official + 1 | TV to official: mean | TV median | TV p99 | TV max | official token kept |
|---|---|---|---|---|---|---|---|---|---|
| N1 | 10.5% (4274/40635) | +195.81 | +1 | 85.1% (34582/40635) | 9.94e-03 | 2.97e-06 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| N2 | 95.6% (38851/40635) | +194.93 | +0 | 0.0% (5/40635) | 9.93e-03 | 6.18e-07 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| B2 | 8.1% (3276/40635) | +228.63 | +2 | 25.2% (10230/40635) | 1.64e-02 | 1.37e-05 | 8.01e-01 | 1.00e+00 | 99.5% (40433/40635) |

- Official kept set: −log2 Z_K > δ = 0.01 at 88.4% (35919/40635) of steps; mean −log2 Z_K = 0.03693 bits, max 5.66477.
- Official truncated mass outside B2's message grammar: mean 0.0049 per step, > 0.01 at 0.5% (200/40635) of steps.

### A.1' Same comparison with this venv's logits (.venv: torch 2.8, transformers 4.57; official outputs from .venv-stegatext)

| coder | identical (same ids, same length) | exact prefix (no divergence) | first divergence: median [min, max] token | bits fixed at divergence: median [min, max] | length: median | identical to official repeat run (A.0) |
|---|---|---|---|---|---|---|
| B2 | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | – | 37 | 0.0% (0/200) |
| N1 | 0.0% (0/200) | 0.0% (0/200) | 2 [0, 33] | 10 [0, 23] | 201 | 0.0% (0/200) |
| N2 | 0.0% (0/200) | 0.0% (0/200) | 2 [1, 34] | 13 [2, 22] | 204 | 0.0% (0/200) |
| N2_id | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | 0 [0, 0] | 200 | 0.0% (0/200) |
| N3 | 0.0% (0/200) | 0.0% (0/200) | 2 [1, 34] | 13 [2, 24] | 199 | 0.0% (0/200) |

Official decoded length: median 204, 17/200 stopped at max_step 256.

Cause of the first divergence (counts):

- **B2**: #2 grammar: first token must start with a space: 200
- **N1**: logits (N3 diverges from official at the same or an earlier step): 114; #4/#5 truncation size (N1 k ≠ official k): 86 (k − k_official = +1: 47, +2: 25, +3: 8, +4: 4, +29: 1, +2991: 1)
- **N2**: logits (N3 diverges from official at the same or an earlier step): 185; #5 1/range cap or overfill trim (N2 k ≠ official k): 8 (k − k_official = +1: 5, +3: 2, +963: 1); #6 quantization / interval boundary (same k): 7
- **N2_id**: #12 CDF order (token id vs probability): 200
- **N3**: logits (torch 1.8 vs 2.8; same algorithm): 200

Examples (first 5 seeds, token at the first divergence, official vs ours):

- A0 B2: pos 0, official 7085 'Many' vs 1875 ' >' — #2 grammar: first token must start with a space
- A0 N2: pos 1, official 584 ' other' vs 4736 ' cities' — logits (N3 diverges from official at the same or an earlier step)
- A0 N3: pos 1, official 584 ' other' vs 4736 ' cities' — logits (torch 1.8 vs 2.8; same algorithm)
- A1 B2: pos 0, official 5960 'Des' vs 12813 ' "/' — #2 grammar: first token must start with a space
- A1 N2: pos 1, official 21841 'kt' vs 33587 'pac' — logits (N3 diverges from official at the same or an earlier step)
- A1 N3: pos 1, official 21841 'kt' vs 3099 'ha' — logits (torch 1.8 vs 2.8; same algorithm)
- A2 B2: pos 0, official 11649 'Share' vs 1279 ' <' — #2 grammar: first token must start with a space
- A2 N2: pos 3, official 1338 ' Sp' vs 10414 'conf' — logits (N3 diverges from official at the same or an earlier step)
- A2 N3: pos 3, official 1338 ' Sp' vs 17519 ' formats' — logits (torch 1.8 vs 2.8; same algorithm)
- A3 B2: pos 0, official 1212 'This' vs 366 ' "' — #2 grammar: first token must start with a space
- A3 N2: pos 3, official 18644 ' upward' vs 3842 ' activity' — logits (N3 diverges from official at the same or an earlier step)
- A3 N3: pos 3, official 18644 ' upward' vs 6994 ' prime' — logits (torch 1.8 vs 2.8; same algorithm)
- A4 B2: pos 0, official 14282 'Former' vs 2312 ' These' — #2 grammar: first token must start with a space
- A4 N2: pos 1, official 7870 ' Foot' vs 22884 ' telev' — logits (N3 diverges from official at the same or an earlier step)
- A4 N3: pos 1, official 7870 ' Foot' vs 13070 ' MO' — logits (torch 1.8 vs 2.8; same algorithm)

Truncated distribution along the official token path (40635 steps over the 200 official decodes):

| coder | kept set == official | |k| − k_official: mean | |k| − k_official: median | |k| = k_official + 1 | TV to official: mean | TV median | TV p99 | TV max | official token kept |
|---|---|---|---|---|---|---|---|---|---|
| N1 | 10.8% (4377/40635) | +195.81 | +1 | 84.6% (34387/40635) | 9.94e-03 | 2.98e-06 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| N2 | 95.1% (38656/40635) | +194.93 | +0 | 0.2% (97/40635) | 9.93e-03 | 6.22e-07 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| B2 | 8.1% (3276/40635) | +228.62 | +2 | 25.2% (10254/40635) | 1.64e-02 | 1.37e-05 | 8.01e-01 | 1.00e+00 | 99.5% (40433/40635) |

- Official kept set: −log2 Z_K > δ = 0.01 at 88.1% (35816/40635) of steps; mean −log2 Z_K = 0.03693 bits, max 5.66477.
- Official truncated mass outside B2's message grammar: mean 0.0049 per step, > 0.01 at 0.5% (200/40635) of steps.

### A.2 Encoding (text → seed / bits): rejections on all Shen sentences

Official (`decode_saac`, never raises): *out-of-set* = at least one step where the true token was outside the truncated set (the code then tries its BPE fix); (a) = printed "Unable to fix BPE error" (it substitutes rank 0); (b) = the round trip `encode_saac(decode_saac(text))` does not reproduce the sentence as a prefix; crash = exception. (a) or (b) = messages the official code silently corrupts. B2 (`DTE.encode` of " {text}\n"): out_of_support = OutOfSupportError, grammar = message grammar or tokenization round trip, capacity = more than 256 tokens.

| dataset | n | off out-of-set | off (a) unable | off (b) round trip fails | off (a) or (b) | off crash | B2 out_of_support | B2 grammar | B2 capacity |
|---|---|---|---|---|---|---|---|---|---|
| Drug | 3972 | 79.5% (3158/3972) | 40.6% (1614/3972) | 40.7% (1617/3972) | 40.7% (1617/3972) | 0.0% (1/3972) | 31.5% (1251/3972) | 0.0% (0/3972) | 0.1% (4/3972) |
| News | 6437 | 73.8% (4749/6437) | 37.1% (2385/6437) | 37.2% (2394/6437) | 37.2% (2394/6437) | 0.2% (10/6437) | 34.6% (2226/6437) | 0.0% (0/6437) | 0.0% (0/6437) |
| COVID-19 | 2000 | 73.5% (1470/2000) | 37.4% (747/2000) | 37.4% (747/2000) | 37.4% (747/2000) | 0.1% (1/2000) | 45.0% (899/2000) | 0.0% (0/2000) | 0.0% (0/2000) |
| Pooled | 12409 | 75.6% (9377/12409) | 38.2% (4746/12409) | 38.3% (4758/12409) | 38.3% (4758/12409) | 0.1% (12/12409) | 35.3% (4376/12409) | 0.0% (0/12409) | 0.0% (4/12409) |

Overlap (pooled, n = 12409):

- official out-of-set ∩ B2 out_of_support: 4096; only official: 5281; only B2: 280; neither: 2752
- official (a) or (b) ∩ B2 rejected (any reason): 1974; only official: 2784; only B2: 2406; neither: 5245

Bit strings: sentences (seed 42) accepted by the official code (no out-of-set step, round trip ok) and by B2. Raw B2 vs official bit strings are not comparable (B2 encodes " {text}\n" under its grammar, the official code encodes the raw sentence), so the comparison is on the raw token ids under N2 (exact interval) and N3 (port; bit string). The official code emits the whole 26-bit window bottom at the last token, so its bit count exceeds the interval's information content.

- **official logits (.venv-stegatext)** (200 sentences; 0 skipped because N2 or N3 rejected them): N3 bits == official bits 100.0% (200/200) (common prefix median 144 of 144 bits); official point (bits, zero padded) inside N2's exact interval 0.0% (0/200) (common prefix with N2's interval bottom median 22 bits); official bits − N2 −log2(interval width): mean +17.48, median +17.19 bits per sentence
- **this venv's logits (.venv)** (200 sentences; 1 skipped because N2 or N3 rejected them): N3 bits == official bits 0.0% (0/200) (common prefix median 21 of 144 bits); official point (bits, zero padded) inside N2's exact interval 0.0% (0/200) (common prefix with N2's interval bottom median 21 bits); official bits − N2 −log2(interval width): mean +17.48, median +17.19 bits per sentence

### B.1 Datasets (as released, `plaintext.txt`, non-empty stripped lines as in run_batch_encode.py)

| dataset | sentences | words/sentence (split on ' ', as Shen) | words/sentence (\w+|punct) | GPT-2 tokens/sentence | Shen reports (sentences / words) |
|---|---|---|---|---|---|
| Drug | 3972 | 19.01 | 22.22 | 26.50 | 3,972 / 19.01 |
| News | 6437 | 14.30 | 15.86 | 18.15 | 6,437 / 14.30 |
| COVID-19 | 2000 | 24.21 | 30.20 | 36.50 | 2,000 / 24.21 |
| Pooled | 12409 | 17.40 | 20.21 | 23.78 | – |

### B.2 Decoys of both decoders (Part B seeds; the official decoder on the first 1,000 seeds of each dataset block)

| dataset | B2 n | B2 tokens: mean / median | B2 stop: eom / seed exhausted / 256 tokens | official n | official tokens: mean / median | official stopped at 256 tokens | official max_step warning | official containing \n | official tokens up to first \n: mean |
|---|---|---|---|---|---|---|---|---|---|
| Drug | 3972 | 59.8 / 30 | 3325 / 596 / 51 | 1000 | 203.8 / 201 | 9.5% (95/1000) | 9.5% (95/1000) | 90.2% (902/1000) | 58.1 |
| News | 6437 | 60.4 / 31 | 5378 / 948 / 111 | 1000 | 203.0 / 202 | 6.6% (66/1000) | 6.6% (66/1000) | 91.8% (918/1000) | 59.2 |
| COVID-19 | 2000 | 59.1 / 29 | 1669 / 311 / 20 | 1000 | 201.8 / 200 | 7.3% (73/1000) | 7.3% (73/1000) | 90.9% (909/1000) | 57.5 |
| Pooled | 12409 | 60.0 / 30 | 10372 / 1855 / 182 | 3000 | 202.9 / 201 | 7.8% (234/3000) | 7.8% (234/3000) | 91.0% (2729/3000) | 58.2 |

Examples (same seed for both decoders; texts cut at 400 characters, newlines shown as ⏎):

- **B:drug:0** B2 (exhausted, 145 tokens): `At 3:12 am May 24, 2015 we received more trouble with the gold route ledge. After realizing that the CPU also tells us "pipeline below % star height," Someone on the UKMB4030 forum published a guide on how to pull the route once across the gap to keep it short. It sets up some aspects of the issue roughly: 1) you have to do the REW approach… Look up "compBinary #58, climb up break ledge, contact P`
  official (165 tokens): `These treacherous and unpredictable rollercoasters take riders from Atlanta's downtown to Kentucky's hotheros. In addition to stopping at Walt Disney World and Universal Studios, runners stop down Corn Exchange, Hurricane stops at Milwaukee, starting at Madagascar. What you'll be facing at each stop is a tremendous nostalgia trip, which might soon be like a ripe popcorn taste unlike anything you'v`
- **B:drug:1** B2 (eom, 10 tokens): `NOW! More FAQs on the Elves!`
  official (165 tokens): `DISCLAIMER: Day 4 of my recon mission will be tomorrow, starting at 10am local time. Daily level history is revised. I don't plan on working through evasive orders. Today's zombies will return us to our prior course entry point, for now, we have the most heavy information yet. I am scrimping on my beam rifle and versatile forces behind the scenes as well. But at least we're about to sic the heroes`
- **B:cnn_dm:0** B2 (eom, 11 tokens): `were taking risks revealed during a recent NHS inspection.`
  official (204 tokens): `What is 'Priority Selling'⏎⏎Priority Selling is the consumption of higher priced goods at more favourable prices than other products.⏎⏎BREAKING DOWN 'Priority Selling'⏎⏎Priority Selling generally operates in sectors such as hospitality and airport delivery where consumers drive profit and selectively portion the potential savings from retailers. Therefore, some customers put money on travel packag`
- **B:cnn_dm:1** B2 (max_tokens, 256 tokens): `<<'If'>> <<replace $BlankChoice with $OtherUnknown>>You... spelled carefully. You don't need me to confuse this 'something' with 'nothing'... <<Pause>>You think of me coz so quick! I couldn't catch you misreading my motions when I swung myself backwards a few times! My silhouette disappearing instantaneously from your vision as it caught your eye.<</replace>> <<If $BlankChoice is "$OtherUnknown" a`
  official (181 tokens): `Air Bender Bush Con⏎⏎We're at Crazy Bottom Brewery! Cease and desist for any dining indecency while this adventure awaits you. For those on Colby are Proud. For those who are not, here's that free beer on tap. And here's what makes this exclusive Air Bender tour Cuba special. There's not a lot of beer at Crazy Bottom but a few delicious hops at the bar (that're ours by the way). A few minutes walk`
- **B:covid_19:0** B2 (eom, 28 tokens): `================ Required! Probably the best CHD demo where asilweR is used. Author : X370_StupidKnown`
  official (178 tokens): `After Toby charged me $75 for my purchase of his unmarked, flat-screen TV hooked up to an old IKEA TV, I finally got value from a dealer in Winnipeg called Canada Safewave for a replacement Windows 8 PC (included in the advertised unit at $281 including shipping) that came just a few years later with virtually nothing in the way of parts (PC components, power supplies, related tools at less than $`
- **B:covid_19:1** B2 (eom, 18 tokens): `"The cliff notes have not been published, we expect it to occur very soon."`
  official (196 tokens): `A lengthy column by Jack Pitney in Monday's New York Times skews badly at the allegations against Armando Franco, Juan Manuel Marquez's teammate, in the death of Jose Giovinco. Pitney makes a very interesting point, explaining, among other things:⏎⏎[T]heSF Giants by their own admission seem to know very little about Jesse Martínez's last blocks, missed gas spots, and fading stare. The papers about`

### B.3 Perplexity under gpt2-medium (decoy ids as generated, conditioned on <|endoftext|>; full softmax unless noted)

Liu Table I (SAAC): **PPL 71.82**. Liu's example decoys are multi-sentence, so the uncut official decoys (encode_saac runs until all 1024 bits are consumed, max 256 tokens) are the closest comparison to Liu's PPL; B2 and the cut official decoys are single lines.

| impl | dataset | n | tokens/msg | excluded (≤1 token/empty) | PPL mean | PPL median | PPL corpus | PPL mean excl | PPL median excl | PPL corpus excl | PPL Shen-style mean | Shen-style: msgs excluded (token with P = 0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 (all seeds) | Drug | 3972 | 59.8 | 3 | 1879.23 | 81.03 | 50.67 | 1868.78 | 81.00 | 50.66 | 1959.16 | 186 |
| B2 (all seeds) | News | 6437 | 60.4 | 3 | 2186.50 | 83.98 | 50.94 | 2182.04 | 83.98 | 50.96 | 2291.23 | 333 |
| B2 (all seeds) | COVID-19 | 2000 | 59.1 | 1 | 2681.99 | 81.61 | 54.24 | 2675.48 | 81.48 | 54.24 | 2814.88 | 109 |
| B2 (all seeds) | Pooled | 12409 | 60.0 | 7 | 2168.01 | 82.59 | 51.36 | 2161.32 | 82.55 | 51.37 | 2268.57 | 628 |
| B2 (official's 3,000 seeds) | Drug | 1000 | 61.7 | 0 | 2243.35 | **76.03** ◀ | 47.42 | 2243.35 | 76.03 | 47.42 | 2342.17 | 47 |
| B2 (official's 3,000 seeds) | News | 1000 | 57.6 | 0 | 1802.13 | 86.08 | 49.52 | 1802.13 | 86.08 | 49.52 | 1866.42 | 40 |
| B2 (official's 3,000 seeds) | COVID-19 | 1000 | 57.1 | 1 | 3226.40 | 82.06 | 56.07 | 3213.92 | 81.73 | 56.06 | 3368.40 | 50 |
| B2 (official's 3,000 seeds) | Pooled | 3000 | 58.8 | 1 | 2423.96 | 81.75 | 50.78 | 2419.53 | 81.73 | 50.77 | 2523.17 | 137 |
| official (uncut) | Drug | 1000 | 203.8 | 0 | 45.10 | 38.47 | 34.26 | 45.10 | 38.47 | 34.26 | 44.95 | 0 |
| official (uncut) | News | 1000 | 203.0 | 0 | 45.83 | 37.92 | 35.36 | 45.83 | 37.92 | 35.36 | 45.70 | 0 |
| official (uncut) | COVID-19 | 1000 | 201.8 | 0 | 48.33 | 39.15 | 36.38 | 48.33 | 39.15 | 36.38 | 48.18 | 0 |
| official (uncut) | Pooled | 3000 | 202.9 | 0 | 46.42 | 38.36 | 35.32 | 46.42 | 38.36 | 35.32 | 46.28 | 0 |
| official (cut at first \n) | Drug | 1000 | 58.1 | 0 | 90.14 | 42.28 | 40.55 | 90.14 | 42.28 | 40.55 | 89.87 | 0 |
| official (cut at first \n) | News | 1000 | 59.2 | 1 | 85.98 | 41.01 | 42.11 | 84.67 | 40.99 | 42.11 | 85.60 | 0 |
| official (cut at first \n) | COVID-19 | 1000 | 57.5 | 1 | 89.27 | 42.18 | 42.21 | 87.97 | 42.07 | 42.20 | 88.94 | 0 |
| official (cut at first \n) | Pooled | 3000 | 58.2 | 2 | 88.46 | 41.73 | 41.62 | 87.59 | 41.73 | 41.61 | 88.13 | 0 |

Reference, real sentences (raw tokenization, given <|endoftext|>):

| dataset | n | tokens/msg | PPL mean | PPL median | PPL corpus |
|---|---|---|---|---|---|
| Drug | 3972 | 26.50 | 900.61 | 351.23 | 243.48 |
| News | 6437 | 18.15 | 291.12 | 166.17 | 159.79 |
| COVID-19 | 2000 | 36.50 | 137.58 | 82.34 | 71.83 |
| Pooled | 12409 | 23.78 | 461.46 | 175.99 | 152.37 |

Closest PPL variant to Liu's 71.82: B2 (official's 3,000 seeds), Drug, PPL median = 76.03 (|Δ| = 4.21); among pooled rows: B2 (official's 3,000 seeds), PPL median excl = 81.73 (|Δ| = 9.91). 'excl' = decoys with ≤ 1 token or empty text removed. 'Shen-style' = per-message exp(mean NLL) with <|endoftext|> and "\n\n" masked, as saac.py computes its ppl; messages containing a token with P = 0 under that masking (B2 can emit <|endoftext|>) are left out and counted.

### B.4 KL variants

Liu Table I (SAAC): **D_KL 2.6955** (unit and definition not stated).

- −log2 Z_K: Shen's D_KL(Q‖P_LM) of the truncated distribution, per step = −log2 of the LM mass kept. /token = mean over all steps; /msg = mean over messages of the per-message sum (bits). Three P_LM: raw GPT-2 softmax; GPT-2 with <|endoftext|> and "\n\n" masked (the official P); and for B2 the distribution renormalized over B2's message grammar (the distribution B2's nucleus is computed on). Official kept sets are rebuilt from its returned topk_list on this venv's logits.
- Shen kl()/token: saac.py's own kl(q, logq, logp) with the quantized q (official: returned avg_KL, mean over messages; B2: same formula with B2's 2^32 quantization).
- Unigram: word unigrams (lowercase, \w+|punct), add-one smoothing over the joint vocabulary; decoys of each dataset block vs that dataset's sentences, pooled vs the union.

| impl | dataset | n | −log2 Z_K/token (raw GPT-2) | −log2 Z_K/msg (raw GPT-2) | −log2 Z_K/token (P w/o EOT,\n\n) | −log2 Z_K/msg (P w/o EOT,\n\n) | −log2 Z_K/token (B2 grammar) | −log2 Z_K/msg (B2 grammar) | Shen kl()/token | uni D(decoy‖data) nats | uni D(decoy‖data) bits | uni D(data‖decoy) nats | uni D(data‖decoy) bits | Shen kl(): steps = ∞ % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 (all seeds) | Drug | 3972 | 0.2740 | 16.40 | 0.2723 | 16.30 | 0.0090 | 0.5407 | 0.8487 | 1.2018 | 1.7338 | 1.0148 | 1.4641 | 68.72 |
| B2 (all seeds) | News | 6437 | 0.2716 | 16.41 | 0.2698 | 16.30 | 0.0090 | 0.5442 | 0.8567 | 0.7514 | 1.0840 | 0.4534 | 0.6542 | 69.31 |
| B2 (all seeds) | COVID-19 | 2000 | 0.2777 | 16.40 | 0.2759 | 16.29 | 0.0091 | 0.5388 | 0.9062 | 0.7620 | 1.0993 | 0.7322 | 1.0563 | 70.33 |
| B2 (all seeds) | Pooled | 12409 | 0.2733 | 16.40 | 0.2716 | 16.30 | 0.0090 | 0.5422 | 0.8617 | 0.5961 | 0.8600 | 0.5475 | 0.7899 | 69.28 |
| B2 (official's 3,000 seeds) | Drug | 1000 | 0.2661 | 16.42 | 0.2643 | 16.31 | 0.0090 | 0.5534 | 0.7830 | 1.2208 | **1.7612** ◀ | 1.0390 | 1.4989 | 67.09 |
| B2 (official's 3,000 seeds) | News | 1000 | 0.2841 | 16.37 | 0.2824 | 16.27 | 0.0090 | 0.5194 | 0.8760 | 0.6986 | 1.0078 | 0.4540 | 0.6550 | 68.54 |
| B2 (official's 3,000 seeds) | COVID-19 | 1000 | 0.2871 | 16.40 | 0.2849 | 16.28 | 0.0092 | 0.5242 | 0.9704 | 0.7774 | 1.1216 | 0.7143 | 1.0305 | 71.37 |
| B2 (official's 3,000 seeds) | Pooled | 3000 | 0.2788 | 16.40 | 0.2769 | 16.29 | 0.0090 | 0.5323 | 0.8697 | 0.5960 | 0.8599 | 0.5237 | 0.7555 | 68.95 |
| official (uncut) | Drug | 1000 | 0.0436 | 8.8765 | 0.0375 | 7.6323 | – | – | 0.0394 | 0.7895 | 1.1390 | 0.9722 | 1.4025 | – |
| official (uncut) | News | 1000 | 0.0417 | 8.4637 | 0.0380 | 7.7099 | – | – | 0.0398 | 0.3382 | 0.4879 | 0.3192 | 0.4605 | – |
| official (uncut) | COVID-19 | 1000 | 0.0436 | 8.8020 | 0.0385 | 7.7735 | – | – | 0.0406 | 0.6850 | 0.9882 | 0.7287 | 1.0512 | – |
| official (uncut) | Pooled | 3000 | 0.0430 | 8.7141 | 0.0380 | 7.7052 | – | – | 0.0399 | 0.3295 | 0.4753 | 0.4585 | 0.6614 | – |
| official (cut at first \n) | Drug | 1000 | 0.0223 | 1.2949 | 0.0195 | 1.1353 | – | – | – | 0.8051 | 1.1615 | 0.9729 | 1.4036 | – |
| official (cut at first \n) | News | 1000 | 0.0207 | 1.2248 | 0.0180 | 1.0642 | – | – | – | 0.3651 | 0.5268 | 0.3285 | 0.4739 | – |
| official (cut at first \n) | COVID-19 | 1000 | 0.0227 | 1.3048 | 0.0194 | 1.1123 | – | – | – | 0.6465 | 0.9328 | 0.6644 | 0.9586 | – |
| official (cut at first \n) | Pooled | 3000 | 0.0219 | 1.2748 | 0.0190 | 1.1039 | – | – | – | 0.3388 | 0.4888 | 0.4248 | 0.6128 | – |

Closest KL variant to Liu's 2.6955: B2 (official's 3,000 seeds), Drug, uni D(decoy‖data) bits = 1.7612 (|Δ| = 0.9343); among pooled rows: official (cut at first \n), −log2 Z_K/msg (raw GPT-2) = 1.2748 (|Δ| = 1.4207). B2's Shen kl() is the mean over finite steps (B2's kept set can contain <|endoftext|> or "

", which the official P assigns 0; share of such steps in the last column).

Share of steps where the kept set violates the bound (−log2 Z_K > δ = 0.01):

| impl | dataset | steps −log2 Z_K>δ (raw GPT-2) % | steps −log2 Z_K>δ (P w/o EOT,\n\n) % | steps −log2 Z_K>δ (B2 grammar) % | Shen kl(): steps = ∞ % |
|---|---|---|---|---|---|
| B2 (all seeds) | Drug | 78.13 | 33.04 | 0.00 | 68.72 |
| B2 (all seeds) | News | 78.34 | 33.31 | 0.00 | 69.31 |
| B2 (all seeds) | COVID-19 | 79.77 | 33.74 | 0.00 | 70.33 |
| B2 (all seeds) | Pooled | 78.50 | 33.29 | 0.00 | 69.28 |
| B2 (official's 3,000 seeds) | Drug | 76.83 | 31.70 | 0.00 | 67.09 |
| B2 (official's 3,000 seeds) | News | 77.97 | 32.85 | 0.00 | 68.54 |
| B2 (official's 3,000 seeds) | COVID-19 | 80.57 | 34.80 | 0.00 | 71.37 |
| B2 (official's 3,000 seeds) | Pooled | 78.41 | 33.08 | 0.00 | 68.95 |
| official (uncut) | Drug | 88.51 | 87.50 | – | – |
| official (uncut) | News | 89.28 | 88.30 | – | – |
| official (uncut) | COVID-19 | 90.00 | 89.02 | – | – |
| official (uncut) | Pooled | 89.26 | 88.27 | – | – |
| official (cut at first \n) | Drug | 91.38 | 90.45 | – | – |
| official (cut at first \n) | News | 91.77 | 90.92 | – | – |
| official (cut at first \n) | COVID-19 | 91.70 | 90.88 | – | – |
| official (cut at first \n) | Pooled | 91.62 | 90.75 | – | – |


## Regression check

Run on 2026-11-13, after all validation runs, in the project `.venv`.

| check | command | result |
|---|---|---|
| B1 unit tests | `python scripts/test_b1.py` | exit 0, "all B1 tests passed" (39 "ok" lines) |
| DailyDialog exact recovery, B2, 5 test dialogs | `python scripts/eval_dte.py --model gpt2-medium --saac-delta 0.01 --variants B2 --decoy-variants B2 --xproc-variants B2 --n-dialogs 5 --n-decoy 5 --split test --out <scratchpad>` (output outside the repository) | 48 messages, exact recovery 100.0%, recovery failures 0; fresh-process decode identical 1.0; 2 overflow and 1 out-of-support messages (dialogs fully encoded 60.0%) |
| project `.venv` unchanged | `pip freeze` before vs after (`pip_freeze_venv_before.txt`, `pip_freeze_venv_after.txt`) | identical (123 lines) |
| git status (branch main, HEAD a59079e) | `git status --porcelain --untracked-files=all` | only untracked new paths: `outputs/b2_validation/`, `scripts/b2val_coders.py`, `scripts/b2val_convert_weights.py`, `scripts/b2val_official.py`, `scripts/b2val_oldlogits.py`, `scripts/b2val_ours.py`, `scripts/b2val_report.py`; no modified tracked files; `data/processed/stegatext/` and `.venv-stegatext/` are gitignored |
| StegaText clone unmodified | `git -C data/processed/stegatext/StegaText status --porcelain` | clean, HEAD 125f1b23b2ff0316320ad5aa3a7db1f029129a1d |

## Part B, additional run: Liu-faithful seed length

Task section "B.3"; the earlier sections above are unchanged (the existing "B.3 Perplexity" heading is the 1024-bit run). Scripts: `scripts/b2val_b3_ours.py` (.venv), `scripts/b2val_b3_official.py` (.venv-stegatext), `scripts/b2val_b3_report.py`. Outputs: `outputs/b2_validation/b3/`.

### Setup

- Sentences: the first 1,000 of each Shen dataset (drug, cnn_dm, covid_19), the sentences whose seeds the official Part B decoder used; same gpt2-medium weights, δ = 0.01, topk = 50, context "" (prompt [<|endoftext|>]).
- L = length of the bit string returned by the official `decode_saac` (text → bits) for the sentence (`official/encode.jsonl`). It includes the bits `decode_saac` emits from its 26-bit window at the last token (A.2).
- Skipped: sentences in the official rejection set of A.2, (a) "Unable to fix BPE error", (b) round trip fails, or a crash.
- Seeds: `random.Random(42)`, one stream, `getrandbits(L)` per kept sentence in sentence order (drug, cnn_dm, covid_19), as an L-bit string, MSB first (`b3/seeds.jsonl`).
- official: `encode_saac` (bits → text, unmodified) on the L bits, until all L bits are consumed or 256 steps (its own rule). One warm-up decode runs first.
- B2 (our coder, official stopping rule): per step src/dte.py's B2 distribution and pick rule unchanged (message grammar mask, saac_mask, 32-bit quantization, token-id CDF order); the decode point is the L seed bits followed by "1" and 63 zeros (the midpoint of the seed's 2^-L cell; zero padding puts the point on the cell edge, where the interval rarely falls inside the cell); no stop at the terminal "\n" token; stop when the interval fixes all L leading bits, or after 256 tokens. Decoded text = tokenizer decode of all ids.
- Sentences per decoy: segments of the stripped text split after `.`, `!` or `?` followed by whitespace, and at newlines, counting segments that contain a word character.
- PPL and KL: as in Part B (B.3, B.4 and Assumptions): full gpt2-medium softmax given <|endoftext|>; official kept sets rebuilt from `topk_list` on .venv logits; B2 statistics from the logits its decoder used; unigram KL vs all sentences of the dataset (pooled: the union).

### Sentences and skips

| dataset | sentences | (a) unable | (b) round trip fails | crash | skipped (a or b or crash) | kept |
|---|---|---|---|---|---|---|
| Drug | 1000 | 416 | 416 | 0 | 416 | 584 |
| News | 1000 | 358 | 360 | 2 | 360 | 640 |
| COVID-19 | 1000 | 382 | 382 | 0 | 382 | 618 |
| Pooled | 3000 | 1156 | 1158 | 2 | 1158 | 1842 |

### Bit length and decoy length

| impl | dataset | n | L bits: mean / median | tokens: mean / median | sentences: mean / median | contains \n | stop |
|---|---|---|---|---|---|---|---|
| official (encode_saac) | Drug | 584 | 192.0 / 156.0 | 47.9 / 37.0 | 2.9 / 2.0 | 51.9% (303/584) | bits consumed 579, 256 steps 5 |
| official (encode_saac) | News | 640 | 150.6 / 147.0 | 38.2 / 34.0 | 2.4 / 2.0 | 52.2% (334/640) | bits consumed 636, 256 steps 4 |
| official (encode_saac) | COVID-19 | 618 | 252.6 / 239.0 | 61.3 / 55.0 | 3.5 / 3.0 | 64.1% (396/618) | bits consumed 610, 256 steps 8 |
| official (encode_saac) | Pooled | 1842 | 198.0 / 172.0 | 49.0 / 42.0 | 2.9 / 2.0 | 56.1% (1033/1842) | bits consumed 1825, 256 steps 17 |
| B2 (our coder, official stopping rule) | Drug | 584 | 192.0 / 156.0 | 37.8 / 29.0 | 2.5 / 2.0 | 47.9% (280/584) | bits consumed 581, max steps 3 |
| B2 (our coder, official stopping rule) | News | 640 | 150.6 / 147.0 | 28.4 / 25.0 | 2.0 / 2.0 | 46.2% (296/640) | bits consumed 639, max steps 1 |
| B2 (our coder, official stopping rule) | COVID-19 | 618 | 252.6 / 239.0 | 50.1 / 44.0 | 3.0 / 3.0 | 60.0% (371/618) | bits consumed 615, max steps 3 |
| B2 (our coder, official stopping rule) | Pooled | 1842 | 198.0 / 172.0 | 38.7 / 32.0 | 2.5 / 2.0 | 51.4% (947/1842) | bits consumed 1835, max steps 7 |
| Liu et al. Table II decoys (as stated in the task) | – | – | – | about 40–60 | 2–3 | – | – |

### Perplexity (gpt2-medium)

| impl | dataset | n | excluded (≤1 token/empty) | Shen-style: msgs excluded (token with P = 0) | PPL mean | PPL median | PPL corpus | PPL mean excl | PPL median excl | PPL corpus excl | PPL Shen-style mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Liu et al. (Table I) | – | – | – | – | 71.82 | 71.82 | 71.82 | 71.82 | 71.82 | 71.82 | 71.82 |
| official (encode_saac) | Drug | 584 | 0 | 0 | 54.92 | 34.33 | 25.04 | 54.92 | 34.33 | 25.04 | 54.78 |
| official (encode_saac) | News | 640 | 0 | 0 | 50.77 | 34.63 | 25.94 | 50.77 | 34.63 | 25.94 | 50.67 |
| official (encode_saac) | COVID-19 | 618 | 0 | 0 | 44.54 | 33.06 | 23.98 | 44.54 | 33.06 | 23.98 | 44.44 |
| official (encode_saac) | Pooled | 1842 | 0 | 0 | 49.99 | 33.95 | 24.83 | 49.99 | 33.95 | 24.83 | 49.88 |
| B2 (our coder, official stopping rule) | Drug | 584 | 0 | 19 | 222.52 | 79.35 | 48.93 | 222.52 | 79.35 | 48.93 | 205.13 |
| B2 (our coder, official stopping rule) | News | 640 | 0 | 14 | 265.81 | 94.90 | 66.05 | 265.81 | 94.90 | 66.05 | 268.44 |
| B2 (our coder, official stopping rule) | COVID-19 | 618 | 0 | 25 | 116.26 | **67.70** ◀ | 44.00 | 116.26 | 67.70 | 44.00 | 117.35 |
| B2 (our coder, official stopping rule) | Pooled | 1842 | 0 | 58 | 201.91 | 79.27 | 50.44 | 201.91 | 79.27 | 50.44 | 198.17 |

Closest PPL variant to Liu's 71.82: B2 (our coder, official stopping rule), COVID-19, PPL median = 67.70 (|Δ| = 4.12); among pooled rows: B2 (our coder, official stopping rule), PPL median = 79.27 (|Δ| = 7.45). Columns as in B.3.

### KL variants

| impl | dataset | n | Shen kl(): steps = ∞ % | −log2 Z_K/token (raw GPT-2) | −log2 Z_K/msg (raw GPT-2) | −log2 Z_K/token (P w/o EOT,\n\n) | −log2 Z_K/msg (P w/o EOT,\n\n) | −log2 Z_K/token (B2 grammar) | −log2 Z_K/msg (B2 grammar) | Shen kl()/token | uni D(decoy‖data) nats | uni D(decoy‖data) bits | uni D(data‖decoy) nats | uni D(data‖decoy) bits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Liu et al. (Table I) | – | – | – | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 |
| official (encode_saac) | Drug | 584 | – | 0.1468 | 7.0265 | 0.1356 | 6.4890 | – | – | 0.1755 | 0.8796 | 1.2690 | 0.9630 | 1.3893 |
| official (encode_saac) | News | 640 | – | 0.1517 | 5.7987 | 0.1491 | 5.6970 | – | – | 0.1690 | 0.4361 | 0.6292 | 0.3827 | 0.5522 |
| official (encode_saac) | COVID-19 | 618 | – | 0.1063 | 6.5227 | 0.0986 | 6.0448 | – | – | 0.1188 | 0.6667 | 0.9619 | 0.6543 | 0.9440 |
| official (encode_saac) | Pooled | 1842 | – | 0.1312 | 6.4309 | 0.1237 | 6.0648 | – | – | 0.1542 | 0.3897 | 0.5622 | 0.4314 | 0.6224 |
| B2 (our coder, official stopping rule) | Drug | 584 | 68.38 | 0.4275 | 16.16 | 0.4253 | 16.08 | 0.0086 | 0.3257 | 1.3242 | 1.1931 | 1.7213 | 1.0145 | 1.4636 |
| B2 (our coder, official stopping rule) | News | 640 | 69.82 | 0.5661 | 16.09 | 0.5631 | 16.00 | 0.0088 | 0.2502 | **1.8435** ◀ | 0.7027 | 1.0137 | 0.5309 | 0.7660 |
| B2 (our coder, official stopping rule) | COVID-19 | 618 | 67.44 | 0.3254 | 16.30 | 0.3231 | 16.19 | 0.0086 | 0.4308 | 0.9727 | 0.7489 | 1.0804 | 0.6810 | 0.9824 |
| B2 (our coder, official stopping rule) | Pooled | 1842 | 68.34 | 0.4185 | 16.18 | 0.4161 | 16.09 | 0.0087 | 0.3347 | 1.2935 | 0.6054 | 0.8734 | 0.5165 | 0.7452 |

Closest KL variant to Liu's 2.6955: B2 (our coder, official stopping rule), News, Shen kl()/token = 1.8435 (|Δ| = 0.8520); among pooled rows: B2 (our coder, official stopping rule), Shen kl()/token = 1.2935 (|Δ| = 1.4020). Columns as in B.4; B2's Shen kl() is the mean over finite steps (share of infinite steps in the last column); the infinite steps are steps where B2's kept set contains <|endoftext|> (id 50256), which src/dte.py's MessageVocab allows as a body token and the official P masks (58 of 1842 B2 decoys contain it).

### Example decoys (official run; first 3 kept sentences of each dataset; newlines shown as ⏎)

- **drug:1** (L = 153 bits, 30 tokens, 1 sentences): `What you'll learn When you get your Nationals Force Membership discount code, I will send you the DontLack20's Battle Report with the following`
- **drug:2** (L = 189 bits, 46 tokens, 6 sentences): `Seaside Station, Liberia⏎⏎Dated in 2013⏎⏎Best Time to visit: Summer, summer. Hot and humid outside. Sub-Sahara air is perfect for this beautiful spot. Never too hot or too humid`
- **drug:3** (L = 191 bits, 49 tokens, 3 sentences): `SALT LAKE CITY — Trenton Cain just might be the future NCAA leader in goals for each tournament. (Previous leader: Curtis Glaser, 2009 South Dakota State)⏎⏎Two of the nation's top goal-scoring prospects are headed`
- **cnn_dm:0** (L = 151 bits, 37 tokens, 2 sentences): `I'll be living with myself no doubt for the rest of my life, but I cannot stop associating with Chelsea that way. They could have made me a good laggard and`
- **cnn_dm:2** (L = 99 bits, 31 tokens, 3 sentences): `Anonymous Dump Expired Account Data copied!⏎⏎An anonymous email sent from a dummy email account has disappeared.⏎⏎The email was sent from an`
- **cnn_dm:3** (L = 62 bits, 15 tokens, 1 sentences): `The Incas extracted water from Galapagos and would call them "the`
- **covid_19:1** (L = 319 bits, 80 tokens, 2 sentences): `A man who was killed on a lorry in a sex act at Calais is understood to have been part of a pilot group for Britain's new gender policy.⏎⏎The 30-year-old man had gone out with groups of about 20 women to track men being taken back to a derelict pub, rode a milk truck across to the girls' hostel in Solihull, south Wales`
- **covid_19:3** (L = 226 bits, 41 tokens, 3 sentences): `Oh Ghana, it soooooo is overload! Tsugaru Wada is a Chinese exhibition artist from that city riding a mountain bike at 4am cold by the city centre. He is so excited about`
- **covid_19:6** (L = 157 bits, 80 tokens, 9 sentences): `No JavaScript? We need that :(⏎⏎New at SubtleTV! Close⏎⏎See More⏎⏎Watch whats trending around the web.⏎⏎Discover the best videos.⏎⏎What to Watch⏎⏎Video: Video: Drake & Future - Cocaine (Retro Grime Remix) In this retro grime playlist, Drake and Future grab a cool beat beating each other hard before empty-`

### Regression check (after this run)

Run on 2026-11-13 after the runs of this section, in the project `.venv`.

| check | command | result |
|---|---|---|
| B1 unit tests | `python scripts/test_b1.py` | exit 0, "all B1 tests passed" (39 "ok" lines) |
| DailyDialog exact recovery, B2, 5 test dialogs | `python scripts/eval_dte.py --model gpt2-medium --saac-delta 0.01 --variants B2 --decoy-variants B2 --xproc-variants B2 --n-dialogs 5 --n-decoy 5 --split test --out <scratchpad>` (output outside the repository) | 48 messages, exact recovery 100.0%, recovery failures 0; fresh-process decode identical 1.0; 2 overflow and 1 out-of-support messages (dialogs fully encoded 60.0%) |
| project `.venv` unchanged | `pip freeze` vs `pip_freeze_venv_before.txt` (`b3/pip_freeze_venv_after.txt`) | identical |
| git status (branch main, HEAD 103702f), before appending this section | `git status --porcelain --untracked-files=all`, `git diff --stat` | untracked: `outputs/b2_validation/b3/` and `scripts/b2val_b3_official.py`, `scripts/b2val_b3_ours.py`, `scripts/b2val_b3_report.py`; no tracked file modified. Appending this section then modifies `outputs/b2_validation/summary.md` (append only) |
| StegaText clone unmodified | `git -C data/processed/stegatext/StegaText status --porcelain` | clean |

