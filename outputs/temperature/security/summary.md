# Security evaluation: distinguishing and key guessing

Label 1 = decoy, 0 = real, balanced classes. Real dialogs are the test dialogs FED scored at that length.
Decoys of A2 from outputs/temperature/decoys_a/A2/decoys.jsonl.
Decoys of A4 from outputs/temperature/decoys_a/A4/decoys.jsonl.
S1/S2/S4: logistic regression on standardized features, 5-fold stratified CV (seed 42), out-of-fold scores;
95% bootstrap CIs (1000 resamples). Ideal (attacker no better than chance): AUC = accuracy = 0.5.

- S1 statistics: words, distinct_1, distinct_2, question, word_len, punct
- S2 fluency: log-perplexity of the message tokens under gpt2-large
- S3 divergence: unigram KL (bits) between the real and the decoy corpus, add-one smoothing over the joint
  vocabulary. KL is a corpus-level measure, so it is compared against a null distribution, not given a CI.
- S4 DTE likelihood (attacker knows the scheme): bits per message and per token under the attacked scheme's
  model and context, built from the candidate's own history. A1-A4: Qwen2.5-0.5B + lora_base_r16_lr0.0001, k = 2, G = 10, spaCy. B2: gpt2-medium without context. DTE temperature: A2 0.925, A4 0.922.
  **B2 approximation:** S4 scores B2 under gpt2-medium *without* SAAC truncation, not the truncated distribution
  B2 actually encodes with. Existing SAAC support (validation, outputs/runs/eval_b2_saac): 96.7% of 212 real messages and 80.0% of dialogs lie inside the truncated distribution.

Key guessing: each real dialog plus 99 decoys of the same source drawn from the pool, ranked by out-of-fold P(real); ties count against the attacker.
Assumption: all 100 candidate keys are equally likely a priori. Random-guess ideal for N = 100: Success@1 = 0.01, Success@10 = 0.10, MRR = H_100/100 = 0.052.

## 8 turns

Dialogs per class: A2 478, A4 478

### Distinguishing (S1, S2, S4)

| Source | S1 AUC | S1 accuracy | S2 AUC | S2 accuracy | S4 AUC | S4 accuracy |
|---|---|---|---|---|---|---|
| A2 | 0.674 [0.640, 0.707] | 0.640 [0.610, 0.672] | 0.713 [0.681, 0.745] | 0.651 [0.620, 0.681] | 0.546 [0.508, 0.581] | 0.543 [0.513, 0.574] |
| A4 | 0.654 [0.622, 0.690] | 0.618 [0.588, 0.648] | 0.695 [0.662, 0.728] | 0.643 [0.611, 0.672] | 0.557 [0.520, 0.595] | 0.553 [0.520, 0.584] |

### S3 divergence (bits)

D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / 1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real dialogs (239 each), mean over 1000 splits, same vocabulary and smoothing. Each half has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the smoothing) differs per source.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |
|---|---|---|---|---|---|---|---|
| A2 | 0.151 | 0.133 | 0.0010 | 0.144 | 0.134 | 0.0010 | 0.167 |
| A4 | 0.151 | 0.139 | 0.0010 | 0.147 | 0.139 | 0.0010 | 0.167 |

### Key guessing (N = 100)

| Source | S1 S@1 | S1 S@10 | S1 MRR | S2 S@1 | S2 S@10 | S2 MRR | S4 S@1 | S4 S@10 | S4 MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A2 | 0.033 | 0.272 | 0.114 | 0.073 | 0.308 | 0.160 | 0.010 | 0.153 | 0.066 |
| A4 | 0.015 | 0.234 | 0.094 | 0.040 | 0.287 | 0.134 | 0.008 | 0.140 | 0.062 |

### Level 0 (model-free): rejectable decoy dialogs (%)

| Source | Rejectable dialogs % |
|---|---|
| A2 | 3.8 |
| A4 | 4.4 |

### S4 inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A2 | 52.57 | 48.04 | 3.568 | 3.502 | 0 / 0 |
| A4 | 51.94 | 47.09 | 3.520 | 3.468 | 0 / 0 |
