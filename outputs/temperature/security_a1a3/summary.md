# Security evaluation: distinguishing and key guessing

Label 1 = decoy, 0 = real, balanced classes. Real dialogs are the test dialogs FED scored at that length.
Decoys of A1 from outputs/temperature/decoys_a/A1/decoys.jsonl.
Decoys of A3 from outputs/temperature/decoys_a/A3/decoys.jsonl.
S1/S2/S4: logistic regression on standardized features, 5-fold stratified CV (seed 42), out-of-fold scores;
95% bootstrap CIs (1000 resamples). Ideal (attacker no better than chance): AUC = accuracy = 0.5.

- S1 statistics: words, distinct_1, distinct_2, question, word_len, punct
- S2 fluency: log-perplexity of the message tokens under gpt2-large
- S3 divergence: unigram KL (bits) between the real and the decoy corpus, add-one smoothing over the joint
  vocabulary. KL is a corpus-level measure, so it is compared against a null distribution, not given a CI.
- S4 DTE likelihood (attacker knows the scheme): bits per message and per token under the attacked scheme's
  model and context, built from the candidate's own history. A1-A4: Qwen2.5-0.5B + lora_base_r16_lr0.0001, k = 2, G = 10, spaCy. B2: gpt2-medium without context. DTE temperature: A1 0.966, A3 0.941.
  **B2 approximation:** S4 scores B2 under gpt2-medium *without* SAAC truncation, not the truncated distribution
  B2 actually encodes with. Existing SAAC support (validation, outputs/runs/eval_b2_saac): 96.7% of 212 real messages and 80.0% of dialogs lie inside the truncated distribution.

Key guessing: each real dialog plus 99 decoys of the same source drawn from the pool, ranked by out-of-fold P(real); ties count against the attacker.
Assumption: all 100 candidate keys are equally likely a priori. Random-guess ideal for N = 100: Success@1 = 0.01, Success@10 = 0.10, MRR = H_100/100 = 0.052.

## 8 turns

Dialogs per class: A1 478, A3 478

### Distinguishing (S1, S2, S4)

| Source | S1 AUC | S1 accuracy | S2 AUC | S2 accuracy | S4 AUC | S4 accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.871 [0.848, 0.893] | 0.792 [0.765, 0.817] | 0.964 [0.953, 0.975] | 0.914 [0.896, 0.931] | 0.562 [0.526, 0.596] | 0.574 [0.544, 0.605] |
| A3 | 0.821 [0.795, 0.847] | 0.752 [0.725, 0.778] | 0.934 [0.916, 0.948] | 0.872 [0.849, 0.893] | 0.502 [0.465, 0.542] | 0.512 [0.481, 0.543] |

### S3 divergence (bits)

D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / 1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real dialogs (239 each), mean over 1000 splits, same vocabulary and smoothing. Each half has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the smoothing) differs per source.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |
|---|---|---|---|---|---|---|---|
| A1 | 0.141 | 0.130 | 0.0010 | 0.143 | 0.130 | 0.0010 | 0.165 |
| A3 | 0.144 | 0.130 | 0.0010 | 0.140 | 0.131 | 0.0010 | 0.165 |

### Key guessing (N = 100)

| Source | S1 S@1 | S1 S@10 | S1 MRR | S2 S@1 | S2 S@10 | S2 MRR | S4 S@1 | S4 S@10 | S4 MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.232 | 0.632 | 0.370 | 0.665 | 0.914 | 0.750 | 0.052 | 0.215 | 0.116 |
| A3 | 0.192 | 0.542 | 0.313 | 0.498 | 0.845 | 0.620 | 0.029 | 0.174 | 0.084 |

### Level 0 (model-free): rejectable decoy dialogs (%)

| Source | Rejectable dialogs % |
|---|---|
| A1 | 5.9 |
| A3 | 4.2 |

### S4 inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 62.30 | 55.20 | 4.279 | 4.216 | 0 / 0 |
| A3 | 59.54 | 56.31 | 4.085 | 4.030 | 0 / 0 |
