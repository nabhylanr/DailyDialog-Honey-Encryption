# Security evaluation: distinguishing and key guessing

Label 1 = decoy, 0 = real, balanced classes. Real dialogs are the test dialogs FED scored at that length.
S1/S2/S4: logistic regression on standardized features, 5-fold stratified CV (seed 42), out-of-fold scores;
95% bootstrap CIs (1000 resamples). Ideal (attacker no better than chance): AUC = accuracy = 0.5.

- S1 statistics: words, distinct_1, distinct_2, question, word_len, punct
- S2 fluency: log-perplexity of the message tokens under gpt2-large
- S3 divergence: unigram KL (bits) between the real and the decoy corpus, add-one smoothing over the joint
  vocabulary. KL is a corpus-level measure, so it is compared against a null distribution, not given a CI.
- S4 DTE likelihood (attacker knows the scheme): bits per message and per token under the attacked scheme's
  model and context, built from the candidate's own history. A1-A4: Qwen2.5-0.5B + lora_base_r16_lr0.0001, k = 2, G = 10, spaCy. B2: gpt2-medium without context.
  **B2 approximation:** S4 scores B2 under gpt2-medium *without* SAAC truncation, not the truncated distribution
  B2 actually encodes with. Existing SAAC support (validation, outputs/runs/eval_b2_saac): 96.7% of 212 real messages and 80.0% of dialogs lie inside the truncated distribution.

Key guessing: each real dialog plus 99 decoys of the same source drawn from the pool, ranked by out-of-fold P(real); ties count against the attacker.
Assumption: all 100 candidate keys are equally likely a priori. Random-guess ideal for N = 100: Success@1 = 0.01, Success@10 = 0.10, MRR = H_100/100 = 0.052.

## 8 turns

Dialogs per class: A1 478, A2 478, A3 478, A4 478, B2 478

### Distinguishing (S1, S2, S4)

| Source | S1 AUC | S1 accuracy | S2 AUC | S2 accuracy | S4 AUC | S4 accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.902 [0.882, 0.921] | 0.834 [0.810, 0.859] | 0.983 [0.976, 0.990] | 0.945 [0.930, 0.958] | 0.679 [0.646, 0.713] | 0.631 [0.601, 0.660] |
| A2 | 0.741 [0.709, 0.772] | 0.687 [0.659, 0.714] | 0.912 [0.892, 0.929] | 0.840 [0.818, 0.862] | 0.811 [0.783, 0.839] | 0.760 [0.734, 0.788] |
| A3 | 0.869 [0.846, 0.890] | 0.802 [0.776, 0.827] | 0.974 [0.965, 0.982] | 0.927 [0.909, 0.942] | 0.737 [0.704, 0.768] | 0.688 [0.658, 0.714] |
| A4 | 0.668 [0.635, 0.703] | 0.627 [0.598, 0.655] | 0.889 [0.866, 0.909] | 0.813 [0.787, 0.837] | 0.791 [0.762, 0.819] | 0.715 [0.687, 0.742] |
| B2 | 0.998 [0.995, 1.000] | 0.995 [0.990, 0.999] | 0.985 [0.976, 0.992] | 0.956 [0.941, 0.969] | 0.990 [0.985, 0.994] | 0.960 [0.947, 0.973] |

### S3 divergence (bits)

D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / 1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real dialogs (239 each), mean over 1000 splits, same vocabulary and smoothing. Each half has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the smoothing) differs per source.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |
|---|---|---|---|---|---|---|---|
| A1 | 0.141 | 0.134 | 0.0010 | 0.146 | 0.134 | 0.0010 | 0.163 |
| A2 | 0.157 | 0.141 | 0.0010 | 0.156 | 0.141 | 0.0010 | 0.160 |
| A3 | 0.143 | 0.136 | 0.0010 | 0.143 | 0.136 | 0.0010 | 0.161 |
| A4 | 0.155 | 0.143 | 0.0010 | 0.156 | 0.143 | 0.0010 | 0.162 |
| B2 | 0.534 | 0.197 | 0.0010 | 0.551 | 0.196 | 0.0010 | 0.100 |

### Key guessing (N = 100)

| Source | S1 S@1 | S1 S@10 | S1 MRR | S2 S@1 | S2 S@10 | S2 MRR | S4 S@1 | S4 S@10 | S4 MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.220 | 0.743 | 0.410 | 0.805 | 0.954 | 0.866 | 0.079 | 0.337 | 0.165 |
| A2 | 0.069 | 0.370 | 0.164 | 0.266 | 0.707 | 0.411 | 0.092 | 0.435 | 0.198 |
| A3 | 0.241 | 0.688 | 0.368 | 0.751 | 0.935 | 0.813 | 0.111 | 0.360 | 0.193 |
| A4 | 0.050 | 0.245 | 0.122 | 0.220 | 0.667 | 0.368 | 0.094 | 0.448 | 0.204 |
| B2 | 0.860 | 1.000 | 0.928 | 0.377 | 0.994 | 0.604 | 0.605 | 0.987 | 0.747 |

### Level 0 (model-free): rejectable decoy dialogs (%)

| Source | Rejectable dialogs % |
|---|---|
| A1 | 9.8 |
| A2 | 11.5 |
| A3 | 12.1 |
| A4 | 10.0 |
| B2 | 94.8 |

### S4 inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 62.24 | 60.35 | 4.276 | 4.542 | 0 / 0 |
| A2 | 52.34 | 63.03 | 3.554 | 4.235 | 0 / 0 |
| A3 | 59.41 | 66.14 | 4.078 | 4.515 | 0 / 0 |
| A4 | 51.69 | 60.13 | 3.505 | 4.135 | 0 / 0 |
| B2 | 79.24 | 323.82 | 5.188 | 5.474 | 0 / 0 |

## 10 turns

Dialogs per class: A1 322, A2 322, A3 322, A4 322, B2 322

### Distinguishing (S1, S2, S4)

| Source | S1 AUC | S1 accuracy | S2 AUC | S2 accuracy | S4 AUC | S4 accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.932 [0.911, 0.951] | 0.865 [0.839, 0.890] | 0.991 [0.986, 0.996] | 0.961 [0.944, 0.977] | 0.663 [0.618, 0.706] | 0.632 [0.592, 0.669] |
| A2 | 0.767 [0.733, 0.800] | 0.719 [0.685, 0.755] | 0.923 [0.901, 0.942] | 0.851 [0.825, 0.876] | 0.814 [0.781, 0.844] | 0.758 [0.728, 0.792] |
| A3 | 0.894 [0.867, 0.917] | 0.806 [0.773, 0.835] | 0.985 [0.976, 0.992] | 0.941 [0.922, 0.958] | 0.715 [0.675, 0.753] | 0.680 [0.644, 0.716] |
| A4 | 0.721 [0.681, 0.761] | 0.669 [0.634, 0.705] | 0.926 [0.904, 0.945] | 0.854 [0.826, 0.882] | 0.833 [0.802, 0.864] | 0.781 [0.748, 0.812] |
| B2 | 0.998 [0.994, 1.000] | 0.992 [0.984, 0.998] | 0.989 [0.978, 0.996] | 0.966 [0.952, 0.980] | 0.994 [0.987, 0.999] | 0.969 [0.955, 0.981] |

### S3 divergence (bits)

D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / 1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real dialogs (161 each), mean over 1000 splits, same vocabulary and smoothing. Each half has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the smoothing) differs per source.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |
|---|---|---|---|---|---|---|---|
| A1 | 0.155 | 0.145 | 0.0010 | 0.161 | 0.145 | 0.0010 | 0.175 |
| A2 | 0.168 | 0.152 | 0.0010 | 0.165 | 0.152 | 0.0010 | 0.172 |
| A3 | 0.156 | 0.146 | 0.0010 | 0.153 | 0.146 | 0.0010 | 0.173 |
| A4 | 0.176 | 0.158 | 0.0010 | 0.178 | 0.158 | 0.0010 | 0.173 |
| B2 | 0.525 | 0.213 | 0.0010 | 0.543 | 0.213 | 0.0010 | 0.104 |

### Key guessing (N = 100)

| Source | S1 S@1 | S1 S@10 | S1 MRR | S2 S@1 | S2 S@10 | S2 MRR | S4 S@1 | S4 S@10 | S4 MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.475 | 0.829 | 0.588 | 0.842 | 0.978 | 0.896 | 0.047 | 0.289 | 0.134 |
| A2 | 0.043 | 0.407 | 0.154 | 0.168 | 0.770 | 0.374 | 0.025 | 0.488 | 0.163 |
| A3 | 0.345 | 0.705 | 0.465 | 0.811 | 0.963 | 0.862 | 0.043 | 0.370 | 0.159 |
| A4 | 0.043 | 0.339 | 0.134 | 0.255 | 0.761 | 0.425 | 0.062 | 0.543 | 0.188 |
| B2 | 0.792 | 1.000 | 0.896 | 0.447 | 0.991 | 0.676 | 0.649 | 0.997 | 0.806 |

### Level 0 (model-free): rejectable decoy dialogs (%)

| Source | Rejectable dialogs % |
|---|---|
| A1 | 10.9 |
| A2 | 14.9 |
| A3 | 12.1 |
| A4 | 13.0 |
| B2 | 97.2 |

### S4 inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 61.62 | 60.85 | 4.289 | 4.537 | 0 / 0 |
| A2 | 51.66 | 65.78 | 3.548 | 4.237 | 0 / 0 |
| A3 | 58.93 | 65.82 | 4.098 | 4.458 | 0 / 0 |
| A4 | 50.82 | 62.00 | 3.482 | 4.185 | 0 / 0 |
| B2 | 78.05 | 322.58 | 5.172 | 5.436 | 0 / 0 |
