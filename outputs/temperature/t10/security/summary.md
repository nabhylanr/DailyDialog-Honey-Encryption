# Security evaluation: distinguishing and key guessing

Label 1 = decoy, 0 = real, balanced classes. Real dialogs are the test dialogs FED scored at that length.
Decoys of A1 from outputs/temperature/t10/decoys_a/A1/decoys.jsonl.
Decoys of A2 from outputs/temperature/t10/decoys_a/A2/decoys.jsonl.
Decoys of A3 from outputs/temperature/t10/decoys_a/A3/decoys.jsonl.
Decoys of A4 from outputs/temperature/t10/decoys_a/A4/decoys.jsonl.
S1/S2/S4: logistic regression on standardized features, 5-fold stratified CV (seed 42), out-of-fold scores;
95% bootstrap CIs (1000 resamples). Ideal (attacker no better than chance): AUC = accuracy = 0.5.

- S1 statistics: words, distinct_1, distinct_2, question, word_len, punct
- S2 fluency: log-perplexity of the message tokens under gpt2-large
- S3 divergence: unigram KL (bits) between the real and the decoy corpus, add-one smoothing over the joint
  vocabulary. KL is a corpus-level measure, so it is compared against a null distribution, not given a CI.
- S4 DTE likelihood (attacker knows the scheme): bits per message and per token under the attacked scheme's
  model and context, built from the candidate's own history. A1-A4: Qwen2.5-0.5B + lora_base_r16_lr0.0001, k = 2, G = 10, spaCy. B2: gpt2-medium without context. DTE temperature: A1 0.966, A2 0.925, A3 0.941, A4 0.922, B2 1.
  **B2 approximation:** S4 scores B2 under gpt2-medium *without* SAAC truncation, not the truncated distribution
  B2 actually encodes with. Existing SAAC support (validation, outputs/runs/eval_b2_saac): 96.7% of 212 real messages and 80.0% of dialogs lie inside the truncated distribution.

Key guessing: each real dialog plus 99 decoys of the same source drawn from the pool, ranked by out-of-fold P(real); ties count against the attacker.
Assumption: all 100 candidate keys are equally likely a priori. Random-guess ideal for N = 100: Success@1 = 0.01, Success@10 = 0.10, MRR = H_100/100 = 0.052.

## 10 turns

Dialogs per class: A1 322, A2 322, A3 322, A4 322, B2 322

### Distinguishing (S1, S2, S4)

| Source | S1 AUC | S1 accuracy | S2 AUC | S2 accuracy | S4 AUC | S4 accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.906 [0.883, 0.927] | 0.812 [0.784, 0.842] | 0.979 [0.969, 0.989] | 0.936 [0.916, 0.955] | 0.557 [0.514, 0.599] | 0.570 [0.531, 0.607] |
| A2 | 0.686 [0.645, 0.725] | 0.641 [0.602, 0.679] | 0.753 [0.716, 0.789] | 0.679 [0.644, 0.716] | 0.521 [0.478, 0.568] | 0.534 [0.495, 0.573] |
| A3 | 0.842 [0.811, 0.870] | 0.762 [0.727, 0.795] | 0.956 [0.939, 0.970] | 0.894 [0.871, 0.916] | 0.529 [0.485, 0.576] | 0.516 [0.477, 0.553] |
| A4 | 0.591 [0.544, 0.634] | 0.568 [0.530, 0.606] | 0.741 [0.704, 0.777] | 0.697 [0.658, 0.733] | 0.479 [0.435, 0.528] | 0.506 [0.467, 0.542] |
| B2 | 0.998 [0.994, 1.000] | 0.992 [0.986, 0.998] | 0.989 [0.980, 0.996] | 0.966 [0.950, 0.978] | 0.994 [0.987, 0.999] | 0.969 [0.955, 0.981] |

### Adversarial advantage (S1, S2, S4)

Balanced accuracy and advantage = TPR - FPR at threshold 0.5 of the out-of-fold P(decoy) (= 2 x balanced accuracy - 1); maximum advantage = max over thresholds of TPR - FPR (Youden, threshold chosen on the evaluated data, an upper bound). 95% bootstrap CIs (1000 resamples). Ideal: 0.5, 0, 0.

| Source | S1 balanced acc. | S1 advantage | S1 max advantage | S2 balanced acc. | S2 advantage | S2 max advantage | S4 balanced acc. | S4 advantage | S4 max advantage |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.812 [0.781, 0.844] | 0.624 [0.561, 0.688] | 0.649 [0.613, 0.717] | 0.936 [0.917, 0.953] | 0.873 [0.835, 0.907] | 0.879 [0.847, 0.916] | 0.570 [0.531, 0.607] | 0.140 [0.062, 0.215] | 0.199 [0.142, 0.279] |
| A2 | 0.641 [0.603, 0.676] | 0.283 [0.206, 0.352] | 0.307 [0.253, 0.385] | 0.679 [0.643, 0.712] | 0.357 [0.286, 0.424] | 0.401 [0.350, 0.472] | 0.534 [0.496, 0.573] | 0.068 [-0.009, 0.145] | 0.115 [0.062, 0.197] |
| A3 | 0.762 [0.728, 0.794] | 0.525 [0.456, 0.588] | 0.543 [0.495, 0.610] | 0.894 [0.868, 0.918] | 0.789 [0.736, 0.836] | 0.798 [0.760, 0.851] | 0.516 [0.478, 0.553] | 0.031 [-0.044, 0.105] | 0.137 [0.093, 0.194] |
| A4 | 0.568 [0.528, 0.604] | 0.137 [0.057, 0.208] | 0.152 [0.104, 0.235] | 0.697 [0.662, 0.732] | 0.394 [0.325, 0.465] | 0.398 [0.336, 0.474] | 0.506 [0.467, 0.543] | 0.012 [-0.065, 0.087] | 0.031 [0.004, 0.112] |
| B2 | 0.992 [0.984, 0.998] | 0.984 [0.969, 0.997] | 0.994 [0.985, 1.000] | 0.966 [0.951, 0.980] | 0.932 [0.902, 0.959] | 0.938 [0.916, 0.966] | 0.969 [0.955, 0.981] | 0.938 [0.910, 0.963] | 0.950 [0.931, 0.976] |

### S3 divergence (bits)

D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / 1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real dialogs (161 each), mean over 1000 splits, same vocabulary and smoothing. Each half has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the smoothing) differs per source.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |
|---|---|---|---|---|---|---|---|
| A1 | 0.153 | 0.141 | 0.0010 | 0.156 | 0.141 | 0.0010 | 0.177 |
| A2 | 0.170 | 0.147 | 0.0010 | 0.163 | 0.147 | 0.0010 | 0.180 |
| A3 | 0.154 | 0.142 | 0.0010 | 0.151 | 0.142 | 0.0010 | 0.177 |
| A4 | 0.166 | 0.152 | 0.0010 | 0.161 | 0.152 | 0.0010 | 0.179 |
| B2 | 0.525 | 0.213 | 0.0010 | 0.543 | 0.213 | 0.0010 | 0.104 |

### Key guessing (N = 100)

| Source | S1 S@1 | S1 S@10 | S1 MRR | S2 S@1 | S2 S@10 | S2 MRR | S4 S@1 | S4 S@10 | S4 MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.460 | 0.739 | 0.546 | 0.839 | 0.947 | 0.872 | 0.059 | 0.233 | 0.115 |
| A2 | 0.047 | 0.304 | 0.137 | 0.106 | 0.444 | 0.220 | 0.003 | 0.146 | 0.058 |
| A3 | 0.087 | 0.606 | 0.258 | 0.727 | 0.888 | 0.773 | 0.031 | 0.220 | 0.097 |
| A4 | 0.003 | 0.177 | 0.059 | 0.062 | 0.357 | 0.156 | 0.006 | 0.081 | 0.044 |
| B2 | 0.792 | 1.000 | 0.896 | 0.447 | 0.991 | 0.676 | 0.649 | 0.997 | 0.806 |

### Level 0 (model-free): rejectable decoy dialogs (%)

| Source | Rejectable dialogs % |
|---|---|
| A1 | 8.1 |
| A2 | 5.0 |
| A3 | 6.8 |
| A4 | 5.6 |
| B2 | 97.2 |

### S4 inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 61.68 | 55.32 | 4.292 | 4.215 | 0 / 0 |
| A2 | 51.89 | 47.99 | 3.561 | 3.514 | 0 / 0 |
| A3 | 59.07 | 58.23 | 4.106 | 4.017 | 0 / 0 |
| A4 | 51.05 | 49.42 | 3.496 | 3.517 | 0 / 0 |
| B2 | 78.05 | 322.58 | 5.172 | 5.436 | 0 / 0 |
