# Security evaluation: distinguishing and key guessing

Label 1 = decoy, 0 = real, balanced classes. Real dialogs are the test dialogs FED scored at that length.
S1/S2/S4: logistic regression on standardized features, 5-fold stratified CV (seed 42), out-of-fold scores;
95% bootstrap CIs (1000 resamples). Ideal (attacker no better than chance): AUC = accuracy = 0.5.

- S1 statistics: words, distinct_1, distinct_2, question, word_len, punct
- S2 fluency: log-perplexity of the message tokens under gpt2-large
- S3 divergence: unigram KL (bits) between the real and the decoy corpus, add-one smoothing over the joint
  vocabulary. KL is a corpus-level measure, so it is compared against a null distribution, not given a CI.
- S4 DTE likelihood (attacker knows the scheme): bits per message and per token under the attacked scheme's
  model and context, built from the candidate's own history. A1-A4: Qwen2.5-0.5B + lora_base_r16_lr0.0001, k = 2, G = 10, spaCy. B2: gpt2-medium without context. DTE temperature: A1 1, A2 1, A3 1, A4 1, B2 1.
  **B2 approximation:** S4 scores B2 under gpt2-medium *without* SAAC truncation, not the truncated distribution
  B2 actually encodes with. Existing SAAC support (validation, outputs/runs/eval_b2_saac): 96.7% of 212 real messages and 80.0% of dialogs lie inside the truncated distribution.

Key guessing: each real dialog plus 99 decoys of the same source drawn from the pool, ranked by out-of-fold P(real); ties count against the attacker.
Assumption: all 100 candidate keys are equally likely a priori. Random-guess ideal for N = 100: Success@1 = 0.01, Success@10 = 0.10, MRR = H_100/100 = 0.052.

## 8 turns

Dialogs per class: A1 478, A2 478, A3 478, A4 478, B2 474

### Distinguishing (S1, S2, S4)

| Source | S1 AUC | S1 accuracy | S2 AUC | S2 accuracy | S4 AUC | S4 accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.902 [0.882, 0.921] | 0.834 [0.810, 0.859] | 0.983 [0.976, 0.990] | 0.945 [0.930, 0.958] | 0.679 [0.646, 0.713] | 0.631 [0.601, 0.660] |
| A2 | 0.741 [0.709, 0.772] | 0.687 [0.659, 0.714] | 0.912 [0.892, 0.929] | 0.840 [0.818, 0.862] | 0.811 [0.783, 0.839] | 0.760 [0.734, 0.788] |
| A3 | 0.869 [0.846, 0.890] | 0.802 [0.776, 0.827] | 0.974 [0.965, 0.982] | 0.927 [0.909, 0.942] | 0.737 [0.704, 0.768] | 0.688 [0.658, 0.714] |
| A4 | 0.668 [0.635, 0.703] | 0.627 [0.598, 0.655] | 0.889 [0.866, 0.909] | 0.813 [0.787, 0.837] | 0.791 [0.762, 0.819] | 0.715 [0.687, 0.742] |
| B2 | 0.996 [0.993, 0.999] | 0.978 [0.968, 0.986] | 0.968 [0.958, 0.978] | 0.934 [0.919, 0.948] | 0.921 [0.903, 0.938] | 0.861 [0.839, 0.883] |

### Adversarial advantage (S1, S2, S4)

Balanced accuracy and advantage = TPR - FPR at threshold 0.5 of the out-of-fold P(decoy) (= 2 x balanced accuracy - 1); maximum advantage = max over thresholds of TPR - FPR (Youden, threshold chosen on the evaluated data, an upper bound). 95% bootstrap CIs (1000 resamples). Ideal: 0.5, 0, 0.

| Source | S1 balanced acc. | S1 advantage | S1 max advantage | S2 balanced acc. | S2 advantage | S2 max advantage | S4 balanced acc. | S4 advantage | S4 max advantage |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.834 [0.810, 0.856] | 0.667 [0.620, 0.712] | 0.667 [0.630, 0.717] | 0.945 [0.930, 0.958] | 0.889 [0.860, 0.916] | 0.900 [0.875, 0.927] | 0.631 [0.601, 0.659] | 0.262 [0.203, 0.319] | 0.291 [0.241, 0.356] |
| A2 | 0.687 [0.659, 0.718] | 0.374 [0.318, 0.436] | 0.389 [0.341, 0.455] | 0.840 [0.818, 0.862] | 0.680 [0.635, 0.724] | 0.697 [0.659, 0.743] | 0.760 [0.733, 0.787] | 0.521 [0.466, 0.573] | 0.527 [0.485, 0.585] |
| A3 | 0.802 [0.779, 0.829] | 0.605 [0.557, 0.658] | 0.609 [0.572, 0.667] | 0.927 [0.910, 0.943] | 0.854 [0.819, 0.886] | 0.864 [0.834, 0.897] | 0.688 [0.658, 0.718] | 0.377 [0.316, 0.435] | 0.385 [0.334, 0.450] |
| A4 | 0.627 [0.594, 0.659] | 0.253 [0.188, 0.318] | 0.268 [0.223, 0.341] | 0.813 [0.791, 0.837] | 0.626 [0.582, 0.674] | 0.646 [0.609, 0.700] | 0.715 [0.685, 0.744] | 0.431 [0.370, 0.487] | 0.456 [0.413, 0.521] |
| B2 | 0.978 [0.968, 0.987] | 0.956 [0.937, 0.974] | 0.956 [0.943, 0.977] | 0.934 [0.919, 0.948] | 0.867 [0.838, 0.897] | 0.871 [0.846, 0.904] | 0.861 [0.838, 0.882] | 0.722 [0.676, 0.765] | 0.745 [0.712, 0.791] |

### S3 divergence (bits)

D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / 1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real dialogs (239 each), mean over 1000 splits, same vocabulary and smoothing. Each half has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the smoothing) differs per source.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |
|---|---|---|---|---|---|---|---|
| A1 | 0.350 | 0.284 | 0.0010 | 0.379 | 0.283 | 0.0010 | 0.379 |
| A2 | 0.369 | 0.282 | 0.0010 | 0.385 | 0.282 | 0.0010 | 0.376 |
| A3 | 0.352 | 0.278 | 0.0010 | 0.370 | 0.276 | 0.0010 | 0.376 |
| A4 | 0.361 | 0.284 | 0.0010 | 0.382 | 0.283 | 0.0010 | 0.377 |
| B2 | 1.035 | 0.288 | 0.0010 | 0.973 | 0.288 | 0.0010 | 0.337 |

### Key guessing (N = 100)

| Source | S1 S@1 | S1 S@10 | S1 MRR | S2 S@1 | S2 S@10 | S2 MRR | S4 S@1 | S4 S@10 | S4 MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.220 | 0.743 | 0.410 | 0.805 | 0.954 | 0.866 | 0.079 | 0.337 | 0.165 |
| A2 | 0.069 | 0.370 | 0.164 | 0.266 | 0.707 | 0.411 | 0.092 | 0.435 | 0.198 |
| A3 | 0.241 | 0.688 | 0.368 | 0.751 | 0.935 | 0.813 | 0.111 | 0.360 | 0.193 |
| A4 | 0.050 | 0.245 | 0.122 | 0.220 | 0.667 | 0.368 | 0.094 | 0.448 | 0.204 |
| B2 | 0.930 | 0.992 | 0.954 | 0.489 | 0.928 | 0.589 | 0.308 | 0.753 | 0.429 |

### Level 0 (model-free): rejectable decoy dialogs (%)

| Source | Rejectable dialogs % |
|---|---|
| A1 | 9.8 |
| A2 | 11.5 |
| A3 | 12.1 |
| A4 | 10.0 |
| B2 | 98.7 |

### S4 inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 62.24 | 60.35 | 4.276 | 4.542 | 0 / 0 |
| A2 | 52.34 | 63.03 | 3.554 | 4.235 | 0 / 0 |
| A3 | 59.41 | 66.14 | 4.078 | 4.515 | 0 / 0 |
| A4 | 51.69 | 60.13 | 3.505 | 4.135 | 0 / 0 |
| B2 | 112.49 | 141.22 | 3.098 | 5.089 | 84 / 62 |

## 10 turns

Dialogs per class: A1 322, A2 322, A3 322, A4 322, B2 317

### Distinguishing (S1, S2, S4)

| Source | S1 AUC | S1 accuracy | S2 AUC | S2 accuracy | S4 AUC | S4 accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.932 [0.912, 0.950] | 0.865 [0.839, 0.890] | 0.991 [0.985, 0.996] | 0.961 [0.947, 0.977] | 0.663 [0.621, 0.705] | 0.632 [0.595, 0.668] |
| A2 | 0.767 [0.729, 0.802] | 0.719 [0.685, 0.755] | 0.923 [0.902, 0.942] | 0.851 [0.823, 0.879] | 0.814 [0.781, 0.847] | 0.758 [0.727, 0.790] |
| A3 | 0.894 [0.866, 0.919] | 0.806 [0.775, 0.835] | 0.985 [0.975, 0.992] | 0.941 [0.922, 0.958] | 0.715 [0.672, 0.756] | 0.680 [0.644, 0.713] |
| A4 | 0.721 [0.681, 0.758] | 0.669 [0.635, 0.707] | 0.926 [0.904, 0.946] | 0.854 [0.826, 0.882] | 0.833 [0.802, 0.863] | 0.781 [0.748, 0.812] |
| B2 | 0.997 [0.994, 0.999] | 0.975 [0.962, 0.986] | 0.975 [0.964, 0.985] | 0.942 [0.923, 0.957] | 0.939 [0.920, 0.957] | 0.882 [0.858, 0.909] |

### Adversarial advantage (S1, S2, S4)

Balanced accuracy and advantage = TPR - FPR at threshold 0.5 of the out-of-fold P(decoy) (= 2 x balanced accuracy - 1); maximum advantage = max over thresholds of TPR - FPR (Youden, threshold chosen on the evaluated data, an upper bound). 95% bootstrap CIs (1000 resamples). Ideal: 0.5, 0, 0.

| Source | S1 balanced acc. | S1 advantage | S1 max advantage | S2 balanced acc. | S2 advantage | S2 max advantage | S4 balanced acc. | S4 advantage | S4 max advantage |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.865 [0.837, 0.891] | 0.730 [0.675, 0.782] | 0.748 [0.705, 0.803] | 0.961 [0.945, 0.974] | 0.922 [0.890, 0.947] | 0.932 [0.905, 0.959] | 0.632 [0.596, 0.672] | 0.264 [0.192, 0.344] | 0.298 [0.239, 0.380] |
| A2 | 0.719 [0.684, 0.750] | 0.438 [0.368, 0.500] | 0.438 [0.387, 0.514] | 0.851 [0.823, 0.876] | 0.702 [0.647, 0.753] | 0.708 [0.662, 0.764] | 0.758 [0.727, 0.791] | 0.516 [0.454, 0.583] | 0.531 [0.477, 0.601] |
| A3 | 0.806 [0.775, 0.835] | 0.612 [0.550, 0.669] | 0.637 [0.592, 0.703] | 0.941 [0.922, 0.958] | 0.882 [0.844, 0.917] | 0.898 [0.866, 0.932] | 0.680 [0.646, 0.715] | 0.360 [0.292, 0.430] | 0.363 [0.313, 0.443] |
| A4 | 0.669 [0.631, 0.705] | 0.339 [0.261, 0.410] | 0.366 [0.304, 0.443] | 0.854 [0.828, 0.882] | 0.708 [0.655, 0.764] | 0.708 [0.665, 0.770] | 0.781 [0.747, 0.813] | 0.562 [0.495, 0.626] | 0.584 [0.527, 0.654] |
| B2 | 0.975 [0.963, 0.986] | 0.950 [0.925, 0.972] | 0.956 [0.938, 0.978] | 0.942 [0.923, 0.959] | 0.883 [0.846, 0.918] | 0.890 [0.861, 0.926] | 0.882 [0.857, 0.906] | 0.763 [0.715, 0.812] | 0.776 [0.736, 0.829] |

### S3 divergence (bits)

D_KL is a corpus-level measure: the observed value is compared with its null distribution (real and decoy dialogs pooled, labels permuted 1000 times with group sizes fixed; p = (1 + #null >= observed) / 1001), not given a confidence interval. Noise floor: D_KL between two random equal halves of the real dialogs (161 each), mean over 1000 splits, same vocabulary and smoothing. Each half has half as many dialogs as each group in the observed comparison, and the joint vocabulary (hence the smoothing) differs per source.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor (real vs real) |
|---|---|---|---|---|---|---|---|
| A1 | 0.362 | 0.314 | 0.0010 | 0.401 | 0.313 | 0.0010 | 0.422 |
| A2 | 0.383 | 0.312 | 0.0010 | 0.401 | 0.310 | 0.0010 | 0.420 |
| A3 | 0.365 | 0.308 | 0.0010 | 0.384 | 0.307 | 0.0010 | 0.420 |
| A4 | 0.395 | 0.318 | 0.0010 | 0.418 | 0.316 | 0.0010 | 0.420 |
| B2 | 1.089 | 0.309 | 0.0010 | 0.977 | 0.309 | 0.0010 | 0.375 |

### Key guessing (N = 100)

| Source | S1 S@1 | S1 S@10 | S1 MRR | S2 S@1 | S2 S@10 | S2 MRR | S4 S@1 | S4 S@10 | S4 MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.475 | 0.829 | 0.588 | 0.842 | 0.978 | 0.896 | 0.047 | 0.289 | 0.134 |
| A2 | 0.043 | 0.407 | 0.154 | 0.168 | 0.770 | 0.374 | 0.025 | 0.488 | 0.163 |
| A3 | 0.345 | 0.705 | 0.465 | 0.811 | 0.963 | 0.862 | 0.043 | 0.370 | 0.159 |
| A4 | 0.043 | 0.339 | 0.134 | 0.255 | 0.761 | 0.425 | 0.062 | 0.543 | 0.188 |
| B2 | 0.905 | 0.991 | 0.942 | 0.524 | 0.972 | 0.632 | 0.372 | 0.833 | 0.476 |

### Level 0 (model-free): rejectable decoy dialogs (%)

| Source | Rejectable dialogs % |
|---|---|
| A1 | 10.9 |
| A2 | 14.9 |
| A3 | 12.1 |
| A4 | 13.0 |
| B2 | 99.4 |

### S4 inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 61.62 | 60.85 | 4.289 | 4.537 | 0 / 0 |
| A2 | 51.66 | 65.78 | 3.548 | 4.237 | 0 / 0 |
| A3 | 58.93 | 65.82 | 4.098 | 4.458 | 0 / 0 |
| A4 | 50.82 | 62.00 | 3.482 | 4.185 | 0 / 0 |
| B2 | 111.00 | 139.87 | 2.999 | 5.121 | 67 / 42 |
