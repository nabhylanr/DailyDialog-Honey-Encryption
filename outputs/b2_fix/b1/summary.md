# Baseline B1 (Firza & Barmawi 2026): evaluation

Reimplementation under documented assumptions (docs/b1_assumptions.md, A1-A11 and D1-D8). B1 does not sample
from an LM, so there is no temperature calibration (A11). Real side of every B1 comparison: **B1_real** = the
B1-normalized plaintext (lowercase, A1 tokenization), which equals the correct-key decryption (asserted for
every message, A10). A1-A4 rows: final runs at T* (A1 0.966, A2 0.925, A3 0.941, A4 0.922); B2 at T = 1.
Their rows are recomputed from their saved out-of-fold scores with the same functions: point estimates equal
their summaries, CIs are re-bootstrapped.

## 8 turns

Dialogs per class: B1 478 (B1_real vs B1 decoy = wrong key 1); key guessing: 100 decryptions of each ciphertext (1 correct + 99 wrong keys).

### Distinguishing

B1: logistic regression, 5-fold StratifiedGroupKFold by dialog (seed 42), out-of-fold scores. A_DTE (S4) for B1 is B1's own decoding likelihood (D1) and is **degenerate**: all candidates of one ciphertext share every term but log2|context'|. A_rank (S4r) is the comparable scheme-aware attacker for B1: mean rank and mean log-prob of the decoded general tokens inside their ELECTRA tables, recomputed from the candidate (D1). For A1-A4/B2, S4 is their DTE likelihood (already scheme-aware).

| Source | A_stat (S1) AUC | A_stat accuracy | A_PPL (S2) AUC | A_PPL accuracy | A_DTE (S4) AUC | A_DTE accuracy | A_rank (S4r) AUC | A_rank accuracy |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.871 [0.851, 0.893] | 0.792 [0.768, 0.817] | 0.964 [0.952, 0.975] | 0.914 [0.896, 0.931] | 0.562 [0.525, 0.599] | 0.574 [0.543, 0.604] | – | – |
| A2 | 0.674 [0.638, 0.705] | 0.640 [0.607, 0.669] | 0.713 [0.681, 0.744] | 0.651 [0.617, 0.681] | 0.546 [0.508, 0.583] | 0.543 [0.509, 0.571] | – | – |
| A3 | 0.821 [0.794, 0.847] | 0.752 [0.725, 0.780] | 0.934 [0.917, 0.949] | 0.872 [0.850, 0.893] | 0.502 [0.466, 0.537] | 0.512 [0.482, 0.544] | – | – |
| A4 | 0.654 [0.618, 0.689] | 0.618 [0.588, 0.650] | 0.695 [0.662, 0.729] | 0.643 [0.615, 0.672] | 0.557 [0.519, 0.595] | 0.553 [0.522, 0.585] | – | – |
| B2 | 0.999 [0.997, 1.000] | 0.996 [0.992, 0.999] | 0.982 [0.971, 0.990] | 0.949 [0.935, 0.961] | 0.988 [0.981, 0.994] | 0.959 [0.947, 0.972] | – | – |
| **B1** | 0.955 [0.941, 0.966] | 0.886 [0.866, 0.905] | 1.000 [1.000, 1.000] | 0.997 [0.993, 1.000] | 0.586 [0.550, 0.624] | 0.538 [0.508, 0.571] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

### Adversarial advantage

Balanced accuracy and advantage = TPR - FPR at threshold 0.5 (= 2 x BA - 1), maximum advantage over thresholds (Youden, upper bound). 95% bootstrap CIs (1000 resamples). Ideal: 0.5, 0, 0.

| Source | A_stat BA | A_stat adv. | A_stat max adv. | A_PPL BA | A_PPL adv. | A_PPL max adv. | A_DTE BA | A_DTE adv. | A_DTE max adv. | A_rank BA | A_rank adv. | A_rank max adv. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.792 [0.767, 0.819] | 0.584 [0.533, 0.638] | 0.613 [0.569, 0.666] | 0.914 [0.896, 0.931] | 0.828 [0.793, 0.862] | 0.839 [0.805, 0.872] | 0.574 [0.544, 0.604] | 0.149 [0.088, 0.208] | 0.172 [0.131, 0.238] | – | – | – |
| A2 | 0.640 [0.610, 0.671] | 0.280 [0.220, 0.341] | 0.282 [0.239, 0.352] | 0.651 [0.620, 0.680] | 0.301 [0.241, 0.360] | 0.331 [0.290, 0.393] | 0.543 [0.512, 0.574] | 0.086 [0.025, 0.148] | 0.113 [0.066, 0.183] | – | – | – |
| A3 | 0.752 [0.726, 0.776] | 0.504 [0.451, 0.553] | 0.513 [0.467, 0.567] | 0.872 [0.850, 0.893] | 0.745 [0.701, 0.787] | 0.753 [0.720, 0.801] | 0.512 [0.484, 0.544] | 0.023 [-0.033, 0.089] | 0.096 [0.061, 0.149] | – | – | – |
| A4 | 0.618 [0.588, 0.647] | 0.236 [0.176, 0.293] | 0.247 [0.198, 0.311] | 0.643 [0.611, 0.674] | 0.287 [0.222, 0.348] | 0.322 [0.270, 0.384] | 0.553 [0.524, 0.586] | 0.107 [0.048, 0.171] | 0.126 [0.084, 0.192] | – | – | – |
| B2 | 0.996 [0.991, 0.999] | 0.992 [0.982, 0.998] | 0.994 [0.985, 1.000] | 0.949 [0.935, 0.961] | 0.897 [0.870, 0.923] | 0.910 [0.889, 0.937] | 0.959 [0.946, 0.970] | 0.918 [0.893, 0.940] | 0.921 [0.898, 0.944] | – | – | – |
| **B1** | 0.886 [0.866, 0.906] | 0.772 [0.732, 0.812] | 0.785 [0.753, 0.826] | 0.997 [0.993, 1.000] | 0.994 [0.986, 1.000] | 0.998 [0.994, 1.000] | 0.538 [0.507, 0.568] | 0.075 [0.015, 0.136] | 0.140 [0.115, 0.205] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

### A_KL (S3) divergence (bits)

Unigram D_KL, add-one smoothing, permutation null (1000), noise floor = two random halves of the real dialogs (eval_security.divergence). B1 against B1_real; A1-A4/B2 against the original real dialogs.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |
|---|---|---|---|---|---|---|---|
| A1 | 0.141 | 0.130 | 0.0010 | 0.143 | 0.130 | 0.0010 | 0.165 |
| A2 | 0.151 | 0.134 | 0.0010 | 0.144 | 0.134 | 0.0010 | 0.167 |
| A3 | 0.144 | 0.130 | 0.0010 | 0.140 | 0.131 | 0.0010 | 0.165 |
| A4 | 0.151 | 0.139 | 0.0010 | 0.147 | 0.139 | 0.0010 | 0.167 |
| B2 | 0.525 | 0.201 | 0.0010 | 0.550 | 0.201 | 0.0010 | 0.100 |
| **B1** | 0.331 | 0.201 | 0.0010 | 0.405 | 0.201 | 0.0010 | 0.168 |

### Key guessing (N = 100)

A1-A4/B2: each real dialog + 99 pool decoys (their decoys do not depend on the plaintext). B1: the 100 decryptions of the dialog's own ciphertext, each scored by the fold model that did not train on that dialog; ties count against the attacker.

| Source | A_stat S@1 | S@10 | MRR | A_PPL S@1 | S@10 | MRR | A_DTE S@1 | S@10 | MRR | A_rank S@1 | S@10 | MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.232 | 0.632 | 0.370 | 0.665 | 0.914 | 0.750 | 0.052 | 0.215 | 0.116 | – | – | – |
| A2 | 0.033 | 0.272 | 0.114 | 0.073 | 0.308 | 0.160 | 0.010 | 0.153 | 0.066 | – | – | – |
| A3 | 0.192 | 0.542 | 0.313 | 0.498 | 0.845 | 0.620 | 0.029 | 0.174 | 0.084 | – | – | – |
| A4 | 0.015 | 0.234 | 0.094 | 0.040 | 0.287 | 0.134 | 0.008 | 0.140 | 0.062 | – | – | – |
| B2 | 0.937 | 1.000 | 0.969 | 0.305 | 0.977 | 0.551 | 0.506 | 0.985 | 0.693 | – | – | – |
| **B1** | 0.324 | 0.883 | 0.512 | 0.992 | 1.000 | 0.996 | 0.002 | 0.042 | 0.036 | 1.000 | 1.000 | 1.000 |

### Level 0 (model-free): rejectable decoy dialogs (%)

B1 flags: not B1-normalized (tokenize/detokenize changes it), empty, [unk]. A1-A4/B2: truncated, non-canonical, non-normalized, empty.

| Source | Rejectable dialogs % |
|---|---|
| A1 | 5.9 |
| A2 | 3.8 |
| A3 | 4.2 |
| A4 | 4.4 |
| B2 | 96.9 |
| B1 | 0.0 |

### S4 / S4r inputs (means; B1 real = correct key, decoy = wrong key 1, all = all wrong keys)

| Feature | B1_real | B1 decoy | all wrong keys |
|---|---|---|---|
| bits_per_msg | 49.149 | 46.138 | 46.253 |
| bits_per_token | 3.266 | 3.135 | 3.148 |
| rank_mean | 0.525 | 2.008 | 2.000 |
| logprob_mean | -1.019 | -3.178 | -3.161 |
| context_size | 36.494 | 32.964 | 34.595 |

### FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run

n: real 478, B1_real 478, B1 478. Cells: mean, difference with 95% unpaired bootstrap CI. **B1's FED deltas are computed against B1_real** (column B1 − B1_real), the like-for-like comparison (A10); the A/B2 columns are differences to the original real dialogs.

| Quality | real | B1_real (− real) | B1 (− real) | **B1 − B1_real** | A1 − real | A2 − real | A3 − real | A4 − real | B2 − real |
|---|---|---|---|---|---|---|---|---|---|
| turn/interesting | -2.517 | -2.541 (-0.023 [-0.043, -0.003]) | -2.372 (+0.146 [+0.129, +0.163]) | +0.169 [+0.152, +0.186] | -0.028 [-0.044, -0.010] | -0.022 [-0.041, -0.003] | -0.011 [-0.030, +0.007] | -0.020 [-0.039, -0.000] | +0.455 [+0.431, +0.481] |
| turn/relevant | 8.254 | 8.515 (+0.261 [+0.210, +0.312]) | 7.817 (-0.437 [-0.481, -0.395]) | -0.698 [-0.748, -0.650] | -0.155 [-0.200, -0.112] | -0.033 [-0.081, +0.016] | -0.069 [-0.112, -0.025] | -0.049 [-0.095, -0.001] | +0.692 [+0.633, +0.749] |
| turn/understandable | 1.214 | 1.227 (+0.013 [-0.010, +0.037]) | 1.054 (-0.159 [-0.179, -0.137]) | -0.173 [-0.194, -0.151] | -0.089 [-0.109, -0.071] | -0.017 [-0.038, +0.004] | -0.045 [-0.066, -0.025] | -0.017 [-0.039, +0.005] | +0.256 [+0.226, +0.285] |
| dialog/coherent | 7.602 | 8.035 (+0.434 [+0.321, +0.544]) | 7.171 (-0.430 [-0.528, -0.335]) | -0.864 [-0.965, -0.761] | -0.099 [-0.198, +0.003] | -0.092 [-0.195, +0.013] | -0.083 [-0.187, +0.026] | -0.018 [-0.122, +0.087] | +0.768 [+0.671, +0.867] |
| dialog/depth | 8.706 | 9.134 (+0.428 [+0.321, +0.537]) | 8.301 (-0.405 [-0.501, -0.302]) | -0.833 [-0.941, -0.725] | -0.099 [-0.207, +0.001] | -0.088 [-0.190, +0.020] | -0.062 [-0.169, +0.036] | -0.040 [-0.141, +0.064] | +0.691 [+0.582, +0.795] |
| dialog/diverse | 10.035 | 10.466 (+0.431 [+0.316, +0.549]) | 9.527 (-0.508 [-0.617, -0.399]) | -0.939 [-1.055, -0.825] | -0.138 [-0.240, -0.034] | -0.117 [-0.229, -0.004] | -0.083 [-0.194, +0.022] | -0.060 [-0.174, +0.048] | +0.722 [+0.611, +0.837] |
| dialog/flexible | -0.612 | -0.614 (-0.002 [-0.048, +0.046]) | -0.630 (-0.018 [-0.059, +0.025]) | -0.016 [-0.059, +0.029] | -0.025 [-0.068, +0.017] | +0.012 [-0.030, +0.057] | -0.040 [-0.082, +0.003] | +0.002 [-0.040, +0.044] | -0.173 [-0.217, -0.130] |
| dialog/error recovery | 6.484 | 6.955 (+0.471 [+0.344, +0.602]) | 6.104 (-0.379 [-0.500, -0.261]) | -0.850 [-0.971, -0.725] | -0.152 [-0.272, -0.032] | -0.085 [-0.210, +0.036] | -0.154 [-0.280, -0.029] | -0.017 [-0.145, +0.115] | +1.461 [+1.339, +1.582] |

### Lexical long-range measures (lexical_longrange.measures)

real/A1-A4/B2 means from outputs/temperature/length_analysis (T*). B1 − B1_real: unpaired, 95% bootstrap CI (5000 resamples).

| Metric | real | A1 | A2 | A3 | A4 | B2 | B1_real | B1 | B1 − B1_real |
|---|---|---|---|---|---|---|---|---|---|
| adj | 0.276 | 0.049 | 0.228 | 0.093 | 0.254 | 0.075 | 0.276 | 0.401 | +0.126 [+0.094, +0.157] |
| lr_any (B1 not comparable†) | 0.262 | 0.101 | 0.143 | 0.193 | 0.204 | 0.195 | 0.262 | 0.475 | +0.213 [+0.185, +0.240] |
| lr_share | 0.075 | 0.028 | 0.040 | 0.054 | 0.061 | 0.015 | 0.075 | 0.161 | +0.086 [+0.075, +0.098] |
| words | 11.395 | 10.190 | 10.653 | 10.909 | 10.491 | 38.988 | 11.385 | 11.696 | +0.310 [-0.307, +0.912] |
| distinct_1 | 0.699 | 0.787 | 0.724 | 0.762 | 0.710 | 0.717 | 0.699 | 0.626 | -0.073 [-0.086, -0.060] |
| distinct_2 | 0.946 | 0.983 | 0.956 | 0.979 | 0.949 | 0.957 | 0.946 | 0.974 | +0.028 [+0.022, +0.033] |
| question | 0.367 | 0.361 | 0.299 | 0.289 | 0.292 | 0.018 | 0.367 | 0.184 | -0.183 [-0.202, -0.163] |

† lr_any for B1 is **not comparable** to the other schemes: inflated by keyword reuse (one context ID per conversation, A3, so the same keyword set recurs in every turn of a decoy). outputs/b1/lr_any_check.md.

### B1-specific diagnostics

- Forced keywords (A5): 22.8% of tokens (26.4% of non-KeyBERT tokens); 88.8% of messages have one; train corpus 23.0%.
- Token roles: c 6.6%, gen 45.5%, kw 36.6%, pron 10.7%, yn 0.6%; KeyBERT keywords 13.9%, all keywords 36.6%.
- Yes/No messages 8.2%; pronouns 6031 (object 15.2%, possessive 13.6%, subject 71.2%), consistency bit = 1 for 28.1%.
- Clitics (D6, copied, in the identifier): 1867 in 38.3% of messages; 1867 host positions, 7.8% of them forced to keywords. ELECTRA top-K = 5 (calibrated on validation, D8).
- Bytes per message on the wire (ciphertext + identifier): mean 61.2, median 52, p95 125, range 21–366; ours fixed 144 (2.8% of B1 messages are longer). Plus 20 bytes per conversation for the encrypted context ID. Bits per message: 489 (B1) vs 1152 (ours).
- Length leakage: Spearman(message bytes, real token count) = 0.980 (bytes = 16 + 2·tokens + 2·keywords + identifier). Length-only attacker (mean bytes per message, real vs its own decoy): AUC 0.500 [0.500, 0.500], key guessing S@1 0.000 (all 100 candidates tie, ties count against the attacker) — chance by construction, because every decryption of a ciphertext has the same structure. The leakage is about the plaintext, not about telling candidates apart:
- Identifier leakage (presence + type + consistency of pronouns, keyword code, Yes/No status, length): 64.9% of evaluated messages have an identifier signature that no message of the 68452 train messages has; 81.9% share it with ≤ 10; median anonymity set 0.
- Public context list C: 9056 entries from 8779 train and 478 evaluated dialogs; **it contains the evaluated dialogs' own keyword sets in clear** (D2). Mean real context size 36.5.
- Round trip exact on 3824 of 3824 messages.

## 10 turns

Dialogs per class: B1 322 (B1_real vs B1 decoy = wrong key 1); key guessing: 100 decryptions of each ciphertext (1 correct + 99 wrong keys).

### Distinguishing

B1: logistic regression, 5-fold StratifiedGroupKFold by dialog (seed 42), out-of-fold scores. A_DTE (S4) for B1 is B1's own decoding likelihood (D1) and is **degenerate**: all candidates of one ciphertext share every term but log2|context'|. A_rank (S4r) is the comparable scheme-aware attacker for B1: mean rank and mean log-prob of the decoded general tokens inside their ELECTRA tables, recomputed from the candidate (D1). For A1-A4/B2, S4 is their DTE likelihood (already scheme-aware).

| Source | A_stat (S1) AUC | A_stat accuracy | A_PPL (S2) AUC | A_PPL accuracy | A_DTE (S4) AUC | A_DTE accuracy | A_rank (S4r) AUC | A_rank accuracy |
|---|---|---|---|---|---|---|---|---|
| A1 | 0.906 [0.882, 0.928] | 0.812 [0.783, 0.840] | 0.979 [0.968, 0.990] | 0.936 [0.918, 0.955] | 0.557 [0.512, 0.601] | 0.570 [0.531, 0.609] | – | – |
| A2 | 0.686 [0.644, 0.723] | 0.641 [0.602, 0.679] | 0.753 [0.718, 0.790] | 0.679 [0.643, 0.714] | 0.521 [0.472, 0.567] | 0.534 [0.495, 0.571] | – | – |
| A3 | 0.842 [0.808, 0.870] | 0.762 [0.730, 0.793] | 0.956 [0.941, 0.971] | 0.894 [0.871, 0.918] | 0.529 [0.487, 0.576] | 0.516 [0.475, 0.556] | – | – |
| A4 | 0.591 [0.541, 0.631] | 0.568 [0.526, 0.604] | 0.741 [0.701, 0.779] | 0.697 [0.658, 0.731] | 0.479 [0.433, 0.524] | 0.506 [0.467, 0.543] | – | – |
| B2 | 1.000 [1.000, 1.000] | 0.995 [0.989, 1.000] | 0.991 [0.985, 0.995] | 0.963 [0.949, 0.977] | 0.997 [0.994, 0.999] | 0.974 [0.961, 0.984] | – | – |
| **B1** | 0.966 [0.952, 0.979] | 0.918 [0.898, 0.939] | 1.000 [1.000, 1.000] | 0.997 [0.992, 1.000] | 0.643 [0.598, 0.685] | 0.602 [0.561, 0.640] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

### Adversarial advantage

Balanced accuracy and advantage = TPR - FPR at threshold 0.5 (= 2 x BA - 1), maximum advantage over thresholds (Youden, upper bound). 95% bootstrap CIs (1000 resamples). Ideal: 0.5, 0, 0.

| Source | A_stat BA | A_stat adv. | A_stat max adv. | A_PPL BA | A_PPL adv. | A_PPL max adv. | A_DTE BA | A_DTE adv. | A_DTE max adv. | A_rank BA | A_rank adv. | A_rank max adv. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.812 [0.782, 0.841] | 0.624 [0.564, 0.682] | 0.649 [0.613, 0.716] | 0.936 [0.917, 0.954] | 0.873 [0.834, 0.908] | 0.879 [0.850, 0.916] | 0.570 [0.531, 0.608] | 0.140 [0.061, 0.217] | 0.199 [0.141, 0.279] | – | – | – |
| A2 | 0.641 [0.607, 0.678] | 0.283 [0.215, 0.355] | 0.307 [0.253, 0.387] | 0.679 [0.642, 0.713] | 0.357 [0.285, 0.426] | 0.401 [0.348, 0.477] | 0.534 [0.500, 0.575] | 0.068 [-0.001, 0.149] | 0.115 [0.065, 0.200] | – | – | – |
| A3 | 0.762 [0.726, 0.794] | 0.525 [0.452, 0.588] | 0.543 [0.498, 0.612] | 0.894 [0.871, 0.918] | 0.789 [0.742, 0.835] | 0.798 [0.763, 0.845] | 0.516 [0.476, 0.553] | 0.031 [-0.047, 0.106] | 0.137 [0.090, 0.195] | – | – | – |
| A4 | 0.568 [0.532, 0.605] | 0.137 [0.063, 0.209] | 0.152 [0.106, 0.235] | 0.697 [0.662, 0.731] | 0.394 [0.324, 0.463] | 0.398 [0.337, 0.472] | 0.506 [0.466, 0.546] | 0.012 [-0.068, 0.092] | 0.031 [0.005, 0.114] | – | – | – |
| B2 | 0.995 [0.989, 1.000] | 0.991 [0.978, 1.000] | 0.991 [0.981, 1.000] | 0.963 [0.948, 0.977] | 0.925 [0.896, 0.954] | 0.925 [0.900, 0.956] | 0.974 [0.961, 0.985] | 0.947 [0.921, 0.969] | 0.957 [0.938, 0.981] | – | – | – |
| **B1** | 0.918 [0.897, 0.939] | 0.835 [0.794, 0.879] | 0.839 [0.806, 0.888] | 0.997 [0.992, 1.000] | 0.994 [0.984, 1.000] | 0.997 [0.994, 1.000] | 0.602 [0.565, 0.640] | 0.205 [0.130, 0.280] | 0.239 [0.197, 0.324] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

### A_KL (S3) divergence (bits)

Unigram D_KL, add-one smoothing, permutation null (1000), noise floor = two random halves of the real dialogs (eval_security.divergence). B1 against B1_real; A1-A4/B2 against the original real dialogs.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |
|---|---|---|---|---|---|---|---|
| A1 | 0.153 | 0.141 | 0.0010 | 0.156 | 0.141 | 0.0010 | 0.177 |
| A2 | 0.170 | 0.147 | 0.0010 | 0.163 | 0.147 | 0.0010 | 0.180 |
| A3 | 0.154 | 0.142 | 0.0010 | 0.151 | 0.142 | 0.0010 | 0.177 |
| A4 | 0.166 | 0.152 | 0.0010 | 0.161 | 0.152 | 0.0010 | 0.179 |
| B2 | 0.525 | 0.215 | 0.0010 | 0.541 | 0.214 | 0.0010 | 0.104 |
| **B1** | 0.349 | 0.226 | 0.0010 | 0.422 | 0.226 | 0.0010 | 0.181 |

### Key guessing (N = 100)

A1-A4/B2: each real dialog + 99 pool decoys (their decoys do not depend on the plaintext). B1: the 100 decryptions of the dialog's own ciphertext, each scored by the fold model that did not train on that dialog; ties count against the attacker.

| Source | A_stat S@1 | S@10 | MRR | A_PPL S@1 | S@10 | MRR | A_DTE S@1 | S@10 | MRR | A_rank S@1 | S@10 | MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.460 | 0.739 | 0.546 | 0.839 | 0.947 | 0.872 | 0.059 | 0.233 | 0.115 | – | – | – |
| A2 | 0.047 | 0.304 | 0.137 | 0.106 | 0.444 | 0.220 | 0.003 | 0.146 | 0.058 | – | – | – |
| A3 | 0.087 | 0.606 | 0.258 | 0.727 | 0.888 | 0.773 | 0.031 | 0.220 | 0.097 | – | – | – |
| A4 | 0.003 | 0.177 | 0.059 | 0.062 | 0.357 | 0.156 | 0.006 | 0.081 | 0.044 | – | – | – |
| B2 | 0.988 | 1.000 | 0.993 | 0.674 | 0.984 | 0.782 | 0.823 | 0.997 | 0.895 | – | – | – |
| **B1** | 0.404 | 0.907 | 0.572 | 0.988 | 1.000 | 0.994 | 0.003 | 0.099 | 0.053 | 1.000 | 1.000 | 1.000 |

### Level 0 (model-free): rejectable decoy dialogs (%)

B1 flags: not B1-normalized (tokenize/detokenize changes it), empty, [unk]. A1-A4/B2: truncated, non-canonical, non-normalized, empty.

| Source | Rejectable dialogs % |
|---|---|
| A1 | 8.1 |
| A2 | 5.0 |
| A3 | 6.8 |
| A4 | 5.6 |
| B2 | 98.4 |
| B1 | 0.0 |

### S4 / S4r inputs (means; B1 real = correct key, decoy = wrong key 1, all = all wrong keys)

| Feature | B1_real | B1 decoy | all wrong keys |
|---|---|---|---|
| bits_per_msg | 49.378 | 45.102 | 45.298 |
| bits_per_token | 3.324 | 3.104 | 3.119 |
| rank_mean | 0.529 | 2.019 | 1.999 |
| logprob_mean | -1.022 | -3.180 | -3.160 |
| context_size | 43.509 | 33.792 | 34.952 |

### FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run

n: real 322, B1_real 322, B1 322. Cells: mean, difference with 95% unpaired bootstrap CI. **B1's FED deltas are computed against B1_real** (column B1 − B1_real), the like-for-like comparison (A10); the A/B2 columns are differences to the original real dialogs.

| Quality | real | B1_real (− real) | B1 (− real) | **B1 − B1_real** | A1 − real | A2 − real | A3 − real | A4 − real | B2 − real |
|---|---|---|---|---|---|---|---|---|---|
| turn/interesting | -2.508 | -2.533 (-0.025 [-0.050, -0.000]) | -2.363 (+0.145 [+0.123, +0.167]) | +0.170 [+0.149, +0.191] | -0.025 [-0.046, -0.004] | -0.023 [-0.045, +0.001] | -0.001 [-0.022, +0.021] | -0.011 [-0.034, +0.011] | +0.444 [+0.415, +0.475] |
| turn/relevant | 8.240 | 8.542 (+0.302 [+0.234, +0.370]) | 7.815 (-0.425 [-0.488, -0.363]) | -0.727 [-0.794, -0.661] | -0.176 [-0.228, -0.119] | -0.080 [-0.138, -0.019] | -0.083 [-0.142, -0.022] | -0.048 [-0.112, +0.011] | +0.836 [+0.768, +0.913] |
| turn/understandable | 1.296 | 1.311 (+0.015 [-0.015, +0.044]) | 1.131 (-0.165 [-0.194, -0.137]) | -0.180 [-0.210, -0.151] | -0.097 [-0.123, -0.070] | -0.026 [-0.054, +0.003] | -0.040 [-0.069, -0.013] | -0.020 [-0.048, +0.008] | +0.262 [+0.227, +0.294] |
| dialog/coherent | 7.707 | 8.209 (+0.502 [+0.350, +0.642]) | 7.328 (-0.379 [-0.514, -0.251]) | -0.882 [-1.012, -0.747] | -0.194 [-0.326, -0.063] | -0.269 [-0.408, -0.134] | -0.196 [-0.337, -0.058] | -0.098 [-0.245, +0.042] | +0.890 [+0.759, +1.020] |
| dialog/depth | 8.867 | 9.352 (+0.484 [+0.353, +0.642]) | 8.452 (-0.415 [-0.546, -0.278]) | -0.899 [-1.034, -0.759] | -0.188 [-0.310, -0.052] | -0.267 [-0.417, -0.123] | -0.190 [-0.328, -0.052] | -0.105 [-0.244, +0.033] | +0.759 [+0.630, +0.894] |
| dialog/diverse | 10.216 | 10.662 (+0.446 [+0.288, +0.593]) | 9.692 (-0.524 [-0.662, -0.387]) | -0.970 [-1.107, -0.830] | -0.236 [-0.378, -0.099] | -0.287 [-0.432, -0.136] | -0.159 [-0.300, -0.023] | -0.123 [-0.274, +0.029] | +0.734 [+0.596, +0.875] |
| dialog/flexible | -0.658 | -0.670 (-0.012 [-0.074, +0.050]) | -0.705 (-0.047 [-0.102, +0.010]) | -0.035 [-0.093, +0.024] | -0.128 [-0.185, -0.070] | -0.040 [-0.098, +0.018] | -0.158 [-0.213, -0.102] | -0.025 [-0.082, +0.033] | -0.133 [-0.188, -0.079] |
| dialog/error recovery | 6.724 | 7.252 (+0.528 [+0.338, +0.715]) | 6.398 (-0.326 [-0.494, -0.157]) | -0.853 [-1.027, -0.682] | -0.355 [-0.520, -0.187] | -0.376 [-0.557, -0.199] | -0.324 [-0.505, -0.151] | -0.182 [-0.361, +0.001] | +1.466 [+1.304, +1.634] |

### Lexical long-range measures (lexical_longrange.measures)

real/A1-A4/B2 means from outputs/temperature/length_analysis (T*). B1 − B1_real: unpaired, 95% bootstrap CI (5000 resamples).

| Metric | real | A1 | A2 | A3 | A4 | B2 | B1_real | B1 | B1 − B1_real |
|---|---|---|---|---|---|---|---|---|---|
| adj | 0.270 | 0.050 | 0.246 | 0.089 | 0.265 | 0.078 | 0.270 | 0.383 | +0.113 [+0.077, +0.148] |
| lr_any (B1 not comparable†) | 0.312 | 0.142 | 0.181 | 0.248 | 0.238 | 0.232 | 0.312 | 0.507 | +0.195 [+0.164, +0.225] |
| lr_share | 0.096 | 0.042 | 0.051 | 0.067 | 0.070 | 0.020 | 0.096 | 0.188 | +0.092 [+0.078, +0.104] |
| words | 11.275 | 10.225 | 10.651 | 11.311 | 10.964 | 39.135 | 11.266 | 11.545 | +0.279 [-0.462, +0.984] |
| distinct_1 | 0.661 | 0.756 | 0.691 | 0.727 | 0.667 | 0.695 | 0.661 | 0.586 | -0.075 [-0.091, -0.059] |
| distinct_2 | 0.938 | 0.980 | 0.953 | 0.976 | 0.942 | 0.955 | 0.938 | 0.970 | +0.032 [+0.025, +0.039] |
| question | 0.356 | 0.361 | 0.298 | 0.292 | 0.295 | 0.019 | 0.356 | 0.204 | -0.152 [-0.172, -0.130] |

† lr_any for B1 is **not comparable** to the other schemes: inflated by keyword reuse (one context ID per conversation, A3, so the same keyword set recurs in every turn of a decoy). outputs/b1/lr_any_check.md.

### B1-specific diagnostics

- Forced keywords (A5): 22.5% of tokens (26.1% of non-KeyBERT tokens); 87.8% of messages have one; train corpus 23.0%.
- Token roles: c 6.6%, gen 45.8%, kw 36.3%, pron 10.8%, yn 0.5%; KeyBERT keywords 13.8%, all keywords 36.3%.
- Yes/No messages 7.9%; pronouns 5069 (object 15.0%, possessive 13.8%, subject 71.2%), consistency bit = 1 for 28.8%.
- Clitics (D6, copied, in the identifier): 1544 in 37.1% of messages; 1544 host positions, 8.5% of them forced to keywords. ELECTRA top-K = 5 (calibrated on validation, D8).
- Bytes per message on the wire (ciphertext + identifier): mean 60.5, median 51, p95 125, range 21–366; ours fixed 144 (2.7% of B1 messages are longer). Plus 20 bytes per conversation for the encrypted context ID. Bits per message: 484 (B1) vs 1152 (ours).
- Length leakage: Spearman(message bytes, real token count) = 0.979 (bytes = 16 + 2·tokens + 2·keywords + identifier). Length-only attacker (mean bytes per message, real vs its own decoy): AUC 0.500 [0.500, 0.500], key guessing S@1 0.000 (all 100 candidates tie, ties count against the attacker) — chance by construction, because every decryption of a ciphertext has the same structure. The leakage is about the plaintext, not about telling candidates apart:
- Identifier leakage (presence + type + consistency of pronouns, keyword code, Yes/No status, length): 64.2% of evaluated messages have an identifier signature that no message of the 68452 train messages has; 81.5% share it with ≤ 10; median anonymity set 0.
- Public context list C: 8901 entries from 8779 train and 322 evaluated dialogs; **it contains the evaluated dialogs' own keyword sets in clear** (D2). Mean real context size 43.5.
- Round trip exact on 3220 of 3220 messages.

## Assumptions (docs/b1_assumptions.md)

A1 tokenization (lowercase, punctuation split, rule-based detokenization) · A2 KeyBERT all-MiniLM-L6-v2, unigrams, English stop words, top_n = max(1, round(0.4 × content tokens)) · A3 one context ID per conversation over a public list C of keyword sets · A4 ELECTRA generator (google/electra-base-generator), top-5 (D8: calibrated on validation), left-to-right filling · A5 out-of-table / multi-wordpiece tokens forced to keywords · A6 Yes/No table (20 words) · A7/D3/D7 pronoun tables per case (subject / object / possessive), presence + case + consistency bit, pairmap of the previous message's pronoun · A8 16-bit seeds i + n·r (D4: 32-bit context ID) · A9 Argon2id + AES-256-CTR, no MAC, identifier in clear · A10 real side = B1-normalized plaintext · A11 no temperature calibration · D1 A_DTE degenerate, A_rank (S4r) comparable · D2 C contains the evaluated dialogs' keyword sets · D5 seed tables ASCII-only, no bad words, no apostrophe · D6 clitics copied in the identifier, host tables filtered to valid hosts.
S2 language model: gpt2-large.
