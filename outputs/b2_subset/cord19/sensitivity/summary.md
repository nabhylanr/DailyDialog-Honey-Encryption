# CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite

Dataset of Liu et al. (NaNA 2025, baseline B2). Choices where Liu is silent: docs/cord19_assumptions.md.

- Data: 478 test abstracts × 8 sentences (sequence setting) and 1000 single test sentences; reference corpus for DKL = the 33,704 CORD-19 train sentences.
- Schemes: A1, A2, A4 = Qwen2.5-0.5B + outputs/cord19/runs/lora_r16_lr0.0001 (CORD-19 train, r = 16, lr 1e-4), k = 2, G = 10, spaCy; B2 = gpt2-medium, SAAC δ = 0.01, no context.
- DTE temperature: A1 0.9656, A2 0.9249, A4 0.9208, B2 1.0000 (T* on CORD-19 validation; B2 at T = 1). Seed length 1024 bits for all schemes.
- Not applicable: FED and the lexical long-range measure (they measure dialogue, not abstract sentences).

## Exact recovery (test)

100 test sequences per scheme (seed 42); B2 encodes each message on its own; A1 and B2 also 100 single messages; fresh-process decode of 20 sequences.

| Scheme | Messages | Encoded | Exact recovery % | Rejected (SAAC) | Single: encoded / exact % | Fresh process identical |
|---|---|---|---|---|---|---|
| A1 | 800 | 800 | 100.0 | 0 (0.0%) | 100 / 100.0 | 20/20 |
| A2 | 800 | 800 | 100.0 | 0 (0.0%) | – | 20/20 |
| A4 | 800 | 800 | 100.0 | 0 (0.0%) | – | 20/20 |
| B2 | 800 | 610 | 100.0 | 190 (23.8%) | 65 / 100.0 | 20/20 |

## SAAC rejection rate (B2)

Share of real messages outside the SAAC-truncated distribution (gpt2-medium, δ = 0.01): no seed encodes them.

| Data | Messages | Rejected | Rejected % | Sequences fully encodable % |
|---|---|---|---|---|
| DailyDialog validation (outputs/runs/eval_b2_saac (validation)) | 212 | 7 | 3.3 | 80.0 |
| CORD-19 validation | 3728 | 968 | 26.0 | 13.3 |
| CORD-19 test | 3824 | 933 | 24.4 | 11.5 |

## Part 1: Liu et al.'s metrics

Messages: wrong-key decoys of the sequence setting (478 × 8, pooled) per scheme; real = the 3,824 test messages. PPL: each message alone after <|endoftext|>; mean and median of per-message PPL, and corpus PPL exp(sum NLL / sum tokens) (one-token decoys such as "=" have very high per-message PPL). DKL: unigram words vs the CORD-19 train sentences, add-one smoothing; ‖ ref = D_KL(messages ‖ reference), ref ‖ = D_KL(reference ‖ messages).

| Source | PPL gpt2-medium (mean / median / corpus) | PPL gpt2-large (mean / median / corpus) | DKL ‖ ref (nats / bits) | DKL ref ‖ (nats / bits) |
|---|---|---|---|---|
| Liu et al. 2025, SAAC (reported) | 71.82 | – | 2.6955 (unit and direction not stated) | |
| B2 (ours) | 125916.65 / 74.87 / 47.09 | 5546.76 / 98.80 / 64.74 | 0.9974 / 1.4390 | 1.0223 / 1.4748 |
| A1 | 99.78 / 66.64 / 61.16 | 99.54 / 65.18 / 59.61 | 0.2267 / 0.3271 | 0.1624 / 0.2342 |
| A2 | 84.73 / 60.95 / 55.99 | 83.31 / 58.60 / 53.92 | 0.2362 / 0.3408 | 0.1715 / 0.2474 |
| A4 | 86.15 / 58.33 / 53.24 | 85.59 / 56.14 / 51.32 | 0.2190 / 0.3159 | 0.1611 / 0.2324 |
| real test (floor) | 88.59 / 59.49 / 54.30 | 83.50 / 55.78 / 50.26 | 0.2145 / 0.3095 | 0.1492 / 0.2153 |

Comparable to Liu's PPL 71.82: the gpt2-medium column (Liu's GPT-2 345M is gpt2-medium); Liu does not state whether the PPL is per message or corpus-level. Of the four DKL variants for B2, the closest to Liu's 2.6955 is D_KL(ref ‖ decoy), bits (1.4748).
Empty decoy messages (not scored for PPL): B2 0, A1 0, A2 0, A4 0.

## Part 2: attack suite

Label 1 = decoy, 0 = real, balanced classes. A_stat, A_PPL, A_DTE: logistic regression on standardized features, 5-fold stratified CV (seed 42), out-of-fold scores; 95% bootstrap CIs (1000 resamples). Ideal: AUC = accuracy = 0.5.
- A_stat (S1): words, distinct_1, distinct_2, question, word_len, punct
- A_PPL (S2): log-perplexity of the message tokens under gpt2-large, transcript "A: ...\nB: ..."
- A_KL (S3): corpus-level unigram KL (bits) between real and decoy, against a permutation null
- A_DTE (S4): bits per message and per token under the attacked scheme's model, context and temperature; B2 scored under gpt2-medium without SAAC truncation (as in eval_security.py)
Key guessing: each real item plus 99 decoys of the same source, ranked by out-of-fold P(real); ties count against the attacker. Random: S@1 = 0.01, S@10 = 0.10, MRR = 0.052.

## Single-message setting

Items per class: A1 1000, B2 699, B2 (encodable real) 699

### Distinguishing

| Source | A_stat (S1) AUC | A_stat (S1) accuracy | A_PPL (S2) AUC | A_PPL (S2) accuracy | A_DTE (S4) AUC | A_DTE (S4) accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.577 [0.552, 0.602] | 0.558 [0.537, 0.582] | 0.554 [0.529, 0.580] | 0.526 [0.503, 0.547] | 0.539 [0.514, 0.565] | 0.524 [0.503, 0.546] |
| B2 | 0.845 [0.825, 0.864] | 0.779 [0.758, 0.798] | 0.702 [0.677, 0.726] | 0.630 [0.606, 0.654] | 0.499 [0.471, 0.528] | 0.420 [0.397, 0.441] |
| B2 (encodable real) | 0.847 [0.824, 0.869] | 0.796 [0.774, 0.816] | 0.704 [0.677, 0.730] | 0.658 [0.634, 0.682] | 0.489 [0.457, 0.522] | 0.617 [0.591, 0.640] |

### Adversarial advantage

Balanced accuracy and advantage = TPR - FPR at threshold 0.5 (= 2 × balanced accuracy - 1); maximum advantage = max over thresholds (Youden, an upper bound). 95% bootstrap CIs. Ideal: 0.5, 0, 0.

| Source | A_stat (S1) balanced acc. | A_stat (S1) advantage | A_stat (S1) max advantage | A_PPL (S2) balanced acc. | A_PPL (S2) advantage | A_PPL (S2) max advantage | A_DTE (S4) balanced acc. | A_DTE (S4) advantage | A_DTE (S4) max advantage |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.558 [0.537, 0.581] | 0.116 [0.074, 0.162] | 0.125 [0.094, 0.176] | 0.526 [0.505, 0.548] | 0.052 [0.010, 0.096] | 0.094 [0.069, 0.137] | 0.525 [0.504, 0.546] | 0.049 [0.007, 0.093] | 0.068 [0.045, 0.116] |
| B2 | 0.779 [0.760, 0.798] | 0.558 [0.519, 0.596] | 0.600 [0.569, 0.640] | 0.605 [0.584, 0.627] | 0.210 [0.169, 0.254] | 0.337 [0.308, 0.379] | 0.367 [0.350, 0.385] | -0.267 [-0.300, -0.231] | 0.309 [0.281, 0.342] |
| B2 (encodable real) | 0.796 [0.776, 0.817] | 0.592 [0.551, 0.633] | 0.599 [0.565, 0.644] | 0.658 [0.634, 0.683] | 0.316 [0.269, 0.366] | 0.340 [0.308, 0.388] | 0.617 [0.594, 0.639] | 0.233 [0.187, 0.278] | 0.303 [0.271, 0.343] |

### A_KL (S3) divergence (bits)

Observed D_KL vs its null (real and decoy items pooled, labels permuted 1000 times, group sizes fixed; p = (1 + #null ≥ observed) / 1001). Noise floor: D_KL between two random halves of the real items.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |
|---|---|---|---|---|---|---|---|
| A1 | 0.234 | 0.199 | 0.0010 | 0.223 | 0.199 | 0.0010 | 0.196 |
| B2 | 0.775 | 0.303 | 0.0010 | 0.656 | 0.275 | 0.0010 | 0.139 |
| B2 (encodable real) | 0.791 | 0.289 | 0.0010 | 0.659 | 0.290 | 0.0010 | 0.156 |

### Key guessing (N = 100)

| Source | A_stat (S1) S@1 | A_stat (S1) S@10 | A_stat (S1) MRR | A_PPL (S2) S@1 | A_PPL (S2) S@10 | A_PPL (S2) MRR | A_DTE (S4) S@1 | A_DTE (S4) S@10 | A_DTE (S4) MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.013 | 0.145 | 0.067 | 0.017 | 0.145 | 0.069 | 0.009 | 0.133 | 0.058 |
| B2 | 0.014 | 0.388 | 0.119 | 0.001 | 0.189 | 0.068 | 0.000 | 0.000 | 0.021 |
| B2 (encodable real) | 0.010 | 0.375 | 0.113 | 0.013 | 0.196 | 0.079 | 0.000 | 0.000 | 0.021 |

### Model-free rejection of decoys (%)

| Source | Messages | Truncated | Non-canonical | Non-normalized | Empty | Rejectable messages | Rejectable items |
|---|---|---|---|---|---|---|---|
| A1 | 1000 | 0.0 | 4.9 | 0.7 | 0.0 | 5.5 | 5.5 |
| B2 | 1000 | 16.9 | 23.8 | 14.7 | 0.1 | 30.6 | 30.6 |

### A_DTE inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 121.15 | 133.38 | 4.075 | 4.236 | 0 / 0 |
| B2 | 167.20 | 323.40 | 5.757 | 5.771 | 0 / 0 |
| B2 (encodable real) | 167.20 | 323.51 | 5.757 | 5.769 | 0 / 0 |

Sensitivity row "B2 (encodable real)": real side restricted to the 699 single test messages inside the SAAC support, against the same number of B2 decoys (the first ones of the pool).

## Sequence setting (8 sentences)

Items per class: A1 478, A2 478, A4 478, B2 55

### Distinguishing

| Source | A_stat (S1) AUC | A_stat (S1) accuracy | A_PPL (S2) AUC | A_PPL (S2) accuracy | A_DTE (S4) AUC | A_DTE (S4) accuracy |
|---|---|---|---|---|---|---|
| A1 | 0.956 [0.943, 0.968] | 0.902 [0.883, 0.921] | 0.927 [0.909, 0.944] | 0.866 [0.844, 0.888] | 0.598 [0.562, 0.635] | 0.569 [0.539, 0.599] |
| A2 | 0.664 [0.630, 0.698] | 0.616 [0.585, 0.647] | 0.662 [0.628, 0.696] | 0.614 [0.583, 0.644] | 0.517 [0.479, 0.550] | 0.516 [0.485, 0.546] |
| A4 | 0.652 [0.616, 0.685] | 0.619 [0.588, 0.652] | 0.604 [0.568, 0.640] | 0.593 [0.563, 0.626] | 0.528 [0.493, 0.565] | 0.526 [0.494, 0.558] |
| B2 | 0.999 [0.998, 1.000] | 0.994 [0.989, 1.000] | 0.966 [0.949, 0.980] | 0.929 [0.906, 0.949] | 0.910 [0.885, 0.931] | 0.869 [0.839, 0.895] |

### Adversarial advantage

Balanced accuracy and advantage = TPR - FPR at threshold 0.5 (= 2 × balanced accuracy - 1); maximum advantage = max over thresholds (Youden, an upper bound). 95% bootstrap CIs. Ideal: 0.5, 0, 0.

| Source | A_stat (S1) balanced acc. | A_stat (S1) advantage | A_stat (S1) max advantage | A_PPL (S2) balanced acc. | A_PPL (S2) advantage | A_PPL (S2) max advantage | A_DTE (S4) balanced acc. | A_DTE (S4) advantage | A_DTE (S4) max advantage |
|---|---|---|---|---|---|---|---|---|---|
| A1 | 0.902 [0.883, 0.919] | 0.803 [0.766, 0.839] | 0.812 [0.781, 0.850] | 0.866 [0.844, 0.887] | 0.732 [0.689, 0.775] | 0.745 [0.711, 0.789] | 0.569 [0.538, 0.598] | 0.138 [0.076, 0.197] | 0.157 [0.121, 0.228] |
| A2 | 0.616 [0.586, 0.647] | 0.232 [0.172, 0.294] | 0.243 [0.205, 0.316] | 0.614 [0.583, 0.647] | 0.228 [0.166, 0.294] | 0.266 [0.219, 0.332] | 0.516 [0.485, 0.550] | 0.031 [-0.030, 0.100] | 0.054 [0.029, 0.123] |
| A4 | 0.619 [0.588, 0.650] | 0.238 [0.175, 0.299] | 0.255 [0.200, 0.316] | 0.593 [0.562, 0.622] | 0.186 [0.124, 0.245] | 0.207 [0.155, 0.270] | 0.526 [0.495, 0.557] | 0.052 [-0.009, 0.113] | 0.086 [0.035, 0.156] |
| B2 | 0.989 [0.965, 1.000] | 0.978 [0.930, 1.000] | 0.996 [0.990, 1.000] | 0.759 [0.695, 0.826] | 0.518 [0.391, 0.652] | 0.895 [0.837, 0.942] | 0.500 [0.478, 0.530] | 0.001 [-0.044, 0.060] | 0.791 [0.756, 0.839] |

### A_KL (S3) divergence (bits)

Observed D_KL vs its null (real and decoy items pooled, labels permuted 1000 times, group sizes fixed; p = (1 + #null ≥ observed) / 1001). Noise floor: D_KL between two random halves of the real items.

| Source | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |
|---|---|---|---|---|---|---|---|
| A1 | 0.199 | 0.162 | 0.0010 | 0.182 | 0.162 | 0.0010 | 0.216 |
| A2 | 0.224 | 0.184 | 0.0010 | 0.207 | 0.184 | 0.0010 | 0.219 |
| A4 | 0.219 | 0.182 | 0.0010 | 0.201 | 0.182 | 0.0010 | 0.222 |
| B2 | 0.816 | 0.533 | 0.0010 | 0.938 | 0.478 | 0.0010 | 0.088 |

### Key guessing (N = 100)

| Source | A_stat (S1) S@1 | A_stat (S1) S@10 | A_stat (S1) MRR | A_PPL (S2) S@1 | A_PPL (S2) S@10 | A_PPL (S2) MRR | A_DTE (S4) S@1 | A_DTE (S4) S@10 | A_DTE (S4) MRR |
|---|---|---|---|---|---|---|---|---|---|
| random | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 | 0.010 | 0.100 | 0.052 |
| A1 | 0.678 | 0.891 | 0.753 | 0.385 | 0.837 | 0.544 | 0.031 | 0.176 | 0.088 |
| A2 | 0.019 | 0.228 | 0.094 | 0.017 | 0.249 | 0.091 | 0.004 | 0.098 | 0.045 |
| A4 | 0.050 | 0.236 | 0.117 | 0.010 | 0.149 | 0.067 | 0.015 | 0.119 | 0.060 |
| B2 | 0.982 | 1.000 | 0.991 | 0.145 | 0.964 | 0.394 | 0.000 | 0.582 | 0.132 |

### Model-free rejection of decoys (%)

| Source | Messages | Truncated | Non-canonical | Non-normalized | Empty | Rejectable messages | Rejectable sequences |
|---|---|---|---|---|---|---|---|
| A1 | 3824 | 0.1 | 5.0 | 1.0 | 0.0 | 5.8 | 36.6 |
| A2 | 3824 | 0.0 | 3.0 | 0.9 | 0.0 | 3.7 | 22.8 |
| A4 | 3824 | 0.0 | 3.2 | 0.7 | 0.0 | 3.8 | 24.5 |
| B2 | 3824 | 17.9 | 25.3 | 16.2 | 0.1 | 31.9 | 96.9 |

### A_DTE inputs: mean bits per message (real / decoy) and fallback tokens

| Source | Real bits/msg | Decoy bits/msg | Real bits/token | Decoy bits/token | Fallback tokens (real / decoy) |
|---|---|---|---|---|---|
| A1 | 128.54 | 136.35 | 4.249 | 4.219 | 0 / 0 |
| A2 | 110.02 | 113.42 | 3.645 | 3.654 | 0 / 0 |
| A4 | 108.59 | 106.07 | 3.597 | 3.518 | 0 / 0 |
| B2 | 167.26 | 331.66 | 5.638 | 5.493 | 0 / 0 |

## Assumptions (details in docs/cord19_assumptions.md)

- Subset: CORD-19 2022-06-02 metadata.csv abstracts, ≥ 2020, COVID-19 / SARS-CoV-2 / 2019-nCoV in title or abstract, English by heuristic, deduplicated by abstract.
- Messages: spaCy sentences, section labels removed, DailyDialog normalization, 8–40 words; sequences = 8 consecutive kept sentences of one abstract; splits by abstract in the DailyDialog proportions.
- Transcript format unchanged from DailyDialog (conversation header, A:/B: tags), which does not match abstract sentences.
- PPL: gpt2-medium is Liu's model; scored per message after <|endoftext|>. DKL: unigram words, add-one smoothing, reference = CORD-19 train sentences. Liu states neither.
- B2: SAAC-rejected messages cannot be encoded; the attacks use all real messages (as on DailyDialog), plus the encodable-only sensitivity row in the single-message setting.
- T* chosen on CORD-19 validation with 100 decoys per T; seed length 1024 bits (every validation message fits for every scheme).
