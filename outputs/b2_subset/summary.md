# B2 on the genuine conversations B2 can encrypt (encryptable subset)

## Subset, balance, provenance

- Encryptable subset = genuine items whose every B2 message is `encrypted_ok` in outputs/genuine_check/genuine_flags.csv: DailyDialog 8 turns 351/478, 10 turns 230/322, CORD-19 sequence 55/478, single 699/1000.
- **Primary** (used by the paper): subset genuine + the B2 decoys at the same index positions (decoy k pairs with the genuine item at position k of the stored real order; deterministic). **Sensitivity**: subset genuine + all saved B2 decoys.
- Distinguishing, A_KL: eval_security.main() / cord19_eval.main() rerun unchanged on the stored feature caches with only the B2 rows restricted (scripts/b2sub_security.py, scripts/b2sub_cord19.py); all sources in the original order, seed 42. FED: eval_fed.summarize() on the stored per-dialogue scores, default_rng(42) (scripts/b2sub_fed.py).
- Key guessing (main): sensitivity fit (subset genuine vs all decoys), each subset genuine item ranked against its original 99-decoy pool (eval_security.key_guessing with seed 42 + original index). Extra row: the primary run's built-in key guessing (pool = subset decoys, seed 42 + subset index).
- **Caveat (10 turns, CORD-19 sequence):** the bootstrap generator of distinguish() is shared across sources and draws n values per resample, so B2's smaller n shifts the draws of everything computed after B2 at 8 turns (B2's own CIs at 10 turns; the A rows' CIs at 10 turns). In cord19_eval the single setting runs first, so the CIs of the sequence setting are shifted the same way. Point estimates are unaffected. advantage_ci, divergence and FED use their own generators per source.
- CI flag: **wide** = upper − lower > 0.20; **contains chance** = CI contains AUC 0.5, Adv 0 or S@1 0.01. Flags only; no value dropped or altered. S@1 has no CI in the original runs: a bootstrap CI over the ranked genuine items (1000 resamples, default_rng(42)) is added here for the flag rule only, for old and new.
- Adv and balanced accuracy use the fixed threshold 0.5 on the out-of-fold P(decoy), as in the original. In the sensitivity runs the classes are unbalanced (DailyDialog 351/478 and 230/322, CORD-19 55/478 and 699/1000 genuine/decoy); the original runs and the primary runs are balanced.
- Inputs: outputs/b2_fix/security/{features.csv, distinguish.csv, kg.csv, summary.md}; outputs/b2_fix/fed{8,10}/{scores_conditional.csv, report.json}; outputs/b2_fix/cord19/eval/{features.csv, distinguish.csv, divergence.csv, kg.csv, part1.csv}; outputs/b2_fix/decoys/{dd8, dd10, cord19_seq/B2, cord19_single/B2}/decoys.jsonl; data/processed/{dialogs_test.jsonl, cord19/}; outputs/genuine_check/genuine_flags.csv.

## Reproduction checks (A1–A4 rows of the reruns vs B2-fix)

| run | rows | max abs diff, point estimates (8 and 10 turns) | max abs diff, CIs at 8 turns | max abs diff, CIs at 10 turns (shifted stream) | A_KL rows max abs diff |
|---|---|---|---|---|---|
| DailyDialog security, primary | 24 | 0 | 0 | 0.00652 | 0 (3-decimal summary) |
| DailyDialog security, sensitivity | 24 | 0 | 0 | 0.00829 | 0 (3-decimal summary) |
| CORD-19, primary | 12 | 0 | single: 0 | sequence: 0.00523 (shifted stream) | 0 |
| CORD-19, sensitivity | 12 | 0 | single: 0 | sequence: 0.00416 (shifted stream) | 0 |

- FED: the stored B2 rows reproduce from the stored per-dialogue scores with max abs diff 1.8e-15 (8 turns), 1.8e-15 (10 turns) (CSV float rounding).
- CORD-19 genuine perplexity / D_KL recomputed on all 3,824 sequence messages vs the stored part1 real row: max abs diff 0.

## DailyDialog 8 turns

### 1. Distinguishing (B2): ROC-AUC and Adv with 95% CI

n (genuine / decoy): old 478 / 478; primary 351 / 351; sensitivity 351 / 478.

| attacker | metric | old | primary | Δ primary | flag primary | sensitivity | Δ sensitivity | flag sensitivity |
|---|---|---|---|---|---|---|---|---|
| A_stat | ROC-AUC | 0.999 [0.997, 1.000] | 0.999 [0.997, 1.000] | -0.000 |  | 0.999 [0.998, 1.000] | +0.000 |  |
| A_stat | Adv | 0.992 [0.983, 0.998] | 0.989 [0.977, 0.997] | -0.003 |  | 0.993 [0.985, 1.000] | +0.001 |  |
| A_PPL | ROC-AUC | 0.982 [0.972, 0.990] | 0.982 [0.970, 0.991] | +0.000 |  | 0.984 [0.974, 0.992] | +0.002 |  |
| A_PPL | Adv | 0.897 [0.870, 0.927] | 0.920 [0.888, 0.949] | +0.023 |  | 0.923 [0.895, 0.949] | +0.025 |  |
| A_DTE | ROC-AUC | 0.988 [0.981, 0.994] | 0.989 [0.981, 0.996] | +0.001 |  | 0.990 [0.982, 0.995] | +0.002 |  |
| A_DTE | Adv | 0.918 [0.893, 0.942] | 0.929 [0.902, 0.955] | +0.010 |  | 0.926 [0.900, 0.949] | +0.007 |  |

### 2. Key guessing (B2), N = 100

n ranked genuine: old 478, new 351. Pool: 99 decoys from all 478 saved B2 decoys.

| attacker | row | n | S@1 [bootstrap CI] | flag | S@10 | MRR | Δ S@1 | Δ S@10 | Δ MRR |
|---|---|---|---|---|---|---|---|---|---|
| A_stat | old | 478 | 0.937 [0.914, 0.958] |  | 1.000 | 0.969 | | | |
| A_stat | new: fit on subset genuine vs all decoys | 351 | 0.929 [0.903, 0.954] |  | 1.000 | 0.964 | -0.008 | +0.000 | -0.005 |
| A_stat | extra: primary built-in (pool = 99 of the 351 subset decoys) | 351 | 0.883 [0.846, 0.917] |  | 1.000 | 0.941 | -0.054 | +0.000 | -0.027 |
| A_PPL | old | 478 | 0.305 [0.266, 0.349] |  | 0.977 | 0.551 | | | |
| A_PPL | new: fit on subset genuine vs all decoys | 351 | 0.368 [0.316, 0.416] |  | 0.989 | 0.598 | +0.062 | +0.012 | +0.046 |
| A_PPL | extra: primary built-in (pool = 99 of the 351 subset decoys) | 351 | 0.268 [0.222, 0.319] |  | 0.991 | 0.537 | -0.038 | +0.014 | -0.014 |
| A_DTE | old | 478 | 0.506 [0.466, 0.550] |  | 0.985 | 0.693 | | | |
| A_DTE | new: fit on subset genuine vs all decoys | 351 | 0.504 [0.453, 0.556] |  | 0.994 | 0.705 | -0.002 | +0.009 | +0.012 |
| A_DTE | extra: primary built-in (pool = 99 of the 351 subset decoys) | 351 | 0.476 [0.425, 0.527] |  | 0.997 | 0.696 | -0.030 | +0.012 | +0.002 |

### 3. A_KL (B2), bits

| quantity | old | primary | Δ primary | sensitivity | Δ sensitivity |
|---|---|---|---|---|---|
| KL(genuine ‖ decoy) | 0.525 | 0.514 | -0.011 | 0.501 | -0.024 |
| null 95th pct | 0.201 | 0.22 | +0.019 | 0.224 | +0.023 |
| p | 0.001 | 0.001 | +0.000 | 0.001 | +0.000 |
| KL(decoy ‖ genuine) | 0.55 | 0.53 | -0.020 | 0.547 | -0.003 |
| null 95th pct | 0.201 | 0.22 | +0.019 | 0.203 | +0.002 |
| p | 0.001 | 0.001 | +0.000 | 0.001 | +0.000 |
| noise floor (genuine vs genuine) | 0.1 | 0.102 | +0.002 | 0.092 | -0.008 |

(n genuine / decoy: primary 351 / 351, sensitivity 351 / 478; values as printed by eval_security's summary, 3 decimals.)

### 4. FED (DialoGPT-large, conditional): B2 decoy − genuine, 95% bootstrap CI

n (genuine / decoy): old 478 / 478; primary 351 / 351; sensitivity 351 / 478. * = CI excludes 0.

| quality | old | primary | Δ primary | sensitivity | Δ sensitivity |
|---|---|---|---|---|---|
| turn/relevant | +0.692 [+0.633, +0.749]* | +0.709 [+0.641, +0.777]* | +0.017 | +0.716 [+0.656, +0.779]* | +0.025 |
| turn/understandable | +0.256 [+0.226, +0.285]* | +0.273 [+0.240, +0.307]* | +0.017 | +0.268 [+0.236, +0.298]* | +0.013 |
| turn/correct | +0.715 [+0.644, +0.787]* | +0.736 [+0.648, +0.820]* | +0.021 | +0.741 [+0.671, +0.813]* | +0.026 |
| turn/fluent | +0.266 [+0.237, +0.293]* | +0.280 [+0.245, +0.314]* | +0.015 | +0.275 [+0.244, +0.304]* | +0.010 |
| dialog/coherent | +0.768 [+0.671, +0.867]* | +0.812 [+0.697, +0.932]* | +0.044 | +0.810 [+0.700, +0.918]* | +0.041 |
| dialog/error recovery | +1.461 [+1.339, +1.582]* | +1.518 [+1.367, +1.664]* | +0.057 | +1.518 [+1.377, +1.659]* | +0.056 |
| dialog/depth | +0.691 [+0.582, +0.795]* | +0.728 [+0.607, +0.844]* | +0.037 | +0.735 [+0.624, +0.849]* | +0.044 |
| dialog/diverse | +0.722 [+0.611, +0.837]* | +0.774 [+0.649, +0.899]* | +0.053 | +0.776 [+0.653, +0.894]* | +0.054 |

## DailyDialog 10 turns

### 1. Distinguishing (B2): ROC-AUC and Adv with 95% CI

n (genuine / decoy): old 322 / 322; primary 230 / 230; sensitivity 230 / 322.

| attacker | metric | old | primary | Δ primary | flag primary | sensitivity | Δ sensitivity | flag sensitivity |
|---|---|---|---|---|---|---|---|---|
| A_stat | ROC-AUC | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | +0.000 |  | 1.000 [1.000, 1.000] | +0.000 |  |
| A_stat | Adv | 0.991 [0.978, 1.000] | 0.991 [0.978, 1.000] | +0.001 |  | 0.993 [0.980, 1.000] | +0.002 |  |
| A_PPL | ROC-AUC | 0.991 [0.985, 0.995] | 0.993 [0.987, 0.998] | +0.003 |  | 0.993 [0.989, 0.997] | +0.003 |  |
| A_PPL | Adv | 0.925 [0.896, 0.954] | 0.935 [0.901, 0.962] | +0.009 |  | 0.939 [0.911, 0.965] | +0.014 |  |
| A_DTE | ROC-AUC | 0.997 [0.994, 0.999] | 0.996 [0.992, 0.999] | -0.001 |  | 0.997 [0.995, 0.999] | +0.001 |  |
| A_DTE | Adv | 0.947 [0.923, 0.971] | 0.948 [0.916, 0.975] | +0.001 |  | 0.957 [0.934, 0.977] | +0.010 |  |

### 2. Key guessing (B2), N = 100

n ranked genuine: old 322, new 230. Pool: 99 decoys from all 322 saved B2 decoys.

| attacker | row | n | S@1 [bootstrap CI] | flag | S@10 | MRR | Δ S@1 | Δ S@10 | Δ MRR |
|---|---|---|---|---|---|---|---|---|---|
| A_stat | old | 322 | 0.988 [0.975, 0.997] |  | 1.000 | 0.993 | | | |
| A_stat | new: fit on subset genuine vs all decoys | 230 | 0.987 [0.970, 1.000] |  | 1.000 | 0.993 | -0.001 | +0.000 | +0.001 |
| A_stat | extra: primary built-in (pool = 99 of the 230 subset decoys) | 230 | 0.996 [0.987, 1.000] |  | 1.000 | 0.998 | +0.008 | +0.000 | +0.005 |
| A_PPL | old | 322 | 0.674 [0.624, 0.721] |  | 0.984 | 0.782 | | | |
| A_PPL | new: fit on subset genuine vs all decoys | 230 | 0.735 [0.674, 0.791] |  | 0.996 | 0.823 | +0.061 | +0.011 | +0.041 |
| A_PPL | extra: primary built-in (pool = 99 of the 230 subset decoys) | 230 | 0.722 [0.661, 0.778] |  | 1.000 | 0.815 | +0.048 | +0.016 | +0.034 |
| A_DTE | old | 322 | 0.823 [0.780, 0.860] |  | 0.997 | 0.895 | | | |
| A_DTE | new: fit on subset genuine vs all decoys | 230 | 0.839 [0.791, 0.887] |  | 1.000 | 0.905 | +0.016 | +0.003 | +0.010 |
| A_DTE | extra: primary built-in (pool = 99 of the 230 subset decoys) | 230 | 0.817 [0.765, 0.865] |  | 1.000 | 0.880 | -0.006 | +0.003 | -0.015 |

### 3. A_KL (B2), bits

| quantity | old | primary | Δ primary | sensitivity | Δ sensitivity |
|---|---|---|---|---|---|
| KL(genuine ‖ decoy) | 0.525 | 0.507 | -0.018 | 0.497 | -0.028 |
| null 95th pct | 0.215 | 0.236 | +0.021 | 0.24 | +0.025 |
| p | 0.001 | 0.001 | +0.000 | 0.001 | +0.000 |
| KL(decoy ‖ genuine) | 0.541 | 0.519 | -0.022 | 0.54 | -0.001 |
| null 95th pct | 0.214 | 0.236 | +0.022 | 0.217 | +0.003 |
| p | 0.001 | 0.001 | +0.000 | 0.001 | +0.000 |
| noise floor (genuine vs genuine) | 0.104 | 0.106 | +0.002 | 0.094 | -0.010 |

(n genuine / decoy: primary 230 / 230, sensitivity 230 / 322; values as printed by eval_security's summary, 3 decimals.)

### 4. FED (DialoGPT-large, conditional): B2 decoy − genuine, 95% bootstrap CI

n (genuine / decoy): old 322 / 322; primary 230 / 230; sensitivity 230 / 322. * = CI excludes 0.

| quality | old | primary | Δ primary | sensitivity | Δ sensitivity |
|---|---|---|---|---|---|
| turn/relevant | +0.836 [+0.768, +0.913]* | +0.842 [+0.755, +0.927]* | +0.006 | +0.863 [+0.786, +0.940]* | +0.027 |
| turn/understandable | +0.262 [+0.227, +0.294]* | +0.257 [+0.217, +0.297]* | -0.004 | +0.270 [+0.233, +0.305]* | +0.008 |
| turn/correct | +0.880 [+0.798, +0.966]* | +0.892 [+0.791, +0.994]* | +0.012 | +0.913 [+0.824, +1.004]* | +0.033 |
| turn/fluent | +0.292 [+0.259, +0.326]* | +0.283 [+0.244, +0.323]* | -0.009 | +0.297 [+0.262, +0.332]* | +0.005 |
| dialog/coherent | +0.890 [+0.759, +1.020]* | +0.969 [+0.820, +1.118]* | +0.078 | +1.000 [+0.854, +1.149]* | +0.109 |
| dialog/error recovery | +1.466 [+1.304, +1.634]* | +1.557 [+1.363, +1.751]* | +0.091 | +1.584 [+1.395, +1.764]* | +0.118 |
| dialog/depth | +0.759 [+0.630, +0.894]* | +0.830 [+0.675, +0.985]* | +0.071 | +0.858 [+0.708, +1.000]* | +0.099 |
| dialog/diverse | +0.734 [+0.596, +0.875]* | +0.815 [+0.651, +0.991]* | +0.081 | +0.851 [+0.692, +1.007]* | +0.117 |

## 5. Model-free rejection of B2 decoys

Decoy-only quantity (flags of the B2 decoys); the decoy set is unchanged, so the values are those already reported (DailyDialog 96.9% / 98.4% rejectable decoy dialogues at 8 / 10 turns; CORD-19 sequence 96.9%, single 30.6%). Not recomputed. In the primary pairing, a subset of the decoys enters the attacks; the rejection rate itself is reported over all saved decoys.

## 6. CORD-19

### sequence setting

n (genuine / decoy): old 478 / 478; primary 55 / 55; sensitivity 55 / 478.

| attacker | metric | old | primary | width | flag | Δ primary | sensitivity | width | flag | Δ sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|
| A_stat | Adv | 0.987 [0.977, 0.996] | 0.982 [0.940, 1.000] | 0.060 |  | -0.006 | 0.978 [0.930, 1.000] | 0.070 |  | -0.010 |
| A_stat | ROC-AUC | 1.000 [0.999, 1.000] | 0.995 [0.982, 1.000] | 0.018 |  | -0.004 | 0.999 [0.998, 1.000] | 0.002 |  | -0.000 |
| A_PPL | Adv | 0.799 [0.759, 0.834] | 0.891 [0.809, 0.965] | 0.156 |  | +0.092 | 0.518 [0.391, 0.652] | 0.261 | **wide** | -0.281 |
| A_PPL | ROC-AUC | 0.953 [0.939, 0.966] | 0.988 [0.971, 1.000] | 0.029 |  | +0.035 | 0.966 [0.949, 0.980] | 0.030 |  | +0.013 |
| A_DTE | Adv | 0.747 [0.704, 0.784] | 0.727 [0.594, 0.849] | 0.254 | **wide** | -0.020 | 0.001 [-0.044, 0.060] | 0.104 | **contains chance** | -0.746 |
| A_DTE | ROC-AUC | 0.903 [0.882, 0.925] | 0.896 [0.823, 0.953] | 0.130 |  | -0.007 | 0.910 [0.885, 0.931] | 0.046 |  | +0.007 |

Key guessing S@1 (N = 100; new: fit on subset genuine vs all decoys, original pool per item; n ranked old 478, new 55; extra: primary built-in, pool = 55 of the 55 subset decoys):

| attacker | old S@1 [CI] | flag | new S@1 [CI] | width | flag | Δ | extra: primary built-in S@1 [CI] | flag |
|---|---|---|---|---|---|---|---|---|
| A_stat | 0.979 [0.967, 0.992] |  | 0.945 [0.873, 1.000] | 0.127 |  | -0.034 | 0.745 [0.618, 0.855] | **wide** |
| A_PPL | 0.123 [0.094, 0.151] |  | 0.145 [0.055, 0.236] | 0.182 |  | +0.022 | 0.691 [0.564, 0.800] | **wide** |
| A_DTE | 0.008 [0.000, 0.017] | **contains chance** | 0.000 [0.000, 0.000] | 0.000 |  | -0.008 | 0.036 [0.000, 0.091] | **contains chance** |

Genuine side, Part 1 metrics (cord19_eval.ppl_stats / kl_both; no CI in the original):

| quantity | old (all genuine) | new (subset) | Δ | messages old / new |
|---|---|---|---|---|
| median PPL, gpt2-medium | 59.486 | 49.878 | -9.608 | 3824 / 440 |
| median PPL, gpt2-large | 55.779 | 46.890 | -8.889 | 3824 / 440 |
| D_KL(genuine ‖ train ref), bits | 0.309 | 1.395 | +1.086 | 3824 / 440 |
| D_KL(train ref ‖ genuine), bits | 0.215 | 1.126 | +0.911 | 3824 / 440 |

(Old = stored part1.csv real row, reproduced here on all 3,824 messages; see reproduction checks.)

### single setting

n (genuine / decoy): old 1000 / 1000; primary 699 / 699; sensitivity 699 / 1000.

| attacker | metric | old | primary | width | flag | Δ primary | sensitivity | width | flag | Δ sensitivity |
|---|---|---|---|---|---|---|---|---|---|---|
| A_stat | Adv | 0.582 [0.544, 0.615] | 0.594 [0.553, 0.636] | 0.083 |  | +0.012 | 0.558 [0.519, 0.596] | 0.077 |  | -0.024 |
| A_stat | ROC-AUC | 0.843 [0.826, 0.860] | 0.846 [0.825, 0.868] | 0.044 |  | +0.004 | 0.845 [0.825, 0.864] | 0.039 |  | +0.002 |
| A_PPL | Adv | 0.291 [0.249, 0.332] | 0.300 [0.253, 0.350] | 0.096 |  | +0.009 | 0.210 [0.169, 0.254] | 0.085 |  | -0.081 |
| A_PPL | ROC-AUC | 0.684 [0.661, 0.706] | 0.701 [0.674, 0.728] | 0.055 |  | +0.016 | 0.702 [0.677, 0.726] | 0.049 |  | +0.017 |
| A_DTE | Adv | 0.223 [0.188, 0.260] | 0.260 [0.212, 0.307] | 0.095 |  | +0.037 | -0.267 [-0.300, -0.231] | 0.069 |  | -0.490 |
| A_DTE | ROC-AUC | 0.492 [0.465, 0.520] | 0.509 [0.474, 0.542] | 0.068 | **contains chance** | +0.016 | 0.499 [0.471, 0.528] | 0.057 | **contains chance** | +0.007 |

Key guessing S@1 (N = 100; new: fit on subset genuine vs all decoys, original pool per item; n ranked old 1000, new 699; extra: primary built-in, pool = 99 of the 699 subset decoys):

| attacker | old S@1 [CI] | flag | new S@1 [CI] | width | flag | Δ | extra: primary built-in S@1 [CI] | flag |
|---|---|---|---|---|---|---|---|---|
| A_stat | 0.014 [0.007, 0.022] | **contains chance** | 0.017 [0.009, 0.027] | 0.019 | **contains chance** | +0.003 | 0.017 [0.009, 0.029] | **contains chance** |
| A_PPL | 0.004 [0.001, 0.008] |  | 0.009 [0.003, 0.016] | 0.013 | **contains chance** | +0.005 | 0.011 [0.004, 0.020] | **contains chance** |
| A_DTE | 0.000 [0.000, 0.000] |  | 0.000 [0.000, 0.000] | 0.000 |  | +0.000 | 0.000 [0.000, 0.000] |  |

Genuine side, Part 1 metrics (cord19_eval.ppl_stats / kl_both; no CI in the original):

| quantity | old (all genuine) | new (subset) | Δ | messages old / new |
|---|---|---|---|---|
| median PPL, gpt2-medium | 56.382 | 54.358 | -2.024 | 1000 / 699 |
| median PPL, gpt2-large | 54.374 | 51.687 | -2.687 | 1000 / 699 |
| D_KL(genuine ‖ train ref), bits | 0.882 | 1.117 | +0.236 | 1000 / 699 |
| D_KL(train ref ‖ genuine), bits | 0.647 | 0.845 | +0.198 | 1000 / 699 |

(The stored part1.csv has no single-message genuine row; old = all 1,000 single sentences, computed here.)

## 7. B2 encryptability (correct-key run, outputs/genuine_check/genuine_flags.csv)

| setting | basis | unencryptable messages | messages | % | dialogues with ≥ 1 unencryptable | dialogues | % |
|---|---|---|---|---|---|---|---|
| dd8 | DailyDialog, 8 turns: evaluated dialogues (first 8 turns of the 478 test dialogues with ≥ 8 turns) | 158 | 3824 | 4.13 | 127 | 478 | 26.6 |
| dd10 | DailyDialog, 10 turns: evaluated dialogues (first 10 turns of the 322 with ≥ 10 turns) | 121 | 3220 | 3.76 | 92 | 322 | 28.6 |
| seq8 | CORD-19 sequence: 478 test abstracts × 8 sentences | 933 | 3824 | 24.40 | 423 | 478 | 88.5 |
| single | CORD-19 single: 1,000 test sentences | 301 | 1000 | 30.10 | 301 | 1000 | 30.1 |

All unencryptable messages are SAAC out-of-support (no capacity, length or other cause).

Provenance of the rates in the paper text:
- "3.3% on DailyDialog" = 7 of 212 messages outside the SAAC support, DailyDialog **validation** split, 30 dialogues (outputs/runs/eval_b2_saac/report.json, saac_support: msg_in_support_pct 96.698; reproduced in outputs/cord19/capacity/saac_check.md and docs/cord19_assumptions.md). It does not match the test-set rates above (4.13% at 8 turns, 3.76% at 10 turns).
- "24.4% of the test sentences" (CORD-19) = 933 of 3,824 test sequence messages (outputs/cord19/capacity/b2_test.json; table "SAAC rejection rate (B2)" of outputs/cord19/summary.md and outputs/b2_fix/cord19/summary.md). It matches the CORD-19 sequence row above (933 / 3,824 = 24.40%).

## Commands and runtime

```
python scripts/b2sub_security.py primary
python scripts/b2sub_security.py sensitivity
python scripts/b2sub_cord19.py primary
python scripts/b2sub_cord19.py sensitivity
python scripts/b2sub_fed.py
python scripts/b2sub_cord19_ppl.py      # only model run: gpt2-medium / gpt2-large NLL of genuine CORD-19 messages
python scripts/b2sub_report.py
```

- cord19_ppl done in 2 min
- security primary done in 4 min
- cord19 primary done in 5 min
- security sensitivity done in 5 min
- cord19 sensitivity done in 5 min

## Regression check (outputs/b2_subset/regression)

| check | result |
|---|---|
| scripts/test_b1.py | all B1 tests passed (exit 0) |
| .venv pip freeze (123 lines) | identical to outputs/genuine_check/pip_freeze_venv_before.txt |
| git status | untracked only: outputs/b2_subset/, scripts/b2sub_{common,security,cord19,cord19_ppl,fed,report}.py; no tracked file modified |
