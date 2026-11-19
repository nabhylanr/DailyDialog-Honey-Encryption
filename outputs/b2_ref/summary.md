# B2-ref: B2 with the reference SAAC coder (sensitivity analysis)

## Variant

- **B2-ref** = B2 (GPT-2 medium, no fine-tuning, no context, prompt `[<|endoftext|>]`, T = 1, δ = 0.01, min top-k 50, 1024-bit seed, max 256 tokens, B2's MessageVocab grammar of the fixed src/dte.py with special ids excluded, stop at the first terminal "…\n" token), except the per-step truncation and arithmetic, which are the N3 port of the reference saac.py in scripts/b2val_coders.py, imported (`_n3_cdf`, `_n3_update`): rule #4 nucleus size k = max(50, adaptive), adaptive = first probability-sorted index with cumulative mass ≥ 2^−δ, so the threshold-crossing token is dropped (B2 keeps it); rule #5 low-probability cap (p < 1/range); rule #6 26-bit sliding window with round(), overfill trimmed, residual mass to the last kept token, seed consumed bit by bit (utils.num_same_from_beg). Coder: scripts/b2ref_coder.py (B2Ref, a subclass of dte.DTE overriding decode/encode only).
- **The one deliberate deviation from the reference code:** B2's message grammar is applied to the logits (disallowed tokens → −1e20 before `_n3_cdf`) and decoding stops at the first terminal "…\n" token, so a chat decoy has message boundaries. The reference masks only `<|endoftext|>` and "\n\n" and stops when the seed bits are consumed.
- Decoded status: eom (terminal token), exhausted (all 1,024 seed bits consumed before a terminal), max_tokens (256 steps).
- Encryption: port of n3_encode (= decode_saac without its BPE-fix branch) on B2's canonical message ids; rank ≥ k → out-of-support; > 256 tokens or > 1,024 encoded bits → rejected; seed = encoded bits + uniform fill from Random(42); then decrypted with B2Ref.decode.
- **A_DTE (S4) ignores the SAAC truncation for both B2 and B2-ref**: eval_security's S4 scores every candidate with untruncated GPT-2 medium bits (the existing approximation of the B2 rows); the same function is used for B2-ref.

## N3 match check

B2Ref.decode_ids in N3 mode (no grammar, no terminal stop, 256 steps) vs b2val_coders.n3_decode on the same recorded logits, 200 seeds (Random(43), first 200 x 128 bytes (B2 dd8 stream)): **200/200 identical token-id sequences (100.0%)**, 40467 tokens.

## Reproduction checks

| check | rows | max abs diff (all values incl. CIs) |
|---|---|---|
| control rerun (B2-fix inputs) vs outputs/b2_fix/security, all rows | 30 | 0 |
| control rerun, B2 rows only (= stored B2 values) | 6 | 0 |
| B2-ref rerun, A1–A4 rows vs outputs/b2_fix/security (both lengths, CIs included) | 24 | 0 |
| A_KL rows: B2-ref rerun A1–A4 / control A1–A4 + B2 (3-decimal summaries) | – | 0 / 0 |
| B2 real-side features recomputed vs stored (800 dialogs; S1, S2, S4) | – | 2.84e-14 |

B2-ref occupies B2's slot with the same n (478 / 322 balanced), so the CV folds and all bootstrap streams are those of the B2-fix run.

## 1. Wrong-key decoys and 4. decoy length

Seeds: the B2 decoy streams (8 turns: 300 dialogs Random(43) + 178 dialogs Random(1043), merged with ids +300; 10 turns: 322 dialogs Random(43)), so decoy k of B2-ref and of B2 come from the same seed bytes.

| turns | quantity | B2 | B2-ref | difference |
|---|---|---|---|---|
| 8 | dialogues | 478 | 478 | +0 |
| 8 | messages | 3824 | 3824 | +0 |
| 8 | tokens per message, mean | 60.266 | 63.530 | +3.263 |
| 8 | tokens per message, median | 28.000 | 31.000 | +3.000 |
| 8 | seed exhausted (% of messages) | 15.533 | 14.671 | -0.863 |
| 8 | max_tokens (% of messages) | 1.778 | 2.223 | +0.445 |
| 8 | truncated (% of messages) | 17.312 | 16.893 | -0.418 |
| 8 | non_canonical (% of messages) | 25.235 | 24.817 | -0.418 |
| 8 | non_normalized (% of messages) | 15.873 | 17.207 | +1.334 |
| 8 | empty (% of messages) | 0.026 | 0.026 | +0.000 |
| 8 | rejectable messages (%) | 31.590 | 32.244 | +0.654 |
| 8 | rejectable decoy dialogues (%) | 96.862 | 95.188 | -1.674 |
| 10 | dialogues | 322 | 322 | +0 |
| 10 | messages | 3220 | 3220 | +0 |
| 10 | tokens per message, mean | 60.794 | 63.690 | +2.896 |
| 10 | tokens per message, median | 28.000 | 32.000 | +4.000 |
| 10 | seed exhausted (% of messages) | 15.994 | 14.627 | -1.366 |
| 10 | max_tokens (% of messages) | 1.770 | 2.298 | +0.528 |
| 10 | truncated (% of messages) | 17.764 | 16.925 | -0.839 |
| 10 | non_canonical (% of messages) | 25.559 | 24.565 | -0.994 |
| 10 | non_normalized (% of messages) | 16.242 | 16.894 | +0.652 |
| 10 | empty (% of messages) | 0.031 | 0.031 | +0.000 |
| 10 | rejectable messages (%) | 32.019 | 32.329 | +0.311 |
| 10 | rejectable decoy dialogues (%) | 98.447 | 99.379 | +0.932 |

## 2. Encryption of genuine messages (correct key)

Every message on its own (B2 has no history); 8 turns = first 8 turns of the 478 test dialogues with ≥ 8 turns, 10 turns = first 10 turns of the 322 with ≥ 10. B2 = outputs/genuine_check (same procedure with dte.DTE).

| turns | quantity | B2 | B2-ref | difference |
|---|---|---|---|---|
| 8 | messages | 3824 | 3824 | +0 |
| 8 | rejected: saac_out_of_support | 158 (4.13%) | 159 (4.16%) | +1 |
| 8 | rejected: capacity_over_1024_bits | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | rejected: capacity_seed_exhausted | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | rejected: capacity_empty_interval | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | rejected: over_256_tokens | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | rejected: message_ids_error | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | rejected: reference_arithmetic_error | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | encrypted | 3666 (95.87%) | 3665 (95.84%) | -1 |
| 8 | silent corruption: text differs | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | silent corruption: status differs (same text) | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | dialogues with ≥ 1 rejected message | 127 (26.57%) | 127 (26.57%) | +0 |
| 8 | dialogues with ≥ 1 silently corrupted message | 0 (0.00%) | 0 (0.00%) | +0 |
| 8 | dialogues with ≥ 1 rejected or corrupted message | 127 (26.57%) | 127 (26.57%) | +0 |
| 8 | messages needing > 1,024 bits (encodable tokens) | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | messages | 3220 | 3220 | +0 |
| 10 | rejected: saac_out_of_support | 121 (3.76%) | 122 (3.79%) | +1 |
| 10 | rejected: capacity_over_1024_bits | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | rejected: capacity_seed_exhausted | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | rejected: capacity_empty_interval | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | rejected: over_256_tokens | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | rejected: message_ids_error | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | rejected: reference_arithmetic_error | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | encrypted | 3099 (96.24%) | 3098 (96.21%) | -1 |
| 10 | silent corruption: text differs | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | silent corruption: status differs (same text) | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | dialogues with ≥ 1 rejected message | 92 (28.57%) | 92 (28.57%) | +0 |
| 10 | dialogues with ≥ 1 silently corrupted message | 0 (0.00%) | 0 (0.00%) | +0 |
| 10 | dialogues with ≥ 1 rejected or corrupted message | 92 (28.57%) | 92 (28.57%) | +0 |
| 10 | messages needing > 1,024 bits (encodable tokens) | 0 (0.00%) | 0 (0.00%) | +0 |

B2's capacity is checked inside dte.DTE.encode (seed exhausted = more than 1,024 bits); out-of-support messages have no bit count under either scheme. B2-ref encoded bits per encrypted message: mean 98.8, max 516 (8 turns).

## 3. Metrics, DailyDialog 8 turns

Rows: **full** = all 478 genuine dialogues and 478 decoys (the paper's B2 rows); **both encrypt** = the 351 genuine dialogues that B2 encrypts and B2-ref encrypts and recovers exactly, with the decoys at the same positions (primary pairing, as outputs/b2_subset).

### Distinguishing: ROC-AUC and Adv, 95% CI

| row | n (genuine / decoy) | attacker | metric | B2 | B2-ref | difference | flag B2-ref |
|---|---|---|---|---|---|---|---|
| full | 478 / 478 | A_stat | ROC-AUC | 0.999 [0.997, 1.000] | 1.000 [0.999, 1.000] | +0.001 |  |
| full | 478 / 478 | A_stat | Adv | 0.992 [0.983, 0.998] | 0.992 [0.983, 0.998] | +0.000 |  |
| full | 478 / 478 | A_PPL | ROC-AUC | 0.982 [0.972, 0.990] | 0.979 [0.969, 0.988] | -0.003 |  |
| full | 478 / 478 | A_PPL | Adv | 0.897 [0.870, 0.927] | 0.900 [0.872, 0.925] | +0.002 |  |
| full | 478 / 478 | A_DTE | ROC-AUC | 0.988 [0.981, 0.994] | 0.989 [0.982, 0.994] | +0.001 |  |
| full | 478 / 478 | A_DTE | Adv | 0.918 [0.893, 0.942] | 0.908 [0.881, 0.934] | -0.010 |  |
| both encrypt | 351 / 351 | A_stat | ROC-AUC | 0.999 [0.997, 1.000] | 1.000 [1.000, 1.000] | +0.001 |  |
| both encrypt | 351 / 351 | A_stat | Adv | 0.989 [0.977, 0.997] | 0.991 [0.981, 1.000] | +0.003 |  |
| both encrypt | 351 / 351 | A_PPL | ROC-AUC | 0.982 [0.970, 0.991] | 0.989 [0.980, 0.995] | +0.007 |  |
| both encrypt | 351 / 351 | A_PPL | Adv | 0.920 [0.888, 0.949] | 0.923 [0.894, 0.950] | +0.003 |  |
| both encrypt | 351 / 351 | A_DTE | ROC-AUC | 0.989 [0.981, 0.996] | 0.995 [0.990, 0.998] | +0.006 |  |
| both encrypt | 351 / 351 | A_DTE | Adv | 0.929 [0.902, 0.955] | 0.920 [0.890, 0.945] | -0.009 |  |

### Key guessing (N = 100)

full: built-in (each genuine dialogue against 99 of the full decoy pool, seed 42 + index). both encrypt: fit on subset genuine vs all decoys, original 99-decoy pool (seed 42 + original index); extra row: primary built-in (pool = 99 of the subset decoys).

| row | n | attacker | B2 S@1 | B2-ref S@1 | difference | B2 MRR | B2-ref MRR | difference |
|---|---|---|---|---|---|---|---|---|
| full | 478 | A_stat | 0.937 | 0.998 | +0.061 | 0.969 | 0.998 | +0.029 |
| both encrypt: fit on subset genuine vs all decoys | 351 | A_stat | 0.929 | 1.000 | +0.071 | 0.964 | 1.000 | +0.036 |
| both encrypt: extra, primary built-in | 351 | A_stat | 0.883 | 1.000 | +0.117 | 0.941 | 1.000 | +0.059 |
| full | 478 | A_PPL | 0.305 | 0.220 | -0.086 | 0.551 | 0.487 | -0.064 |
| both encrypt: fit on subset genuine vs all decoys | 351 | A_PPL | 0.368 | 0.259 | -0.108 | 0.598 | 0.523 | -0.075 |
| both encrypt: extra, primary built-in | 351 | A_PPL | 0.268 | 0.459 | +0.191 | 0.537 | 0.673 | +0.136 |
| full | 478 | A_DTE | 0.506 | 0.542 | +0.036 | 0.693 | 0.720 | +0.026 |
| both encrypt: fit on subset genuine vs all decoys | 351 | A_DTE | 0.504 | 0.499 | -0.006 | 0.705 | 0.700 | -0.005 |
| both encrypt: extra, primary built-in | 351 | A_DTE | 0.476 | 0.724 | +0.248 | 0.696 | 0.838 | +0.142 |

### A_KL: KL(genuine ‖ decoy) − null 95th percentile (bits)

| row | B2: KL / null95 / p | B2-ref: KL / null95 / p | B2 KL − null95 | B2-ref KL − null95 | difference |
|---|---|---|---|---|---|
| full | 0.525 / 0.201 / 0.0010 | 0.507 / 0.197 / 0.0010 | +0.324 | +0.310 | -0.014 |
| both encrypt | 0.514 / 0.220 / 0.0010 | 0.487 / 0.216 / 0.0010 | +0.294 | +0.271 | -0.023 |

### FED (DialoGPT-large, conditional): decoy − genuine, 95% bootstrap CI (* = CI excludes 0)

| row | quality | B2 | B2-ref | difference |
|---|---|---|---|---|
| full (n = 478 / 478) | turn/relevant | +0.692 [+0.633, +0.749]* | +0.775 [+0.716, +0.839]* | +0.084 |
| full (n = 478 / 478) | turn/understandable | +0.256 [+0.226, +0.285]* | +0.251 [+0.221, +0.281]* | -0.005 |
| full (n = 478 / 478) | turn/correct | +0.715 [+0.644, +0.787]* | +0.810 [+0.738, +0.882]* | +0.095 |
| full (n = 478 / 478) | turn/fluent | +0.266 [+0.237, +0.293]* | +0.257 [+0.226, +0.286]* | -0.009 |
| full (n = 478 / 478) | dialog/coherent | +0.768 [+0.671, +0.867]* | +0.838 [+0.734, +0.939]* | +0.069 |
| full (n = 478 / 478) | dialog/error recovery | +1.461 [+1.339, +1.582]* | +1.557 [+1.432, +1.684]* | +0.096 |
| full (n = 478 / 478) | dialog/depth | +0.691 [+0.582, +0.795]* | +0.781 [+0.680, +0.885]* | +0.090 |
| full (n = 478 / 478) | dialog/diverse | +0.722 [+0.611, +0.837]* | +0.810 [+0.699, +0.920]* | +0.089 |
| both encrypt (n = 351 / 351) | turn/relevant | +0.709 [+0.641, +0.777]* | +0.806 [+0.734, +0.876]* | +0.098 |
| both encrypt (n = 351 / 351) | turn/understandable | +0.273 [+0.240, +0.307]* | +0.265 [+0.231, +0.298]* | -0.008 |
| both encrypt (n = 351 / 351) | turn/correct | +0.736 [+0.648, +0.820]* | +0.842 [+0.758, +0.925]* | +0.106 |
| both encrypt (n = 351 / 351) | turn/fluent | +0.280 [+0.245, +0.314]* | +0.265 [+0.231, +0.299]* | -0.015 |
| both encrypt (n = 351 / 351) | dialog/coherent | +0.812 [+0.697, +0.932]* | +0.878 [+0.766, +0.992]* | +0.066 |
| both encrypt (n = 351 / 351) | dialog/error recovery | +1.518 [+1.367, +1.664]* | +1.623 [+1.482, +1.763]* | +0.105 |
| both encrypt (n = 351 / 351) | dialog/depth | +0.728 [+0.607, +0.844]* | +0.835 [+0.716, +0.946]* | +0.107 |
| both encrypt (n = 351 / 351) | dialog/diverse | +0.774 [+0.649, +0.899]* | +0.867 [+0.746, +0.993]* | +0.093 |

### Model-free check: rejectable dialogues (%)

| row | set | B2 | B2-ref | difference |
|---|---|---|---|---|
| full | decoys | 96.9 | 95.2 | -1.7 |
| both encrypt | decoys | 97.2 | 96.3 | -0.9 |
| full | genuine correct-key decryptions (encrypted messages; dialogues = 478) | 0.0 | 0.0 | +0.0 |
| both encrypt | genuine correct-key decryptions (encrypted messages; dialogues = 351) | 0.0 | 0.0 | +0.0 |

Genuine B2-ref flags (encrypted messages, n = 3665): truncated 0, non_canonical 0, non_normalized 0, empty 0; rejectable 0.

## 3. Metrics, DailyDialog 10 turns

Rows: **full** = all 322 genuine dialogues and 322 decoys (the paper's B2 rows); **both encrypt** = the 230 genuine dialogues that B2 encrypts and B2-ref encrypts and recovers exactly, with the decoys at the same positions (primary pairing, as outputs/b2_subset).

### Distinguishing: ROC-AUC and Adv, 95% CI

| row | n (genuine / decoy) | attacker | metric | B2 | B2-ref | difference | flag B2-ref |
|---|---|---|---|---|---|---|---|
| full | 322 / 322 | A_stat | ROC-AUC | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | -0.000 |  |
| full | 322 / 322 | A_stat | Adv | 0.991 [0.978, 1.000] | 0.991 [0.978, 1.000] | +0.000 |  |
| full | 322 / 322 | A_PPL | ROC-AUC | 0.991 [0.985, 0.995] | 0.992 [0.985, 0.997] | +0.001 |  |
| full | 322 / 322 | A_PPL | Adv | 0.925 [0.896, 0.954] | 0.929 [0.899, 0.957] | +0.003 |  |
| full | 322 / 322 | A_DTE | ROC-AUC | 0.997 [0.994, 0.999] | 0.996 [0.992, 0.999] | -0.001 |  |
| full | 322 / 322 | A_DTE | Adv | 0.947 [0.923, 0.971] | 0.944 [0.916, 0.968] | -0.003 |  |
| both encrypt | 230 / 230 | A_stat | ROC-AUC | 1.000 [1.000, 1.000] | 1.000 [0.999, 1.000] | -0.000 |  |
| both encrypt | 230 / 230 | A_stat | Adv | 0.991 [0.978, 1.000] | 0.987 [0.970, 1.000] | -0.004 |  |
| both encrypt | 230 / 230 | A_PPL | ROC-AUC | 0.993 [0.987, 0.998] | 0.994 [0.986, 0.999] | +0.001 |  |
| both encrypt | 230 / 230 | A_PPL | Adv | 0.935 [0.901, 0.962] | 0.939 [0.905, 0.970] | +0.004 |  |
| both encrypt | 230 / 230 | A_DTE | ROC-AUC | 0.996 [0.992, 0.999] | 0.997 [0.995, 0.999] | +0.002 |  |
| both encrypt | 230 / 230 | A_DTE | Adv | 0.948 [0.916, 0.975] | 0.943 [0.911, 0.971] | -0.004 |  |

### Key guessing (N = 100)

full: built-in (each genuine dialogue against 99 of the full decoy pool, seed 42 + index). both encrypt: fit on subset genuine vs all decoys, original 99-decoy pool (seed 42 + original index); extra row: primary built-in (pool = 99 of the subset decoys).

| row | n | attacker | B2 S@1 | B2-ref S@1 | difference | B2 MRR | B2-ref MRR | difference |
|---|---|---|---|---|---|---|---|---|
| full | 322 | A_stat | 0.988 | 0.988 | +0.000 | 0.993 | 0.993 | +0.000 |
| both encrypt: fit on subset genuine vs all decoys | 230 | A_stat | 0.987 | 0.965 | -0.022 | 0.993 | 0.982 | -0.012 |
| both encrypt: extra, primary built-in | 230 | A_stat | 0.996 | 0.965 | -0.030 | 0.998 | 0.981 | -0.017 |
| full | 322 | A_PPL | 0.674 | 0.550 | -0.124 | 0.782 | 0.741 | -0.040 |
| both encrypt: fit on subset genuine vs all decoys | 230 | A_PPL | 0.735 | 0.622 | -0.113 | 0.823 | 0.786 | -0.037 |
| both encrypt: extra, primary built-in | 230 | A_PPL | 0.722 | 0.591 | -0.130 | 0.815 | 0.775 | -0.041 |
| full | 322 | A_DTE | 0.823 | 0.804 | -0.019 | 0.895 | 0.886 | -0.009 |
| both encrypt: fit on subset genuine vs all decoys | 230 | A_DTE | 0.839 | 0.826 | -0.013 | 0.905 | 0.904 | -0.002 |
| both encrypt: extra, primary built-in | 230 | A_DTE | 0.817 | 0.870 | +0.052 | 0.880 | 0.924 | +0.044 |

### A_KL: KL(genuine ‖ decoy) − null 95th percentile (bits)

| row | B2: KL / null95 / p | B2-ref: KL / null95 / p | B2 KL − null95 | B2-ref KL − null95 | difference |
|---|---|---|---|---|---|
| full | 0.525 / 0.215 / 0.0010 | 0.497 / 0.209 / 0.0010 | +0.310 | +0.288 | -0.022 |
| both encrypt | 0.507 / 0.236 / 0.0010 | 0.480 / 0.233 / 0.0010 | +0.271 | +0.247 | -0.024 |

### FED (DialoGPT-large, conditional): decoy − genuine, 95% bootstrap CI (* = CI excludes 0)

| row | quality | B2 | B2-ref | difference |
|---|---|---|---|---|
| full (n = 322 / 322) | turn/relevant | +0.836 [+0.768, +0.913]* | +0.839 [+0.773, +0.909]* | +0.003 |
| full (n = 322 / 322) | turn/understandable | +0.262 [+0.227, +0.294]* | +0.278 [+0.245, +0.312]* | +0.016 |
| full (n = 322 / 322) | turn/correct | +0.880 [+0.798, +0.966]* | +0.877 [+0.801, +0.958]* | -0.003 |
| full (n = 322 / 322) | turn/fluent | +0.292 [+0.259, +0.326]* | +0.310 [+0.277, +0.343]* | +0.018 |
| full (n = 322 / 322) | dialog/coherent | +0.890 [+0.759, +1.020]* | +0.853 [+0.714, +0.980]* | -0.037 |
| full (n = 322 / 322) | dialog/error recovery | +1.466 [+1.304, +1.634]* | +1.418 [+1.253, +1.585]* | -0.047 |
| full (n = 322 / 322) | dialog/depth | +0.759 [+0.630, +0.894]* | +0.713 [+0.587, +0.851]* | -0.047 |
| full (n = 322 / 322) | dialog/diverse | +0.734 [+0.596, +0.875]* | +0.690 [+0.558, +0.819]* | -0.043 |
| both encrypt (n = 230 / 230) | turn/relevant | +0.842 [+0.755, +0.927]* | +0.835 [+0.749, +0.916]* | -0.007 |
| both encrypt (n = 230 / 230) | turn/understandable | +0.257 [+0.217, +0.297]* | +0.276 [+0.236, +0.315]* | +0.019 |
| both encrypt (n = 230 / 230) | turn/correct | +0.892 [+0.791, +0.994]* | +0.868 [+0.776, +0.962]* | -0.025 |
| both encrypt (n = 230 / 230) | turn/fluent | +0.283 [+0.244, +0.323]* | +0.305 [+0.268, +0.343]* | +0.022 |
| both encrypt (n = 230 / 230) | dialog/coherent | +0.969 [+0.820, +1.118]* | +0.918 [+0.768, +1.070]* | -0.051 |
| both encrypt (n = 230 / 230) | dialog/error recovery | +1.557 [+1.363, +1.751]* | +1.502 [+1.307, +1.689]* | -0.056 |
| both encrypt (n = 230 / 230) | dialog/depth | +0.830 [+0.675, +0.985]* | +0.749 [+0.599, +0.903]* | -0.081 |
| both encrypt (n = 230 / 230) | dialog/diverse | +0.815 [+0.651, +0.991]* | +0.759 [+0.600, +0.914]* | -0.056 |

### Model-free check: rejectable dialogues (%)

| row | set | B2 | B2-ref | difference |
|---|---|---|---|---|
| full | decoys | 98.4 | 99.4 | +0.9 |
| both encrypt | decoys | 98.3 | 99.1 | +0.9 |
| full | genuine correct-key decryptions (encrypted messages; dialogues = 322) | 0.0 | 0.0 | +0.0 |
| both encrypt | genuine correct-key decryptions (encrypted messages; dialogues = 230) | 0.0 | 0.0 | +0.0 |

Genuine B2-ref flags (encrypted messages, n = 3098): truncated 0, non_canonical 0, non_normalized 0, empty 0; rejectable 0.

## Provenance, commands, runtime

- B2: outputs/b2_fix/{security, fed8, fed10, decoys/dd8, decoys/dd10}; genuine B2: outputs/genuine_check/genuine_flags.csv.
- B2-ref: outputs/b2_ref/l1/{check, decoys/dd8_main, decoys/dd8_extra, decoys/dd8, fed8}, l2/{decoys/dd10, fed10}, l3/genuine; evaluation outputs/b2_ref/eval/{features_b2ref.csv, security_control, security_full, subset_*, fed.json}.
- Real side of every metric reused (FED: outputs/fed_478 / fed_t10 progress.jsonl; security: stored B2-fix real rows).

```
bash scripts/b2ref_lanes.sh l1   # N3 check, 8-turn decoys, merge, FED 8
bash scripts/b2ref_lanes.sh l2   # 10-turn decoys, FED 10
bash scripts/b2ref_lanes.sh l3   # genuine encryption
python scripts/b2ref_eval.py features && python scripts/b2ref_eval.py security
python scripts/b2ref_eval.py subset && python scripts/b2ref_eval.py fed
python scripts/b2ref_report.py
```

- l1: done check in 17 min; done dd8_main in 80 min; done dd8_extra in 105 min; done merge in 0 min; done fed8 in 1095 min
- l2: done dd10 in 100 min; done fed10 in 1159 min
- l3: done genuine in 73 min
- [2026-11-19 12:09:09] features done in 5 min
- [2026-11-19 12:19:07] security done in 9 min
- [2026-11-19 12:36:28] subset done in 17 min
- [2026-11-19 12:36:35] fed done in 0 min

## Shutdown check (2026-11-19)

The PC shut down after all lanes had logged "done" (l1 fed8 11:37, l2 fed10 11:17, l3 genuine 2026-11-18 15:30); no step was rerun.

- Progress files: dd8_main 300/300, dd8_extra 178/178, merged dd8 478, dd10 322/322, fed8 478 real + 478 B2-ref, fed10 322 + 322, genuine 478 dialogs (7,044 message rows), flags_dd8 478, flags_dd10 322. All 12 jsonl files end with a newline and every line parses; incomplete records dropped: 0.
- Seed positioning: eval_dte.decoys() rebuilds Random(seed + 1) and draws seed_bits/8 bytes × turns for every dialog in order, cached or not, so decoy k always gets the bytes of B2's decoy k; the b2ref_run.py cache only skips the decoding of call k after asserting the sha256 of its seeds equals the stored digest.
- Re-decode (scripts/b2ref_resume_check.py, outputs/b2_ref/resume_check/resume_check.json): last 3 decoys of dd8_main (297–299), dd8_extra (175–177), dd10 (319–321): seed digest, text, ids, status and all decoy.csv flags identical 9/9; last 3 genuine dialogs (test-00407, test-00797, test-00335) with Random(42) advanced by every earlier fill: identical 3/3.

## Regression check

| check | result |
|---|---|
| scripts/test_b1.py | all B1 tests passed (exit 0) |
| DailyDialog exact recovery, 5 test dialogs, A1–A4 (Qwen2.5-0.5B + lora_base_r16_lr0.0001, 1024-bit seed; outputs/b2_ref/regression/recovery_a) | 59 messages per variant, exact recovery 100.0% for A1, A2, A3, A4; cross-process identical 1.0 each; recovery failures 0 |
| .venv pip freeze vs outputs/b2_ref/pip_freeze_venv_before.txt | identical (123 lines) |
| git status | only new paths: outputs/b2_ref/, scripts/b2ref_coder.py, b2ref_eval.py, b2ref_lanes.sh, b2ref_report.py, b2ref_resume_check.py, b2ref_run.py |
