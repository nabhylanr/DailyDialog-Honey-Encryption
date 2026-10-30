# DTE temperature calibration

T is applied as logits / T before the DTE mask and quantization (src/dte.py), in encode and decode alike.
T is chosen on validation only; the test set is used only for the comparison below. A1 and A3 stay at T = 1.

## Implementation checks (validation, 30 dialogs)

- T = 0.8, A1 and A4: exact recovery 100% (212 messages each), fresh-process decode identical.
- T = 1.0: bits.csv, recovery.csv (except latency columns) and decoys identical to the run without temperature.

## Token-level criterion (validation, teacher-forced): entropy of q_T = NLL of the real token

| Variant | T = 1 NLL | T = 1 entropy | T* |
|---|---|---|---|
| A1 | 4.2689 | 4.2475 | no crossing in [0.60, 1.00] |
| A2 | 3.6082 | 3.6198 | 0.9980 |
| A3 | 4.0637 | 4.0853 | 0.9967 |
| A4 | 3.5532 | 3.5622 | 0.9985 |

Full grid: select/grid.csv.

## Decoy-level criterion (validation): T* used for the test

**T\* is chosen on validation with the DTE bits/token criterion:** pooled bits/token of 200 wrong-key decoys (8 turns, seed 2042, same seeds at every T) under the DTE at T equals that of the 490 validation dialogs with >= 8 turns cut to 8, linear interpolation between grid points. The crossing of gpt2-large log-PPL (decoy = real) is recorded as a check only.

| Variant | T | Real bits/token | Decoy bits/token | Real log-PPL | Decoy log-PPL |
|---|---|---|---|---|---|
| A2 | 1.0 | 3.5719 | 4.3185 | 2.6974 | 3.4265 |
| A2 | 0.9 | 3.6012 | 3.3471 | 2.6974 | 2.8322 |
| A2 | 0.8 | 3.7036 | 2.7351 | 2.6974 | 2.4453 |
| A2 | 0.7 | 3.9011 | 2.2061 | 2.6974 | 2.1729 |
| A4 | 1.0 | 3.5218 | 4.3064 | 2.6974 | 3.3868 |
| A4 | 0.9 | 3.5512 | 3.3349 | 2.6974 | 2.8031 |
| A4 | 0.8 | 3.6527 | 2.6903 | 2.6974 | 2.4067 |
| A4 | 0.7 | 3.8481 | 2.1697 | 2.6974 | 2.1584 |

| Variant | T* (bits/token, used) | log-PPL crossing (check) |
|---|---|---|
| A2 | 0.9254 | 0.8652 |
| A4 | 0.9216 | 0.8733 |

Rounded for the test run: A2 T* = 0.925, A4 T* = 0.922.

Within-message and per-turn bits/token of real vs decoy at T = 1 (test, A1 and A4): diag/by_position.csv, diag/by_turn.csv.

## Test, 8 turns: T* vs T = 1

478 real test dialogs (the FED set) and 478 decoys per source. T = 1: outputs/security, decoys of outputs/fed_478. T*: outputs/temperature/security, decoys of outputs/temperature/decoys_a (seed 42, 1024-bit seed, other settings as outputs/fed_478), S4 scored at the same T*. AUC 95% CIs and the difference: 2000 bootstrap resamples, real dialogs paired across the two runs, decoys resampled independently.

### Distinguishing AUC

| Source | Attacker | T = 1 | T* | T* - (T = 1) |
|---|---|---|---|---|
| A2 | S1 | 0.741 [0.710, 0.773] | 0.674 [0.641, 0.708] | -0.067 [-0.104, -0.030] |
| A2 | S2 | 0.912 [0.895, 0.930] | 0.713 [0.679, 0.746] | -0.199 [-0.229, -0.170] |
| A2 | S4 | 0.811 [0.785, 0.838] | 0.546 [0.509, 0.580] | -0.265 [-0.316, -0.220] |
| A4 | S1 | 0.668 [0.634, 0.703] | 0.654 [0.619, 0.688] | -0.013 [-0.056, 0.027] |
| A4 | S2 | 0.889 [0.868, 0.910] | 0.695 [0.660, 0.729] | -0.194 [-0.225, -0.164] |
| A4 | S4 | 0.791 [0.763, 0.820] | 0.557 [0.521, 0.595] | -0.234 [-0.284, -0.186] |

### Key guessing (N = 100; random S@1 = 0.010, MRR = 0.052)

| Source | Attacker | S@1 T = 1 | S@1 T* | MRR T = 1 | MRR T* |
|---|---|---|---|---|---|
| A2 | S1 | 0.069 | 0.033 | 0.164 | 0.114 |
| A2 | S2 | 0.266 | 0.073 | 0.411 | 0.160 |
| A2 | S4 | 0.092 | 0.010 | 0.198 | 0.066 |
| A4 | S1 | 0.050 | 0.015 | 0.122 | 0.094 |
| A4 | S2 | 0.220 | 0.040 | 0.368 | 0.134 |
| A4 | S4 | 0.094 | 0.008 | 0.204 | 0.062 |

### S3 divergence (bits; corpus-level, against a 1000-permutation null)

| Source | T | KL(real ‖ decoy) | null 95th pct | p | KL(decoy ‖ real) | null 95th pct | p | Noise floor |
|---|---|---|---|---|---|---|---|---|
| A2 | T=1 | 0.157 | 0.141 | 0.0010 | 0.156 | 0.141 | 0.0010 | 0.160 |
| A2 | T* | 0.151 | 0.133 | 0.0010 | 0.144 | 0.134 | 0.0010 | 0.167 |
| A4 | T=1 | 0.155 | 0.143 | 0.0010 | 0.156 | 0.143 | 0.0010 | 0.162 |
| A4 | T* | 0.151 | 0.139 | 0.0010 | 0.147 | 0.139 | 0.0010 | 0.167 |

### Decoy length and level 0

Real test messages: 14.51 tokens per message.

| Source | T | Decoy tokens/message | Rejectable dialogs % |
|---|---|---|---|
| A2 | T=1 | 14.57 | 11.5 |
| A2 | T* | 13.54 | 3.8 |
| A4 | T=1 | 14.27 | 10.0 |
| A4 | T* | 13.40 | 4.4 |

## Next steps

- FED of the T* decoys (A2, A4).
- 10-turn analysis at T*.
- Decoy-level criterion for A1 and A3.
