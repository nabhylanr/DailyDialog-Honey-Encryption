# A4 - A2 by dialog length at T*

FED: conditional score (DialoGPT-large), higher is better. Lexical measures: scripts/lexical_longrange.py.
Cells: A4 - A2, unpaired, with 95% bootstrap CI (5000 resamples).

Absolute FED scores depend on dialog length and must not be compared across lengths; only the differences between sources at the same length can.

FED runs: 8 turns outputs/temperature/fed, 10 turns outputs/temperature/t10/fed. AUC rows: A4 - A2 of the out-of-fold distinguishing AUC (decoy vs real), from 8 turns outputs/temperature/scheme_diffs.csv, 10 turns outputs/temperature/t10/scheme_diffs.csv (2000 bootstrap draws, real dialogs paired, decoys resampled separately).

## Conversations per source

| Turns | real | A1 | A2 | A3 | A4 | B2 |
|---|---|---|---|---|---|---|
| 8 | 478 | 478 | 478 | 478 | 478 | 478 |
| 10 | 322 | 322 | 322 | 322 | 322 | 322 |

Lexical dialogs per source:

| Turns | real | A1 | A2 | A3 | A4 | B2 |
|---|---|---|---|---|---|---|
| 8 | 478 | 478 | 478 | 478 | 478 | 478 |
| 10 | 322 | 322 | 322 | 322 | 322 | 322 |

FED contexts cut to fit 1024 tokens (%):

| Turns | real | A1 | A2 | A3 | A4 | B2 |
|---|---|---|---|---|---|---|
| 8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 |
| 10 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 |

## A4 - A2

| Metric | 8 turns | 10 turns |
|---|---|---|
| turn/relevant | -0.016 [-0.062, +0.033] | +0.031 [-0.027, +0.091] |
| turn/understandable | -0.000 [-0.021, +0.020] | +0.006 [-0.021, +0.034] |
| turn/correct | -0.015 [-0.070, +0.041] | +0.026 [-0.041, +0.095] |
| turn/fluent | -0.000 [-0.020, +0.019] | +0.003 [-0.020, +0.026] |
| dialog/coherent | +0.074 [-0.030, +0.177] | +0.171 [+0.030, +0.306] |
| dialog/error recovery | +0.068 [-0.058, +0.191] | +0.195 [+0.008, +0.375] |
| dialog/depth | +0.048 [-0.058, +0.149] | +0.162 [+0.025, +0.301] |
| dialog/diverse | +0.058 [-0.050, +0.171] | +0.164 [+0.018, +0.309] |
| lr_any | +0.062 [+0.039, +0.083] | +0.056 [+0.032, +0.081] |
| lr_share | +0.020 [+0.012, +0.029] | +0.019 [+0.011, +0.028] |
| adj | +0.026 [+0.001, +0.051] | +0.019 [-0.008, +0.047] |
| AUC S1 | -0.019 [-0.055, +0.017] | -0.094 [-0.140, -0.046] |
| AUC S2 | -0.018 [-0.047, +0.016] | -0.013 [-0.049, +0.022] |
| AUC S4 | +0.012 [-0.024, +0.045] | -0.042 [-0.093, +0.006] |

## Means (A2 / A4)

| Metric | 8 turns | 10 turns |
|---|---|---|
| turn/relevant | 8.221 / 8.205 | 8.161 / 8.192 |
| turn/understandable | 1.197 / 1.196 | 1.270 / 1.276 |
| turn/correct | 8.634 / 8.619 | 8.567 / 8.594 |
| turn/fluent | 1.401 / 1.401 | 1.455 / 1.458 |
| dialog/coherent | 7.509 / 7.583 | 7.438 / 7.609 |
| dialog/error recovery | 6.399 / 6.466 | 6.348 / 6.542 |
| dialog/depth | 8.618 / 8.667 | 8.600 / 8.762 |
| dialog/diverse | 9.918 / 9.976 | 9.929 / 10.093 |
| lr_any | 0.143 / 0.204 | 0.181 / 0.238 |
| lr_share | 0.040 / 0.061 | 0.051 / 0.070 |
| adj | 0.228 / 0.254 | 0.246 / 0.265 |

![A4 - A2 by dialog length](a4_minus_a2.png)
