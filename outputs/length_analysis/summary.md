# A4 - A2 by dialog length

FED: conditional score (DialoGPT-large), higher is better. Lexical measures: scripts/lexical_longrange.py.
Cells: A4 - A2, unpaired, with 95% bootstrap CI (5000 resamples).

Absolute FED scores depend on dialog length and must not be compared across lengths; only the differences between sources at the same length can.

## Conversations per source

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
| turn/relevant | +0.005 [-0.043, +0.053] | -0.027 [-0.090, +0.039] |
| turn/understandable | -0.008 [-0.028, +0.013] | -0.021 [-0.049, +0.007] |
| turn/correct | -0.007 [-0.062, +0.048] | -0.039 [-0.108, +0.032] |
| turn/fluent | -0.012 [-0.031, +0.007] | -0.019 [-0.043, +0.006] |
| dialog/coherent | -0.050 [-0.149, +0.049] | -0.086 [-0.218, +0.052] |
| dialog/error recovery | -0.118 [-0.235, +0.000] | -0.136 [-0.315, +0.039] |
| dialog/depth | -0.049 [-0.146, +0.047] | -0.064 [-0.199, +0.070] |
| dialog/diverse | -0.052 [-0.162, +0.056] | -0.058 [-0.209, +0.085] |
| lr_any | +0.044 [+0.025, +0.064] | +0.064 [+0.041, +0.087] |
| lr_share | +0.019 [+0.012, +0.026] | +0.021 [+0.012, +0.029] |
| adj | +0.029 [+0.005, +0.053] | +0.014 [-0.012, +0.040] |

## Means (A2 / A4)

| Metric | 8 turns | 10 turns |
|---|---|---|
| turn/relevant | 8.196 / 8.201 | 8.209 / 8.182 |
| turn/understandable | 1.188 / 1.180 | 1.288 / 1.268 |
| turn/correct | 8.607 / 8.600 | 8.608 / 8.570 |
| turn/fluent | 1.399 / 1.387 | 1.474 / 1.456 |
| dialog/coherent | 7.505 / 7.455 | 7.689 / 7.602 |
| dialog/error recovery | 6.470 / 6.353 | 6.735 / 6.599 |
| dialog/depth | 8.628 / 8.580 | 8.835 / 8.772 |
| dialog/diverse | 9.948 / 9.895 | 10.161 / 10.103 |
| lr_any | 0.120 / 0.164 | 0.149 / 0.213 |
| lr_share | 0.029 / 0.048 | 0.039 / 0.059 |
| adj | 0.209 / 0.238 | 0.226 / 0.240 |

![A4 - A2 by dialog length](a4_minus_a2.png)
