# B1: lr_any check

lr_any (lexical_longrange.py): share of turns i ≥ 4 with a content word absent from turns i−1 and i−2 but present in some turn ≤ i−3. real / A4 (T*) / B2: outputs/temperature/length_analysis/lexical.csv; B1_real / B1: outputs/b1[/t10]/lexical.csv. Cells: mean [95% bootstrap CI]; differences unpaired, 5000 resamples.

| Turns | n | real | A4 | B2 | B1_real | B1 | A4 − real | B1 − B1_real |
|---|---|---|---|---|---|---|---|---|
| 8 | 478 | 0.262 [0.244, 0.281] | 0.204 [0.187, 0.220] | 0.194 [0.178, 0.211] | 0.262 [0.244, 0.281] | 0.475 [0.454, 0.496] | -0.058 [-0.082, -0.033] | +0.213 [+0.185, +0.240] |
| 10 | 322 | 0.312 [0.292, 0.333] | 0.238 [0.219, 0.257] | 0.226 [0.208, 0.246] | 0.312 [0.292, 0.333] | 0.507 [0.484, 0.530] | -0.075 [-0.102, -0.047] | +0.195 [+0.164, +0.226] |

**Does A4 exceed original real?**

- 8 turns: A4 is below original real (A4 − real = -0.058 [-0.082, -0.033]).
- 10 turns: A4 is below original real (A4 − real = -0.075 [-0.102, -0.047]).

B1's lr_any is not comparable to the other schemes: wrong-key decoys keep the same keyword set across the whole conversation (one context ID per conversation, A3), so the keywords recur turn to turn by construction and inflate lr_any above its own real dialog (B1_real), which equals original real here.
