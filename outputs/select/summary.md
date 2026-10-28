# Configuration selection (validation only)

## Decision

- Adapter: `lora_base_r16_lr0.0001` (decoy rejection not significantly different (Fisher p = 0.79); lower A4 bits)
- Graph size: G = 10
- Extractor: spacy
- Seed length: 1024 bits
- k = 2

## Teacher-forced bits per message (validation)

| Adapter | A1 | A2 | A3_G10 | A3_G20 | A3_G5 | A4_G10 | A4_G20 | A4_G5 | A5 |
|---|---|---|---|---|---|---|---|---|---|
| lora_base_r16_lr0.0001 | 60.69 | 51.30 | 57.78 | 57.78 | 57.78 | 50.52 | 50.50 | 50.60 | 49.71 |
| lora_base_r16_lr0.0001_rule | 60.66 | 51.25 | 57.64 | 57.64 | 57.64 | 50.85 | 50.85 | 50.86 | 49.67 |
| lora_base_r16_lr0.0002 | 60.77 | 51.34 | 57.72 | 57.72 | 57.72 | 50.55 | 50.53 | 50.63 | 49.77 |
| lora_base_r32_lr0.0002 | 60.89 | 51.46 | 57.78 | 57.78 | 57.78 | 50.69 | 50.67 | 50.77 | 49.94 |
| lora_base_r8_lr0.0004 | 61.13 | 51.76 | 58.07 | 58.07 | 58.07 | 50.98 | 50.96 | 51.05 | 50.19 |
| lora_instruct_r16_lr0.0002 | 60.96 | 51.56 | 57.93 | 57.93 | 57.93 | 50.77 | 50.75 | 50.85 | 49.99 |

**G:** A4 bits by G (mean over spacy adapters) G5 50.78, G10 50.70, G20 50.68 -> G = 10 (default 10 unless another G is >= 0.1 bit/msg better with CI excluding 0). Paired difference vs chosen (bits/msg, 95% CI): G5 +0.06 [+0.04, +0.07], G20 -0.01 [-0.02, -0.01]

**Graph effect** (lora_base_r16_lr0.0001, bits/msg, negative = graph helps): A4-A2 -0.59 [-0.66, -0.53], A3-A1 -2.99 [-3.17, -2.80], A4-A5 +0.64 [+0.56, +0.72]

**Extractor:** rule - spacy (same recipe): A3 -0.07 [-0.17, +0.03], A4 +0.25 [+0.19, +0.30] -> spacy

**Finalists:** `lora_base_r16_lr0.0001` (A4 50.52), `lora_instruct_r16_lr0.0002` (A4 50.77)
(second - first: +0.24 [+0.18, +0.29])

## Seed length

| Adapter | Messages | Verified with DTE | Max need (bits) | Over 256 | Over 384 | Over 512 | Over 768 | Over 1024 |
|---|---|---|---|---|---|---|---|---|
| lora_base_r16_lr0.0001 | 107492 | 400 | 905 | 754 | 105 | 17 | – | – |
| lora_instruct_r16_lr0.0002 | 107492 | 400 | 857 | 678 | 92 | 14 | – | – |

Chosen: 1024 bits (need = DTE bits before the terminal token + 16).
- lora_base_r16_lr0.0001: excluded, rejected by the encoder: 3 message(s) over max_tokens=256 [('train-03882', 3, 266), ('train-05127', 1, 289), ('train-07427', 3, 266)]
- lora_instruct_r16_lr0.0002: excluded, rejected by the encoder: 3 message(s) over max_tokens=256 [('train-03882', 3, 266), ('train-05127', 1, 289), ('train-07427', 3, 266)]

## Wrong-key decoys (chosen G, extractor, seed length)

| Adapter | Variant | Dialogs | Rejectable dialogs % [95% CI] | Rejectable turns % | Truncated % | Tokens |
|---|---|---|---|---|---|---|
| lora_base_r16_lr0.0001 | A1 | 300 | 10.0 [7.1, 13.9] | 1.3 | 0.0 | 13.4 |
| lora_base_r16_lr0.0001 | A4 | 300 | 10.0 [7.1, 13.9] | 1.5 | 0.0 | 14.7 |
| lora_instruct_r16_lr0.0002 | A1 | 300 | 8.7 [6.0, 12.4] | 1.1 | 0.0 | 11.9 |
| lora_instruct_r16_lr0.0002 | A4 | 300 | 11.0 [7.9, 15.0] | 1.5 | 0.0 | 13.0 |

Fisher exact test on A4 rejectable dialogs: p = 0.79

Exact recovery at the chosen settings: lora_base_r16_lr0.0001 100.0% (cross-process {'A1': 1.0, 'A4': 1.0}), lora_instruct_r16_lr0.0002 100.0% (cross-process {'A1': 1.0, 'A4': 1.0})
