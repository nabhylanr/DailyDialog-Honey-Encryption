# Overnight runs

Stage status:

- `eval_instruct`: ok, 36 min
- `eval_base`: ok, 35 min
- `lora_instruct_r16_lr0.0002`: ok, 56 min
- `eval_lora_instruct_r16_lr0.0002`: ok, 31 min
- `lora_base_r16_lr0.0002`: ok, 54 min
- `eval_lora_base_r16_lr0.0002`: ok, 31 min
- `lora_base_r16_lr0.0001`: ok, 56 min
- `eval_lora_base_r16_lr0.0001`: ok, 31 min
- `lora_base_r32_lr0.0002`: ok, 52 min
- `eval_lora_base_r32_lr0.0002`: ok, 30 min
- `lora_base_r8_lr0.0004`: ok, 39 min
- `eval_lora_base_r8_lr0.0004`: ok, 30 min

## LoRA training (validation, teacher forcing)

| Run | Untuned bits/msg | Best bits/msg | Steps | Min |
|---|---|---|---|---|
| lora_base_r16_lr0.0001 | 58.31 | 52.47 | 4766 | 55 |
| lora_base_r16_lr0.0002 | 58.31 | 52.48 | 4766 | 53 |
| lora_base_r32_lr0.0002 | 58.31 | 52.52 | 4766 | 51 |
| lora_base_r8_lr0.0004 | 58.31 | 52.86 | 4766 | 38 |
| lora_instruct_r16_lr0.0002 | 60.97 | 52.67 | 4766 | 55 |

## DTE eval (A4 unless noted; decoy columns for A1 / A4)

| Run | Recovery % | Xproc | Bits/msg A4 | Fit 256 msg % | Fit 256 dialog % | Fit 384 dialog % | Decoy truncated % | Decoy rejectable % | Decoy dialog rejectable % | Decoy tokens | Min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| eval_base | 100.00 | 1.00 | 55.9 | 99.06 | 93.3 | 100.0 | 10.8 / 6.8 | 16.0 / 14.2 | 82.0 / 46.0 | 22.7 / 20.6 | 35 |
| eval_instruct | 100.00 | 1.00 | 58.0 | 99.06 | 93.3 | 100.0 | 14.2 / 9.0 | 18.5 / 12.5 | 86.0 / 48.0 | 28.3 / 24.0 | 36 |
| eval_lora_base_r16_lr0.0001 | 100.00 | 1.00 | 51.6 | 99.06 | 93.3 | 100.0 | 1.0 / 2.2 | 2.0 / 3.2 | 16.0 / 20.0 | 13.1 / 14.7 | 31 |
| eval_lora_base_r16_lr0.0002 | 100.00 | 1.00 | 51.7 | 99.06 | 93.3 | 100.0 | 1.2 / 0.0 | 2.2 / 2.0 | 18.0 / 16.0 | 12.3 / 12.7 | 31 |
| eval_lora_base_r32_lr0.0002 | 100.00 | 1.00 | 51.9 | 99.06 | 93.3 | 100.0 | 0.5 / 0.5 | 1.2 / 2.0 | 10.0 / 14.0 | 11.2 / 11.8 | 30 |
| eval_lora_base_r8_lr0.0004 | 100.00 | 1.00 | 52.0 | 99.06 | 93.3 | 100.0 | 0.8 / 1.2 | 1.0 / 2.0 | 8.0 / 16.0 | 11.5 / 12.4 | 30 |
| eval_lora_instruct_r16_lr0.0002 | 100.00 | 1.00 | 51.9 | 99.06 | 93.3 | 100.0 | 0.8 / 0.2 | 2.0 / 0.5 | 14.0 / 4.0 | 12.0 / 13.4 | 31 |

Rejectable = truncated, non-canonical tokenization, non-normalized, or empty (model-free attacker check).
Dialog rejectable = at least one rejectable turn among the decoy turns.
