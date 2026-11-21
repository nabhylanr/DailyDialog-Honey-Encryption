## Regression check (2026-11-21)

| check | result |
|---|---|
| scripts/test_b1.py (log: outputs/b2_liu/regression/test_b1.log) | all B1 tests passed (exit 0, 10 s) |
| DailyDialog exact recovery, 5 test dialogs, A1–A4 (Qwen2.5-0.5B + lora_base_r16_lr0.0001, 1024-bit seed; same command as outputs/b2_ref/regression/recovery_a; outputs/b2_liu/regression/recovery_a) | 59 messages per variant, exact recovery 100.0% for A1, A2, A3, A4; overflow 0, out of support 0; cross-process identical 1.0 each (444 s) |
| .venv pip freeze vs outputs/b2_liu/env/pip_freeze_venv_before.txt | identical (123 lines) |
| .venv-stegatext pip freeze vs outputs/b2_liu/env/pip_freeze_venv_stegatext_before.txt | identical (26 lines) |
| StegaText clone (data/processed/stegatext/StegaText) | clean, HEAD 125f1b23b2ff0316320ad5aa3a7db1f029129a1d |
| git status | only untracked new paths: outputs/b2_liu/, scripts/b2liu_aes.py, b2liu_eval.py, b2liu_fed_after_kg.sh, b2liu_lanes.sh, b2liu_official.py, b2liu_prep.py, b2liu_report.py; scripts/b2ref_lanes.sh was already untracked before this run; no tracked file modified |

Command for the recovery check:

```
python scripts/eval_dte.py --model Qwen/Qwen2.5-0.5B --adapter outputs/runs/lora_base_r16_lr0.0001 --split test --n-dialogs 5 --variants A1,A2,A3,A4 --decoy-variants "" --xproc-variants A1,A2,A3,A4 --seed-bits 1024 --out outputs/b2_liu/regression/recovery_a
```
