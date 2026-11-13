Run on 2026-11-13, after all validation runs, in the project `.venv`.

| check | command | result |
|---|---|---|
| B1 unit tests | `python scripts/test_b1.py` | exit 0, "all B1 tests passed" (39 "ok" lines) |
| DailyDialog exact recovery, B2, 5 test dialogs | `python scripts/eval_dte.py --model gpt2-medium --saac-delta 0.01 --variants B2 --decoy-variants B2 --xproc-variants B2 --n-dialogs 5 --n-decoy 5 --split test --out <scratchpad>` (output outside the repository) | 48 messages, exact recovery 100.0%, recovery failures 0; fresh-process decode identical 1.0; 2 overflow and 1 out-of-support messages (dialogs fully encoded 60.0%) |
| project `.venv` unchanged | `pip freeze` before vs after (`pip_freeze_venv_before.txt`, `pip_freeze_venv_after.txt`) | identical (123 lines) |
| git status (branch main, HEAD a59079e) | `git status --porcelain --untracked-files=all` | only untracked new paths: `outputs/b2_validation/`, `scripts/b2val_coders.py`, `scripts/b2val_convert_weights.py`, `scripts/b2val_official.py`, `scripts/b2val_oldlogits.py`, `scripts/b2val_ours.py`, `scripts/b2val_report.py`; no modified tracked files; `data/processed/stegatext/` and `.venv-stegatext/` are gitignored |
| StegaText clone unmodified | `git -C data/processed/stegatext/StegaText status --porcelain` | clean, HEAD 125f1b23b2ff0316320ad5aa3a7db1f029129a1d |
