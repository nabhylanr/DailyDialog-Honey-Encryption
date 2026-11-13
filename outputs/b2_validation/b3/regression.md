Run on 2026-11-13 after the runs of this section, in the project `.venv`.

| check | command | result |
|---|---|---|
| B1 unit tests | `python scripts/test_b1.py` | exit 0, "all B1 tests passed" (39 "ok" lines) |
| DailyDialog exact recovery, B2, 5 test dialogs | `python scripts/eval_dte.py --model gpt2-medium --saac-delta 0.01 --variants B2 --decoy-variants B2 --xproc-variants B2 --n-dialogs 5 --n-decoy 5 --split test --out <scratchpad>` (output outside the repository) | 48 messages, exact recovery 100.0%, recovery failures 0; fresh-process decode identical 1.0; 2 overflow and 1 out-of-support messages (dialogs fully encoded 60.0%) |
| project `.venv` unchanged | `pip freeze` vs `pip_freeze_venv_before.txt` (`b3/pip_freeze_venv_after.txt`) | identical |
| git status (branch main, HEAD 103702f), before appending this section | `git status --porcelain --untracked-files=all`, `git diff --stat` | untracked: `outputs/b2_validation/b3/` and `scripts/b2val_b3_official.py`, `scripts/b2val_b3_ours.py`, `scripts/b2val_b3_report.py`; no tracked file modified. Appending this section then modifies `outputs/b2_validation/summary.md` (append only) |
| StegaText clone unmodified | `git -C data/processed/stegatext/StegaText status --porcelain` | clean |
