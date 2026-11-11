@echo off
rem B1 end to end: stub tests, K calibration, smoke, decoys 8 + 10 turns, FED, evaluation -> outputs\b1\summary.md.
rem Resumes from the checkpoints if rerun. Log: outputs\b1\run.log, per stage outputs\b1\logs\. Wraps scripts/run_b1.sh.
cd /d "%~dp0"
bash scripts/run_b1.sh
pause
