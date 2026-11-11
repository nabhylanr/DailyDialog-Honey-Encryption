@echo off
rem B1 up to the smoke test (stub tests, K calibration on validation, 5-dialog smoke at that K). Log: outputs\b1\run.log,
rem smoke output: outputs\b1\smoke_v2.log. Wraps scripts/run_b1.sh (Git Bash).
cd /d "%~dp0"
bash scripts/run_b1.sh smoke
pause
