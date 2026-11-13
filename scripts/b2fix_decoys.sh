#!/usr/bin/env bash
# B2 decoys with the fixed MessageVocab (special tokens excluded), same seeds and settings as the original runs
# (their report.json configs), into outputs/b2_fix/ only. Usage: bash scripts/b2fix_decoys.sh dd|cord19
set -o pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
F="Warning|warn|symlink|Xet"
O=outputs/b2_fix
mkdir -p $O/logs
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/logs/decoys_$1.log; }
B2="--model gpt2-medium --saac-delta 0.01 --saac-topk 50 --seed-bits 1024 --decoy-variants B2"
run() {  # run <lane> <name> <args...>
  local lane=$1 name=$2; shift 2
  log $lane "start $name"
  $PY scripts/eval_dte.py "$@" 2>&1 | grep --line-buffered -vE "$F" >> $O/logs/$name.log || { log $lane "FAILED $name"; exit 1; }
  log $lane "done $name"
}
if [ "$1" = dd ]; then
  # 8 turns: outputs/fed_final/decoys_b2 (300, seed 42) + decoys_b2_extra (178, seed 1042), merged as outputs/fed_478
  run dd dd8_main --decoys-only $B2 --n-decoy 300 --seed 42 --decoy-turns 8 --out $O/decoys/dd8_main
  run dd dd8_extra --decoys-only $B2 --n-decoy 178 --seed 1042 --decoy-turns 8 --out $O/decoys/dd8_extra
  run dd dd10 --decoys-only $B2 --n-decoy 322 --seed 42 --decoy-turns 10 --out $O/decoys/dd10
  # exact recovery, SAAC support and capacity: the outputs/runs/eval_b2_saac command (validation, 30 dialogs, 256 bits)
  run dd eval_b2_saac --model gpt2-medium --saac-delta 0.01 --variants B2 --decoy-variants B2 --xproc-variants B2 \
    --out $O/runs/eval_b2_saac
else
  # outputs/cord19/decoys/B2 (478 x 8, seed 42) and decoys_single/B2 (1000 x 1, seed 43); seed length 1024
  run cord19 cord19_seq --decoys-only $B2 --n-decoy 478 --seed 42 --decoy-turns 8 --out $O/decoys/cord19_seq/B2
  run cord19 cord19_single --decoys-only $B2 --n-decoy 1000 --seed 43 --decoy-turns 1 --out $O/decoys/cord19_single/B2
fi
log $1 "all done"
