#!/usr/bin/env bash
# Baseline B1 end to end on the GPU, one job at a time. Every stage resumes from its checkpoint if rerun; finished
# stages are skipped. Stage log: outputs/b1/run.log; per-stage output: outputs/b1/logs/<stage>.log.
#   bash scripts/run_b1.sh           # everything
#   bash scripts/run_b1.sh smoke     # up to and including the smoke test
# Stages: stub tests -> K calibration on validation (D8) -> 5-dialog smoke test at that K (outputs/b1/smoke_v2.log;
# stops unless the round trip is exact on every message) -> decoys 8 turns (478) -> decoys 10 turns (322) -> FED 8 ->
# FED 10 -> eval_b1 -> outputs/b1/summary.md
set -o pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
F="Warning|warn|symlink|Xet|Developer Mode"
mkdir -p outputs/b1/logs
log() { echo "[$(date '+%F %T')] $*" | tee -a outputs/b1/run.log; }
# stage <name> <done-file or -> <command...>: skip when the done file exists, else run with the output in its log
stage() {
  local name=$1 done=$2; shift 2
  if [ "$done" != "-" ] && [ -e "$done" ]; then log "skip $name ($done exists)"; return 0; fi
  log "start $name"
  "$@" 2>&1 | grep --line-buffered -vE "$F" >> "outputs/b1/logs/$name.log"
  local rc=${PIPESTATUS[0]}
  if [ $rc -ne 0 ]; then log "FAILED $name (exit $rc), see outputs/b1/logs/$name.log"; tail -5 "outputs/b1/logs/$name.log" | tee -a outputs/b1/run.log; exit 1; fi
  log "done $name"
}

stage tests - $PY scripts/test_b1.py
stage calibrate_k outputs/b1/k_calibration.json $PY scripts/b1_calibrate_k.py
K=$($PY -c "import json; print(json.load(open('outputs/b1/k_calibration.json'))['chosen_k'])")
log "chosen K = $K"

if grep -q "^smoke test: .* round trip exact on all" outputs/b1/smoke_v2.log 2>/dev/null; then
  log "skip smoke (outputs/b1/smoke_v2.log passed)"
else
  log "start smoke (K = $K)"
  rm -rf outputs/b1/smoke
  $PY scripts/b1_decoys.py --turns 8 --smoke 5 --k "$K" --out-root outputs/b1/k_calibration 2>&1 \
    | grep --line-buffered -vE "$F" > outputs/b1/smoke_v2.log
  if [ ${PIPESTATUS[0]} -ne 0 ] || ! grep -q "^smoke test: .* round trip exact on all" outputs/b1/smoke_v2.log; then
    log "SMOKE FAILED: round trip not exact on all messages, see outputs/b1/smoke_v2.log"; exit 1
  fi
  log "done smoke: $(grep '^smoke test:' outputs/b1/smoke_v2.log)"
fi
[ "$1" = "smoke" ] && exit 0

stage decoys_8 outputs/b1/report.json $PY scripts/b1_decoys.py --turns 8 --k "$K"
stage decoys_10 outputs/b1/t10/report.json $PY scripts/b1_decoys.py --turns 10 --k "$K"
stage fed_8 outputs/b1/fed/scores_conditional.csv $PY scripts/eval_fed.py --decoys outputs/b1/decoys.jsonl \
  outputs/b1/real_b1.jsonl --n-real 478 --turns 8 --reuse-real outputs/fed_478/progress.jsonl --out outputs/b1/fed
stage fed_10 outputs/b1/t10/fed/scores_conditional.csv $PY scripts/eval_fed.py --decoys outputs/b1/t10/decoys.jsonl \
  outputs/b1/t10/real_b1.jsonl --n-real 322 --turns 10 --reuse-real outputs/fed_t10/progress.jsonl \
  --out outputs/b1/t10/fed
stage eval outputs/b1/summary.md $PY scripts/eval_b1.py
log "all done: outputs/b1/summary.md"
