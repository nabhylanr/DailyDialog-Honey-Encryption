#!/usr/bin/env bash
# Every B2 evaluation on the new decoys (after scripts/b2fix_decoys.sh dd and cord19), into outputs/b2_fix/ only.
# Usage: bash scripts/b2fix_eval.sh dd | cord19cap | cord19 | final
#   dd     : merge + special-token check, FED 8/10 (real side reused), DailyDialog security, lexical
#   cord19cap : CORD-19 B2 capacity (validation, test) and recovery; cord19 : the CORD-19 evaluation
#   final  : B1 summary rows, then outputs/b2_fix/summary.md
set -o pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
F="Warning|warn|symlink|Xet|Developer Mode"
O=outputs/b2_fix
mkdir -p $O/logs
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/logs/eval_$LANE.log; }
run() {  # run <name> <command...>
  local name=$1; shift
  log "start $name"
  "$@" 2>&1 | grep --line-buffered -vE "$F" >> $O/logs/$name.log || { log "FAILED $name (see $O/logs/$name.log)"; exit 1; }
  log "done $name"
}
LANE=$1
if [ "$LANE" = dd ]; then
  run merge $PY scripts/b2fix_merge.py merge
  run special $PY scripts/b2fix_merge.py check
  run fed8 $PY scripts/eval_fed.py --decoys $O/decoys/dd8/decoys.jsonl --n-real 478 --turns 8 \
    --reuse-real outputs/fed_478/progress.jsonl --out $O/fed8
  run fed10 $PY scripts/eval_fed.py --decoys $O/decoys/dd10/decoys.jsonl --n-real 322 --turns 10 \
    --reuse-real outputs/fed_t10/progress.jsonl --out $O/fed10
  run security $PY scripts/b2fix_security.py
  # lexical_longrange.py as for outputs/length_analysis (A1-A4 from the original files, B2 new; real = the FED runs)
  run lexical $PY scripts/lexical_longrange.py \
    --runs 8 $O/fed8 ../../fed_478/decoys_a.jsonl ../decoys/dd8/decoys.jsonl \
    --runs 10 $O/fed10 ../../fed_t10/decoys_a/decoys.jsonl ../decoys/dd10/decoys.jsonl --out $O/lexical
elif [ "$LANE" = cord19cap ]; then  # independent of the new decoys
  run c19_capacity_val $PY scripts/b2fix_cord19_b2.py capacity validation
  run c19_capacity_test $PY scripts/b2fix_cord19_b2.py capacity test
  run c19_recovery $PY scripts/b2fix_cord19_b2.py recovery
elif [ "$LANE" = cord19 ]; then
  run c19_eval $PY scripts/b2fix_cord19_eval.py
else
  run b1 $PY scripts/b2fix_b1.py
  run report $PY scripts/b2fix_report.py
fi
log "lane $LANE done"
