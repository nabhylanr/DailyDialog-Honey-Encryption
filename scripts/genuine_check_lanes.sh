#!/usr/bin/env bash
# Genuine-side model-free check, three GPU lanes (each its own subfolder of outputs/genuine_check/, own log and runtime).
# Usage: bash scripts/genuine_check_lanes.sh dd | c19a | c19b
#   dd   : B1 (CPU), DailyDialog A1, A2, A3, A4, B2 (8 and 10 turns)
#   c19a : CORD-19 A1 (sequence + single), A2 (sequence)
#   c19b : CORD-19 A4 (sequence), B2 (sequence + single)
# A failing job stops its lane (no retry).
set -o pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8
F="Warning|warn|symlink|Xet|Developer Mode"
LANE=$1
O=outputs/genuine_check/$LANE
mkdir -p $O/logs
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/logs/lane.log; }
run() {  # run <name> <command...>
  local name=$1; shift
  log "start $name"
  local t=$(date +%s)
  "$@" 2>&1 | grep --line-buffered -vE "$F" >> $O/logs/$name.log || { log "FAILED $name after $(( ($(date +%s) - t) / 60 )) min (see $O/logs/$name.log); lane stopped"; exit 1; }
  log "done $name in $(( ($(date +%s) - t) / 60 )) min"
}
G="scripts/genuine_check_run.py --lane $LANE"
log "lane $LANE start"
if [ "$LANE" = dd ]; then
  run dd_B1 $PY scripts/genuine_check_b1.py --lane dd
  for s in A1 A2 A3 A4 B2; do run dd_$s $PY $G --dataset dd --scheme $s; done
elif [ "$LANE" = c19a ]; then
  for s in A1 A2; do run cord19_$s $PY $G --dataset cord19 --scheme $s; done
elif [ "$LANE" = c19b ]; then
  for s in A4 B2; do run cord19_$s $PY $G --dataset cord19 --scheme $s; done
else
  echo "unknown lane $LANE"; exit 2
fi
log "lane $LANE done"
