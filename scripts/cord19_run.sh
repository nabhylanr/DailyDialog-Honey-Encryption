#!/usr/bin/env bash
# CORD-19 (COVID-19 subset) end to end on the GPU, one job at a time (docs/cord19_assumptions.md). Every stage is
# skipped when its done file exists, so a rerun resumes. Stage log: outputs/cord19/run.log; per-stage output:
# outputs/cord19/logs/<stage>.log. Every stage first checks that at least 5 GB of disk are free.
#   bash scripts/cord19_run.sh tstar   # LoRA -> T* decoys (100 per T) -> T* -> capacity at T* -> seed length
# Data preparation (scripts/cord19_prepare.py) and the B2 capacity check (cord19_capacity.py b2) run before this.
set -o pipefail
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
[ -x "$PY" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
F="Warning|warn|symlink|Xet|Developer Mode"
O=outputs/cord19
ADAPTER=$O/runs/lora_r16_lr0.0001
mkdir -p $O/logs
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/run.log; }
disk() {
  local free
  free=$($PY -c "import shutil; print(int(shutil.disk_usage('.').free / 2**30))")
  if [ "$free" -lt 5 ]; then log "STOP: only $free GB free (< 5 GB)"; exit 1; fi
}
# stage <name> <done-file or -> <command...>: skip when the done file exists, else run with the output in its log
stage() {
  local name=$1 done=$2; shift 2
  if [ "$done" != "-" ] && [ -e "$done" ]; then log "skip $name ($done exists)"; return 0; fi
  disk
  log "start $name"
  "$@" 2>&1 | grep --line-buffered -vE "$F" >> "$O/logs/$name.log"
  local rc=${PIPESTATUS[0]}
  if [ $rc -ne 0 ]; then log "FAILED $name (exit $rc), see $O/logs/$name.log"; tail -n 5 "$O/logs/$name.log" | tee -a $O/run.log; exit 1; fi
  log "done $name"
}

stage train $ADAPTER/metrics.json $PY scripts/cord19_train.py --model Qwen/Qwen2.5-0.5B --lr 1e-4 --r 16 --out $ADAPTER

for T in 1.0 0.9 0.8 0.7; do
  D=$O/tsel/t$($PY -c "print(f'{round($T * 100):03d}')")
  stage tsel_$(basename $D) $D/report.json $PY scripts/eval_dte.py --decoys-only --model Qwen/Qwen2.5-0.5B \
    --adapter $ADAPTER --seed-bits 1024 --decoy-variants A1,A2,A4 --n-decoy 100 --seed 2042 --temperature $T --out $D
done
stage tsel_select $O/tsel/tstar.json $PY scripts/cord19_temperature.py --dir $O/tsel --adapter $ADAPTER
TSTAR=$($PY -c "
import json, sys
t = json.load(open('$O/tsel/tstar.json'))['bits_per_token']
if any(v is None for v in t.values()): sys.exit('T* not bracketed by the grid: %s' % t)
print(','.join(f'{k}={v!r}' for k, v in t.items()))") || { log "STOP: T* not bracketed, see $O/tsel/tstar.json"; exit 1; }
log "T* = $TSTAR"
stage capacity_final $O/capacity/final.json $PY scripts/cord19_capacity.py final --adapter $ADAPTER --tstar "$TSTAR"
$PY -c "
import json
b2 = json.load(open('$O/capacity/b2.json'))['smallest_fitting_seed']
a = json.load(open('$O/capacity/final.json'))['smallest_fitting_seed']
if b2 is None or a is None: raise SystemExit('no seed length in (1024, 1536, 2048) fits every validation message')
json.dump({'seed_bits': max(b2, a), 'b2': b2, 'a1_a2_a4_at_tstar': a, 'tstar': '$TSTAR'}, open('$O/seed_bits.json', 'w'), indent=2)
print(open('$O/seed_bits.json').read())" | tee -a $O/run.log || { log "STOP: seed length"; exit 1; }
[ "$1" = "tstar" ] && { log "stopped after T* and the seed length (tstar mode)"; exit 0; }

SB=$($PY -c "import json; print(json.load(open('$O/seed_bits.json'))['seed_bits'])")
t_of() { $PY -c "print(dict(x.split('=') for x in '$TSTAR'.split(','))['$1'])"; }

# B2 SAAC rejection rate on test (all 3,824 messages), then exact recovery per scheme (cord19_dte.py exits non-zero
# and writes no report.json unless recovery is exact)
stage b2_test $O/capacity/b2_test.json $PY scripts/cord19_capacity.py b2 --split test
for S in A1 A2 A4 B2; do
  stage recovery_$S $O/recovery/$S/report.json $PY scripts/cord19_dte.py --scheme $S
done

# Wrong-key decoys: sequence setting 478 x 8 (seed 42), single-message setting 1,000 x 1 (seed 43)
for V in A1 A2 A4; do
  stage decoys_$V $O/decoys/$V/report.json $PY scripts/eval_dte.py --decoys-only --model Qwen/Qwen2.5-0.5B \
    --adapter $ADAPTER --seed-bits $SB --decoy-variants $V --n-decoy 478 --seed 42 --temperature "$(t_of $V)" --out $O/decoys/$V
done
stage decoys_B2 $O/decoys/B2/report.json $PY scripts/eval_dte.py --decoys-only --model gpt2-medium --saac-delta 0.01 \
  --seed-bits $SB --decoy-variants B2 --n-decoy 478 --seed 42 --out $O/decoys/B2
stage decoys_single_A1 $O/decoys_single/A1/report.json $PY scripts/eval_dte.py --decoys-only --model Qwen/Qwen2.5-0.5B \
  --adapter $ADAPTER --seed-bits $SB --decoy-variants A1 --n-decoy 1000 --decoy-turns 1 --seed 43 \
  --temperature "$(t_of A1)" --out $O/decoys_single/A1
stage decoys_single_B2 $O/decoys_single/B2/report.json $PY scripts/eval_dte.py --decoys-only --model gpt2-medium \
  --saac-delta 0.01 --seed-bits $SB --decoy-variants B2 --n-decoy 1000 --decoy-turns 1 --seed 43 --out $O/decoys_single/B2

# Part 1 and Part 2, then outputs/cord19/summary.md
stage eval $O/summary.md $PY scripts/cord19_eval.py
log "all done: $O/summary.md"
