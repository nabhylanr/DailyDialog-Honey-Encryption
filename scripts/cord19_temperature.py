"""T* for A1, A2, A4 on CORD-19 validation with the criterion of scripts/temperature_decoy.py select: T where pooled
decoy bits/token = pooled real bits/token under the DTE at the same T, linear between grid points T in {1.0, 0.9, 0.8,
0.7}. Real side: the 466 validation abstracts (8 sentences). Decoys: 100 per variant and T (seed 2042, 1024-bit seeds),
made beforehand by cord19_run.sh with eval_dte.py --decoys-only into <dir>/tNNN.

temperature_decoy.select runs unchanged; its adapter and data directory are pointed at the CORD-19 ones.

    python scripts/cord19_temperature.py --dir outputs/cord19/tsel
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import temperature_decoy
from cord19 import check_disk, use_cord19


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="outputs/cord19/tsel")
    p.add_argument("--adapter", default="outputs/cord19/runs/lora_r16_lr0.0001")
    p.add_argument("--variants", default="A1,A2,A4")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    check_disk()
    use_cord19()
    temperature_decoy.ADAPTER = a.adapter
    t0 = time.perf_counter()
    temperature_decoy.select(a)
    print(f"done in {(time.perf_counter() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
