"""LoRA on CORD-19 train: scripts/train_lora.py unchanged (context dropout over A1-A5, G in {5, 10, 20}), reading
data/processed/cord19/ (src/cord19.use_cord19). Arguments are passed through to train_lora.py.

    python scripts/cord19_train.py --model Qwen/Qwen2.5-0.5B --lr 1e-4 --r 16 --out outputs/cord19/runs/lora_r16_lr0.0001
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import train_lora
from cord19 import check_disk, use_cord19

if __name__ == "__main__":
    check_disk()
    use_cord19()
    sys.argv[0] = train_lora.__file__
    train_lora.main()
