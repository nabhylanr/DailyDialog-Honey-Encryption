"""CORD-19 B2 capacity / SAAC rejection and exact recovery with the fixed MessageVocab, into outputs/b2_fix/cord19/.

    python scripts/b2fix_cord19_b2.py capacity validation   # scripts/cord19_capacity.py b2 --split validation
    python scripts/b2fix_cord19_b2.py capacity test         # ... --split test (encodable set of the sensitivity row)
    python scripts/b2fix_cord19_b2.py recovery              # scripts/cord19_dte.py --scheme B2

The existing scripts run unchanged; only their output directory (module global) is redirected. cord19_dte.py reads
seed_bits.json from its output root, so that file is copied there from outputs/cord19/.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
NEW = ROOT / "outputs" / "b2_fix" / "cord19"


def main():
    mode = sys.argv[1]
    NEW.mkdir(parents=True, exist_ok=True)
    if mode == "capacity":
        import cord19_capacity as cc
        cc.OUT = NEW / "capacity"
        sys.argv = ["cord19_capacity.py", "b2", "--split", sys.argv[2]]
        cc.main()
    else:
        import cord19_dte as cd
        if not (NEW / "seed_bits.json").exists():
            shutil.copy(ROOT / "outputs" / "cord19" / "seed_bits.json", NEW / "seed_bits.json")
        cd.OUT_DIR = NEW
        sys.argv = ["cord19_dte.py", "--scheme", "B2"]
        cd.main()


if __name__ == "__main__":
    main()
