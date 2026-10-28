"""Extend the FED run in outputs/fed_final from 300 to 478 conversations per source without rescoring.

The 178 extra decoys per variant come from a second eval_dte.py run with another --seed (decoys_*_extra), because
eval_dte.py draws all variants' seeds from one RNG and rerunning with --n-decoy 478 would change decoys A2-A4 under the
same dialog numbers. Their "dialog" field is shifted by 300 so they follow the old ones. The old checkpoint is copied
with its settings line rewritten for the new run, so eval_fed.py only scores what is missing.

Run from the repo root, then:
    python scripts/eval_fed.py --decoys outputs/fed_478/decoys_a.jsonl outputs/fed_478/decoys_b2.jsonl --n-real 478 --out outputs/fed_478
"""
import json
import sys
from pathlib import Path

OLD, NEW = Path("outputs/fed_final"), Path("outputs/fed_478")
N_OLD, N_REAL = 300, 478
PARTS = [("decoys_a", "decoys_a_extra"), ("decoys_b2", "decoys_b2_extra")]  # same order as --decoys


def main():
    NEW.mkdir(parents=True, exist_ok=True)
    merged = []
    for old, extra in PARTS:
        rows = [json.loads(l) for l in (OLD / old / "decoys.jsonl").read_text(encoding="utf-8").splitlines()]
        more = [json.loads(l) for l in (OLD / extra / "decoys.jsonl").read_text(encoding="utf-8").splitlines()]
        if any(int(r["dialog"]) >= N_OLD for r in rows):
            sys.exit(f"{old}: dialog numbers must be below {N_OLD}")
        for r in more:
            r["dialog"] = int(r["dialog"]) + N_OLD
        path = NEW / f"{old}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows + more), encoding="utf-8")
        merged.append(path)
        print(f"{path}: {len(rows)} + {len(more)} decoys")

    lines = (OLD / "progress.jsonl").read_text(encoding="utf-8").splitlines()
    settings = json.loads(lines[0])["settings"]
    settings |= {"n_real": N_REAL, "decoys": [str(p.resolve()) for p in merged]}
    out = NEW / "progress.jsonl"
    if out.exists():
        sys.exit(f"{out} exists; it may hold newer scores, remove it yourself to rebuild")
    out.write_text(json.dumps({"settings": settings}) + "\n" + "".join(l + "\n" for l in lines[1:] if l.strip()),
                   encoding="utf-8")
    print(f"{out}: {len(lines) - 1} scored conversations copied")


if __name__ == "__main__":
    main()
