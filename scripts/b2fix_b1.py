"""outputs/b1/summary.md recomputed (scripts/eval_b1.py, unchanged) with the new B2 comparison rows.

    python scripts/b2fix_b1.py      # -> outputs/b2_fix/b1/summary.md

eval_b1.py writes into its --root, so it runs on a copy of outputs/b1 (smoke-test folders left out) in
outputs/b2_fix/b1. Only the B2 comparison sources are redirected (module globals):
- COMPARE_SECURITY: B2 scores/kg from outputs/b2_fix/security (was outputs/security at 8 turns and
  outputs/temperature/t10/security at 10 turns; both hold B2 at T = 1); A1-A4 unchanged;
- COMPARE_DECOYS: B2 decoys (S3, level 0) from outputs/b2_fix/decoys/{dd8,dd10};
- fed_compare: A1-A4 from the original COMPARE_FED reports, B2 from outputs/b2_fix/fed{8,10}/report.json;
- COMPARE_LEX: outputs/temperature/length_analysis/lexical.csv with its B2 rows replaced by those of
  outputs/b2_fix/lexical/lexical.csv (written to outputs/b2_fix/b1/compare_lexical.csv).
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

import eval_b1 as eb  # noqa: E402

NEW = ROOT / "outputs" / "b2_fix" / "b1"
SKIP = {"smoke", "smoke_v1", "smoke_v1.log", "smoke_v2.log"}
_fed_compare = eb.fed_compare
NEW_FED = {8: ROOT / "outputs/b2_fix/fed8/report.json", 10: ROOT / "outputs/b2_fix/fed10/report.json"}


def fed_compare(t):
    out = _fed_compare(t)
    out.pop("B2", None)
    out["B2"] = json.loads(NEW_FED[t].read_text(encoding="utf-8"))["scores"]["conditional"]["B2"]
    return {s: out[s] for s in eb.COMPARE_SOURCES if s in out}


def main():
    if not NEW.exists():
        shutil.copytree(ROOT / "outputs" / "b1", NEW, ignore=lambda d, names: [n for n in names if n in SKIP])
        (NEW / "summary.md").unlink()  # rewritten below; the original stays in outputs/b1
    lex = pd.read_csv(ROOT / eb.COMPARE_LEX)
    new = pd.read_csv(ROOT / "outputs/b2_fix/lexical/lexical.csv")
    merged = pd.concat([lex[lex["source"] != "B2"], new[new["source"] == "B2"]], ignore_index=True)
    merged.to_csv(NEW / "compare_lexical.csv", index=False)
    eb.COMPARE_LEX = str((NEW / "compare_lexical.csv").relative_to(ROOT))
    eb.COMPARE_SECURITY = {
        8: [("outputs/temperature/security", ["A2", "A4"]), ("outputs/temperature/security_a1a3", ["A1", "A3"]),
            ("outputs/b2_fix/security", ["B2"])],
        10: [("outputs/b2_fix/security", ["B2"]), ("outputs/temperature/t10/security", ["A1", "A2", "A3", "A4"])],
    }
    eb.COMPARE_DECOYS[8]["B2"] = "outputs/b2_fix/decoys/dd8/decoys.jsonl"
    eb.COMPARE_DECOYS[10]["B2"] = "outputs/b2_fix/decoys/dd10/decoys.jsonl"
    eb.fed_compare = fed_compare
    sys.argv = ["eval_b1.py", "--root", str(NEW.relative_to(ROOT))]
    eb.main()


if __name__ == "__main__":
    main()
