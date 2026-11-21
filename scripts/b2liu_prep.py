"""B2-Liu inputs (project .venv), into <root>/inputs/ (default outputs/b2_liu).

    python scripts/b2liu_prep.py [--root outputs/b2_liu/_smoke --limit 5]

- genuine.jsonl : the 478 DailyDialog test dialogues of the 8-turn setting (outputs/fed_478 real order, as
                  genuine_check_run.load_genuine("dd")), first 10 turns, normalized text as in dialogs_test.jsonl.
- order.json    : dd8 = those 478 ids in FED order; dd10 = the 322 ids of outputs/fed_t10 in FED order.
- kg.json       : key-guessing subset, random.Random(42).sample(dd10 ids, 100); per dialogue the 98 extra wrong keys
                  j = 2..99, each with its own bit-stream seed b1.dialog_seed(42, id, "b2liu-wrong-key-<j>")
                  (candidate 0 = correct key, 1 = the item-2 decoy).
- passwords.json: per dialogue password (16 chars) and salt (16 bytes) from random.Random(b1.dialog_seed(42, id,
                  "password")), exactly as scripts/b1_decoys.run_dialog draws them; nonce stream seed
                  b1.dialog_seed(42, id, "b2liu-nonce").
"""
import argparse
import json
import random
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import pandas as pd  # noqa: E402

from b1 import dialog_seed  # noqa: E402
import genuine_check_run as gc  # noqa: E402

SEED = 42
N_KG = 100
N_KEYS = 100


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/b2_liu")
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N dialogues of each order")
    a = p.parse_args()
    out = ROOT / a.root / "inputs"
    out.mkdir(parents=True, exist_ok=True)
    dialogs, _ = gc.load_genuine("dd")
    d10 = pd.read_csv(ROOT / "outputs/fed_t10/scores_conditional.csv", dtype={"dialog": str})
    d10 = d10.loc[d10["source"] == "real", "dialog"].tolist()
    by_id = dict(dialogs)
    assert len(dialogs) == 478 and len(d10) == 322 and set(d10) <= set(by_id)
    assert all(len(by_id[i]) >= 10 for i in d10)
    kg = random.Random(SEED).sample(d10, N_KG)
    order = {"dd8": [i for i, _ in dialogs], "dd10": d10}
    if a.limit:
        order = {"dd8": order["dd8"][:a.limit], "dd10": order["dd10"][:a.limit]}
        kg = order["dd10"][:2]
    need = list(dict.fromkeys(order["dd8"] + order["dd10"]))
    with open(out / "genuine.jsonl", "w", encoding="utf-8") as f:
        for i in need:
            f.write(json.dumps({"id": i, "utterances": by_id[i][:10]}, ensure_ascii=False) + "\n")
    (out / "order.json").write_text(json.dumps(order), encoding="utf-8")
    keys = {i: {str(j): dialog_seed(SEED, i, f"b2liu-wrong-key-{j}") for j in range(2, N_KEYS)} for i in kg}
    (out / "kg.json").write_text(json.dumps({"ids": kg, "keys": keys}), encoding="utf-8")
    pw = {}
    for i in need:
        prng = random.Random(dialog_seed(SEED, i, "password"))
        password = "".join(prng.choice(string.ascii_letters + string.digits) for _ in range(16))
        pw[i] = {"password": password, "salt": prng.randbytes(16).hex(), "nonce_seed": dialog_seed(SEED, i, "b2liu-nonce")}
    (out / "passwords.json").write_text(json.dumps(pw), encoding="utf-8")
    print(json.dumps({"genuine": len(need), "dd8": len(order["dd8"]), "dd10": len(order["dd10"]), "kg": len(kg)}))


if __name__ == "__main__":
    main()
