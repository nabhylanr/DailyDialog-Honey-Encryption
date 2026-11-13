"""Part B, "Liu-faithful seed length" run, official side (Python 3.8, run in .venv-stegatext).

encode_saac (bits -> text, unmodified, same settings as scripts/b2val_official.py) on the L-bit seeds of
outputs/b2_validation/b3/seeds.jsonl, until all L bits are consumed (official rule, max 256 steps).
Output: outputs/b2_validation/b3/official_decode.jsonl (resumable). One warm-up decode runs first (see A.0).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import b2val_official as bo  # noqa: E402  (imports saac/utils from the clone, disables TF32)

B3 = ROOT / "outputs" / "b2_validation" / "b3"


def main():
    enc, model, device = bo.get_model(model_name=str(bo.MODEL), device_id="0")
    ctx = bo.encode_context("", enc)
    seeds = [json.loads(l) for l in (B3 / "seeds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    path = B3 / "official_decode.jsonl"
    done = bo.done_ids(path)
    bo.stego(model, enc, device, [0] * 128, ctx)  # warm-up
    t0 = time.time()
    with open(path, "a", encoding="utf-8") as f:
        for j, s in enumerate(seeds):
            if s["id"] in done:
                continue
            r = bo.stego(model, enc, device, [int(c) for c in s["bits"]], ctx)
            f.write(json.dumps({"id": s["id"], **r}) + "\n")
            f.flush()
            if j % 100 == 0:
                print("official b3 %d/%d %.1f min" % (j, len(seeds), (time.time() - t0) / 60), flush=True)
    print("done official b3 in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
