## Scheduling note: FED pause (2026-11-20)

- 18:01: lane f8 (FED 8 turns) started next to the decoys dd10 lane and key-guessing shard 1. DialoGPT-large (~7 GB) plus
  two encode_saac processes filled the 12 GB RTX 3060. Under WDDM the memory was paged instead of failing, and all three
  processes stalled.
- 18:26: f8 and f10 were stopped by hand, before FED 8 had scored a single decoy. The line
  `FAILED fed8 after 24 min` in `logs/f8/lane.log` comes from this manual stop, not from an error in eval_fed.
- `scripts/b2liu_fed_after_kg.sh` then ran f8 and f10 one at a time after both key-guessing lanes were done
  (2026-11-21 03:13). The FED commands, settings and output directories were unchanged. FED 8 resumed from
  `fed8/progress.jsonl`, where only the 478 reused genuine rows were present.
- FED 8: 03:13:58 to 04:43:22 (89 min). FED 10: 04:43:22 to 06:16:43 (93 min).
- The key-guessing evaluation (`b2liu_eval.py kg`) ran after FED. The two do not fit on the GPU together; FED alone held about
  12 GB of memory.

Evaluation runtimes (`b2liu_eval.py`, logs in `logs/eval/`): lengths 0.0 min, flags 0.1 min, features 7.6 min,
security 9.0 min, liu 21.8 min, kg 46.1 min, fed 0.1 min. Total wall time from the start of lane g (2026-11-20 15:45)
to the report (2026-11-21 ~07:30): about 16 h.
