## Smoke test and lane benchmark (2026-11-20, outputs/b2_liu/_smoke)

5 dialogues per setting (`b2liu_prep.py --limit 5`; 10 genuine dialogues, 98 turns), full chain prep → encode → AES →
decrypt → decoys dd8 / dd10 → key guessing, then every `b2liu_eval.py` mode with `--limit 5`.

| quantity | value |
|---|---|
| encode (decode_saac), s per genuine token | 0.0150 |
| correct-key encode_saac, ms per generated token (1 lane) | 18.9 |
| decoys dd8 / dd10, ms per token (1 lane) | 16.2 / 17.9 |
| key guessing, 1 lane (300 turns), ms per token / s per turn | 17.2 / 0.330 |
| key guessing, 2 concurrent lanes (300 turns each), ms per token per lane | 23.2 / 23.5 |
| 2-lane throughput relative to 1 lane | 1.47× |
| decoy tokens per turn (key guessing) | 19.2 |
| resume: decoys dd8 rerun on its progress file | all 5 dialogues cached, seed digests equal |
| same (dialogue, key) decoded in two processes | 15 / 15 identical token ids |

Estimate after the benchmark: key guessing 100 × 98 × 10 = 98,000 turns ≈ 9.0 h on 1 lane, ≈ 6.1 h on 2 lanes
(Step 0: 15 h / 8 h); encryption + correct-key decryption ≈ 1 h; decoys ≈ 0.8 h. Below the Step-0 estimate, so the run
continued without a stop.
