## Part B, additional run: Liu-faithful seed length

Task section "B.3"; the earlier sections above are unchanged (the existing "B.3 Perplexity" heading is the 1024-bit run). Scripts: `scripts/b2val_b3_ours.py` (.venv), `scripts/b2val_b3_official.py` (.venv-stegatext), `scripts/b2val_b3_report.py`. Outputs: `outputs/b2_validation/b3/`.

### Setup

- Sentences: the first 1,000 of each Shen dataset (drug, cnn_dm, covid_19), the sentences whose seeds the official Part B decoder used; same gpt2-medium weights, δ = 0.01, topk = 50, context "" (prompt [<|endoftext|>]).
- L = length of the bit string returned by the official `decode_saac` (text → bits) for the sentence (`official/encode.jsonl`). It includes the bits `decode_saac` emits from its 26-bit window at the last token (A.2).
- Skipped: sentences in the official rejection set of A.2, (a) "Unable to fix BPE error", (b) round trip fails, or a crash.
- Seeds: `random.Random(42)`, one stream, `getrandbits(L)` per kept sentence in sentence order (drug, cnn_dm, covid_19), as an L-bit string, MSB first (`b3/seeds.jsonl`).
- official: `encode_saac` (bits → text, unmodified) on the L bits, until all L bits are consumed or 256 steps (its own rule). One warm-up decode runs first.
- B2 (our coder, official stopping rule): per step src/dte.py's B2 distribution and pick rule unchanged (message grammar mask, saac_mask, 32-bit quantization, token-id CDF order); the decode point is the L seed bits followed by "1" and 63 zeros (the midpoint of the seed's 2^-L cell; zero padding puts the point on the cell edge, where the interval rarely falls inside the cell); no stop at the terminal "\n" token; stop when the interval fixes all L leading bits, or after 256 tokens. Decoded text = tokenizer decode of all ids.
- Sentences per decoy: segments of the stripped text split after `.`, `!` or `?` followed by whitespace, and at newlines, counting segments that contain a word character.
- PPL and KL: as in Part B (B.3, B.4 and Assumptions): full gpt2-medium softmax given <|endoftext|>; official kept sets rebuilt from `topk_list` on .venv logits; B2 statistics from the logits its decoder used; unigram KL vs all sentences of the dataset (pooled: the union).

### Sentences and skips

| dataset | sentences | (a) unable | (b) round trip fails | crash | skipped (a or b or crash) | kept |
|---|---|---|---|---|---|---|
| Drug | 1000 | 416 | 416 | 0 | 416 | 584 |
| News | 1000 | 358 | 360 | 2 | 360 | 640 |
| COVID-19 | 1000 | 382 | 382 | 0 | 382 | 618 |
| Pooled | 3000 | 1156 | 1158 | 2 | 1158 | 1842 |

### Bit length and decoy length

| impl | dataset | n | L bits: mean / median | tokens: mean / median | sentences: mean / median | contains \n | stop |
|---|---|---|---|---|---|---|---|
| official (encode_saac) | Drug | 584 | 192.0 / 156.0 | 47.9 / 37.0 | 2.9 / 2.0 | 51.9% (303/584) | bits consumed 579, 256 steps 5 |
| official (encode_saac) | News | 640 | 150.6 / 147.0 | 38.2 / 34.0 | 2.4 / 2.0 | 52.2% (334/640) | bits consumed 636, 256 steps 4 |
| official (encode_saac) | COVID-19 | 618 | 252.6 / 239.0 | 61.3 / 55.0 | 3.5 / 3.0 | 64.1% (396/618) | bits consumed 610, 256 steps 8 |
| official (encode_saac) | Pooled | 1842 | 198.0 / 172.0 | 49.0 / 42.0 | 2.9 / 2.0 | 56.1% (1033/1842) | bits consumed 1825, 256 steps 17 |
| B2 (our coder, official stopping rule) | Drug | 584 | 192.0 / 156.0 | 37.8 / 29.0 | 2.5 / 2.0 | 47.9% (280/584) | bits consumed 581, max steps 3 |
| B2 (our coder, official stopping rule) | News | 640 | 150.6 / 147.0 | 28.4 / 25.0 | 2.0 / 2.0 | 46.2% (296/640) | bits consumed 639, max steps 1 |
| B2 (our coder, official stopping rule) | COVID-19 | 618 | 252.6 / 239.0 | 50.1 / 44.0 | 3.0 / 3.0 | 60.0% (371/618) | bits consumed 615, max steps 3 |
| B2 (our coder, official stopping rule) | Pooled | 1842 | 198.0 / 172.0 | 38.7 / 32.0 | 2.5 / 2.0 | 51.4% (947/1842) | bits consumed 1835, max steps 7 |
| Liu et al. Table II decoys (as stated in the task) | – | – | – | about 40–60 | 2–3 | – | – |

### Perplexity (gpt2-medium)

| impl | dataset | n | excluded (≤1 token/empty) | Shen-style: msgs excluded (token with P = 0) | PPL mean | PPL median | PPL corpus | PPL mean excl | PPL median excl | PPL corpus excl | PPL Shen-style mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Liu et al. (Table I) | – | – | – | – | 71.82 | 71.82 | 71.82 | 71.82 | 71.82 | 71.82 | 71.82 |
| official (encode_saac) | Drug | 584 | 0 | 0 | 54.92 | 34.33 | 25.04 | 54.92 | 34.33 | 25.04 | 54.78 |
| official (encode_saac) | News | 640 | 0 | 0 | 50.77 | 34.63 | 25.94 | 50.77 | 34.63 | 25.94 | 50.67 |
| official (encode_saac) | COVID-19 | 618 | 0 | 0 | 44.54 | 33.06 | 23.98 | 44.54 | 33.06 | 23.98 | 44.44 |
| official (encode_saac) | Pooled | 1842 | 0 | 0 | 49.99 | 33.95 | 24.83 | 49.99 | 33.95 | 24.83 | 49.88 |
| B2 (our coder, official stopping rule) | Drug | 584 | 0 | 19 | 222.52 | 79.35 | 48.93 | 222.52 | 79.35 | 48.93 | 205.13 |
| B2 (our coder, official stopping rule) | News | 640 | 0 | 14 | 265.81 | 94.90 | 66.05 | 265.81 | 94.90 | 66.05 | 268.44 |
| B2 (our coder, official stopping rule) | COVID-19 | 618 | 0 | 25 | 116.26 | **67.70** ◀ | 44.00 | 116.26 | 67.70 | 44.00 | 117.35 |
| B2 (our coder, official stopping rule) | Pooled | 1842 | 0 | 58 | 201.91 | 79.27 | 50.44 | 201.91 | 79.27 | 50.44 | 198.17 |

Closest PPL variant to Liu's 71.82: B2 (our coder, official stopping rule), COVID-19, PPL median = 67.70 (|Δ| = 4.12); among pooled rows: B2 (our coder, official stopping rule), PPL median = 79.27 (|Δ| = 7.45). Columns as in B.3.

### KL variants

| impl | dataset | n | Shen kl(): steps = ∞ % | −log2 Z_K/token (raw GPT-2) | −log2 Z_K/msg (raw GPT-2) | −log2 Z_K/token (P w/o EOT,\n\n) | −log2 Z_K/msg (P w/o EOT,\n\n) | −log2 Z_K/token (B2 grammar) | −log2 Z_K/msg (B2 grammar) | Shen kl()/token | uni D(decoy‖data) nats | uni D(decoy‖data) bits | uni D(data‖decoy) nats | uni D(data‖decoy) bits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Liu et al. (Table I) | – | – | – | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 | 2.6955 |
| official (encode_saac) | Drug | 584 | – | 0.1468 | 7.0265 | 0.1356 | 6.4890 | – | – | 0.1755 | 0.8796 | 1.2690 | 0.9630 | 1.3893 |
| official (encode_saac) | News | 640 | – | 0.1517 | 5.7987 | 0.1491 | 5.6970 | – | – | 0.1690 | 0.4361 | 0.6292 | 0.3827 | 0.5522 |
| official (encode_saac) | COVID-19 | 618 | – | 0.1063 | 6.5227 | 0.0986 | 6.0448 | – | – | 0.1188 | 0.6667 | 0.9619 | 0.6543 | 0.9440 |
| official (encode_saac) | Pooled | 1842 | – | 0.1312 | 6.4309 | 0.1237 | 6.0648 | – | – | 0.1542 | 0.3897 | 0.5622 | 0.4314 | 0.6224 |
| B2 (our coder, official stopping rule) | Drug | 584 | 68.38 | 0.4275 | 16.16 | 0.4253 | 16.08 | 0.0086 | 0.3257 | 1.3242 | 1.1931 | 1.7213 | 1.0145 | 1.4636 |
| B2 (our coder, official stopping rule) | News | 640 | 69.82 | 0.5661 | 16.09 | 0.5631 | 16.00 | 0.0088 | 0.2502 | **1.8435** ◀ | 0.7027 | 1.0137 | 0.5309 | 0.7660 |
| B2 (our coder, official stopping rule) | COVID-19 | 618 | 67.44 | 0.3254 | 16.30 | 0.3231 | 16.19 | 0.0086 | 0.4308 | 0.9727 | 0.7489 | 1.0804 | 0.6810 | 0.9824 |
| B2 (our coder, official stopping rule) | Pooled | 1842 | 68.34 | 0.4185 | 16.18 | 0.4161 | 16.09 | 0.0087 | 0.3347 | 1.2935 | 0.6054 | 0.8734 | 0.5165 | 0.7452 |

Closest KL variant to Liu's 2.6955: B2 (our coder, official stopping rule), News, Shen kl()/token = 1.8435 (|Δ| = 0.8520); among pooled rows: B2 (our coder, official stopping rule), Shen kl()/token = 1.2935 (|Δ| = 1.4020). Columns as in B.4; B2's Shen kl() is the mean over finite steps (share of infinite steps in the last column); the infinite steps are steps where B2's kept set contains <|endoftext|> (id 50256), which src/dte.py's MessageVocab allows as a body token and the official P masks (58 of 1842 B2 decoys contain it).

### Example decoys (official run; first 3 kept sentences of each dataset; newlines shown as ⏎)

- **drug:1** (L = 153 bits, 30 tokens, 1 sentences): `What you'll learn When you get your Nationals Force Membership discount code, I will send you the DontLack20's Battle Report with the following`
- **drug:2** (L = 189 bits, 46 tokens, 6 sentences): `Seaside Station, Liberia⏎⏎Dated in 2013⏎⏎Best Time to visit: Summer, summer. Hot and humid outside. Sub-Sahara air is perfect for this beautiful spot. Never too hot or too humid`
- **drug:3** (L = 191 bits, 49 tokens, 3 sentences): `SALT LAKE CITY — Trenton Cain just might be the future NCAA leader in goals for each tournament. (Previous leader: Curtis Glaser, 2009 South Dakota State)⏎⏎Two of the nation's top goal-scoring prospects are headed`
- **cnn_dm:0** (L = 151 bits, 37 tokens, 2 sentences): `I'll be living with myself no doubt for the rest of my life, but I cannot stop associating with Chelsea that way. They could have made me a good laggard and`
- **cnn_dm:2** (L = 99 bits, 31 tokens, 3 sentences): `Anonymous Dump Expired Account Data copied!⏎⏎An anonymous email sent from a dummy email account has disappeared.⏎⏎The email was sent from an`
- **cnn_dm:3** (L = 62 bits, 15 tokens, 1 sentences): `The Incas extracted water from Galapagos and would call them "the`
- **covid_19:1** (L = 319 bits, 80 tokens, 2 sentences): `A man who was killed on a lorry in a sex act at Calais is understood to have been part of a pilot group for Britain's new gender policy.⏎⏎The 30-year-old man had gone out with groups of about 20 women to track men being taken back to a derelict pub, rode a milk truck across to the girls' hostel in Solihull, south Wales`
- **covid_19:3** (L = 226 bits, 41 tokens, 3 sentences): `Oh Ghana, it soooooo is overload! Tsugaru Wada is a Chinese exhibition artist from that city riding a mountain bike at 4am cold by the city centre. He is so excited about`
- **covid_19:6** (L = 157 bits, 80 tokens, 9 sentences): `No JavaScript? We need that :(⏎⏎New at SubtleTV! Close⏎⏎See More⏎⏎Watch whats trending around the web.⏎⏎Discover the best videos.⏎⏎What to Watch⏎⏎Video: Video: Drake & Future - Cocaine (Retro Grime Remix) In this retro grime playlist, Drake and Future grab a cool beat beating each other hard before empty-`

### Regression check (after this run)

Run on 2026-11-13 after the runs of this section, in the project `.venv`.

| check | command | result |
|---|---|---|
| B1 unit tests | `python scripts/test_b1.py` | exit 0, "all B1 tests passed" (39 "ok" lines) |
| DailyDialog exact recovery, B2, 5 test dialogs | `python scripts/eval_dte.py --model gpt2-medium --saac-delta 0.01 --variants B2 --decoy-variants B2 --xproc-variants B2 --n-dialogs 5 --n-decoy 5 --split test --out <scratchpad>` (output outside the repository) | 48 messages, exact recovery 100.0%, recovery failures 0; fresh-process decode identical 1.0; 2 overflow and 1 out-of-support messages (dialogs fully encoded 60.0%) |
| project `.venv` unchanged | `pip freeze` vs `pip_freeze_venv_before.txt` (`b3/pip_freeze_venv_after.txt`) | identical |
| git status (branch main, HEAD 103702f), before appending this section | `git status --porcelain --untracked-files=all`, `git diff --stat` | untracked: `outputs/b2_validation/b3/` and `scripts/b2val_b3_official.py`, `scripts/b2val_b3_ours.py`, `scripts/b2val_b3_report.py`; no tracked file modified. Appending this section then modifies `outputs/b2_validation/summary.md` (append only) |
| StegaText clone unmodified | `git -C data/processed/stegatext/StegaText status --porcelain` | clean |

