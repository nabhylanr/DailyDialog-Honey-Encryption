### A.0 Reproducibility of the official decoder itself

Official `encode_saac` run twice on the 200 seeds (stored run vs a repeat in a fresh process, both in .venv-stegatext): identical 99.5% (199/200); differing seeds: A0 (first divergence at token 2). The first decode after loading the model can differ from later calls (CUDA warm-up); A0 was the first call of the stored run, and all measured coders below run after a warm-up decode.

### A.1 Decoding (seed → text) on the official logits (main result): 200 random 1024-bit seeds (seed 42), every coder run in .venv-stegatext with the official model object and forward loop; official = `encode_saac`

| coder | identical (same ids, same length) | exact prefix (no divergence) | first divergence: median [min, max] token | bits fixed at divergence: median [min, max] | length: median | identical to official repeat run (A.0) |
|---|---|---|---|---|---|---|
| B2 | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | – | 35 | 0.0% (0/200) |
| N1 | 0.0% (0/200) | 0.0% (0/200) | 2 [0, 33] | 11 [0, 23] | 204 | 0.0% (0/200) |
| N2 | 0.0% (0/200) | 0.0% (0/200) | 3 [1, 34] | 16 [2, 26] | 196 | 0.0% (0/200) |
| N2_id | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | 0 [0, 0] | 198 | 0.0% (0/200) |
| N3 | 99.5% (199/200) | 99.5% (199/200) | 2 [2, 2] | 17 [17, 17] | 203 | 100.0% (200/200) |

Official decoded length: median 204, 17/200 stopped at max_step 256.

Cause of the first divergence (counts):

- **B2**: #2 grammar: first token must start with a space: 200
- **N1**: #4/#5 truncation size (N1 k ≠ official k): 198 (k − k_official = +1: 195, +811: 1, +1552: 1, +2991: 1); #6 quantization / interval boundary (same k): 2
- **N2**: #6 quantization / interval boundary (same k): 192; #5 1/range cap or overfill trim (N2 k ≠ official k): 7 (k − k_official = +222: 1, +810: 1, +963: 1, +1551: 1, +1641: 1, +2663: 1, +9091: 1); official stored run not reproducible at this seed (A.0): 1
- **N2_id**: #12 CDF order (token id vs probability): 200
- **N3**: official stored run not reproducible at this seed (A.0): 1

Examples (first 5 seeds, token at the first divergence, official vs ours):

- A0 B2: pos 0, official 7085 'Many' vs 1875 ' >' — #2 grammar: first token must start with a space
- A0 N2: pos 2, official 826 ' right' vs 1981 ' individual' — official stored run not reproducible at this seed (A.0)
- A0 N3: pos 2, official 826 ' right' vs 22600 ' airports' — official stored run not reproducible at this seed (A.0)
- A1 B2: pos 0, official 5960 'Des' vs 12813 ' "/' — #2 grammar: first token must start with a space
- A1 N2: pos 3, official 423 ' have' vs 761 ' need' — #6 quantization / interval boundary (same k)
- A2 B2: pos 0, official 11649 'Share' vs 1279 ' <' — #2 grammar: first token must start with a space
- A2 N2: pos 3, official 1338 ' Sp' vs 5947 ' Defense' — #6 quantization / interval boundary (same k)
- A3 B2: pos 0, official 1212 'This' vs 366 ' "' — #2 grammar: first token must start with a space
- A3 N2: pos 3, official 18644 ' upward' vs 717 ' first' — #6 quantization / interval boundary (same k)
- A4 B2: pos 0, official 14282 'Former' vs 2312 ' These' — #2 grammar: first token must start with a space
- A4 N2: pos 1, official 7870 ' Foot' vs 19229 ' Nuclear' — #6 quantization / interval boundary (same k)

Truncated distribution along the official token path (40635 steps over the 200 official decodes):

| coder | kept set == official | |k| − k_official: mean | |k| − k_official: median | |k| = k_official + 1 | TV to official: mean | TV median | TV p99 | TV max | official token kept |
|---|---|---|---|---|---|---|---|---|---|
| N1 | 10.5% (4274/40635) | +195.81 | +1 | 85.1% (34582/40635) | 9.94e-03 | 2.97e-06 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| N2 | 95.6% (38851/40635) | +194.93 | +0 | 0.0% (5/40635) | 9.93e-03 | 6.18e-07 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| B2 | 8.1% (3276/40635) | +228.63 | +2 | 25.2% (10230/40635) | 1.64e-02 | 1.37e-05 | 8.01e-01 | 1.00e+00 | 99.5% (40433/40635) |

- Official kept set: −log2 Z_K > δ = 0.01 at 88.4% (35919/40635) of steps; mean −log2 Z_K = 0.03693 bits, max 5.66477.
- Official truncated mass outside B2's message grammar: mean 0.0049 per step, > 0.01 at 0.5% (200/40635) of steps.

### A.1' Same comparison with this venv's logits (.venv: torch 2.8, transformers 4.57; official outputs from .venv-stegatext)

| coder | identical (same ids, same length) | exact prefix (no divergence) | first divergence: median [min, max] token | bits fixed at divergence: median [min, max] | length: median | identical to official repeat run (A.0) |
|---|---|---|---|---|---|---|
| B2 | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | – | 37 | 0.0% (0/200) |
| N1 | 0.0% (0/200) | 0.0% (0/200) | 2 [0, 33] | 10 [0, 23] | 201 | 0.0% (0/200) |
| N2 | 0.0% (0/200) | 0.0% (0/200) | 2 [1, 34] | 13 [2, 22] | 204 | 0.0% (0/200) |
| N2_id | 0.0% (0/200) | 0.0% (0/200) | 0 [0, 0] | 0 [0, 0] | 200 | 0.0% (0/200) |
| N3 | 0.0% (0/200) | 0.0% (0/200) | 2 [1, 34] | 13 [2, 24] | 199 | 0.0% (0/200) |

Official decoded length: median 204, 17/200 stopped at max_step 256.

Cause of the first divergence (counts):

- **B2**: #2 grammar: first token must start with a space: 200
- **N1**: logits (N3 diverges from official at the same or an earlier step): 114; #4/#5 truncation size (N1 k ≠ official k): 86 (k − k_official = +1: 47, +2: 25, +3: 8, +4: 4, +29: 1, +2991: 1)
- **N2**: logits (N3 diverges from official at the same or an earlier step): 185; #5 1/range cap or overfill trim (N2 k ≠ official k): 8 (k − k_official = +1: 5, +3: 2, +963: 1); #6 quantization / interval boundary (same k): 7
- **N2_id**: #12 CDF order (token id vs probability): 200
- **N3**: logits (torch 1.8 vs 2.8; same algorithm): 200

Examples (first 5 seeds, token at the first divergence, official vs ours):

- A0 B2: pos 0, official 7085 'Many' vs 1875 ' >' — #2 grammar: first token must start with a space
- A0 N2: pos 1, official 584 ' other' vs 4736 ' cities' — logits (N3 diverges from official at the same or an earlier step)
- A0 N3: pos 1, official 584 ' other' vs 4736 ' cities' — logits (torch 1.8 vs 2.8; same algorithm)
- A1 B2: pos 0, official 5960 'Des' vs 12813 ' "/' — #2 grammar: first token must start with a space
- A1 N2: pos 1, official 21841 'kt' vs 33587 'pac' — logits (N3 diverges from official at the same or an earlier step)
- A1 N3: pos 1, official 21841 'kt' vs 3099 'ha' — logits (torch 1.8 vs 2.8; same algorithm)
- A2 B2: pos 0, official 11649 'Share' vs 1279 ' <' — #2 grammar: first token must start with a space
- A2 N2: pos 3, official 1338 ' Sp' vs 10414 'conf' — logits (N3 diverges from official at the same or an earlier step)
- A2 N3: pos 3, official 1338 ' Sp' vs 17519 ' formats' — logits (torch 1.8 vs 2.8; same algorithm)
- A3 B2: pos 0, official 1212 'This' vs 366 ' "' — #2 grammar: first token must start with a space
- A3 N2: pos 3, official 18644 ' upward' vs 3842 ' activity' — logits (N3 diverges from official at the same or an earlier step)
- A3 N3: pos 3, official 18644 ' upward' vs 6994 ' prime' — logits (torch 1.8 vs 2.8; same algorithm)
- A4 B2: pos 0, official 14282 'Former' vs 2312 ' These' — #2 grammar: first token must start with a space
- A4 N2: pos 1, official 7870 ' Foot' vs 22884 ' telev' — logits (N3 diverges from official at the same or an earlier step)
- A4 N3: pos 1, official 7870 ' Foot' vs 13070 ' MO' — logits (torch 1.8 vs 2.8; same algorithm)

Truncated distribution along the official token path (40635 steps over the 200 official decodes):

| coder | kept set == official | |k| − k_official: mean | |k| − k_official: median | |k| = k_official + 1 | TV to official: mean | TV median | TV p99 | TV max | official token kept |
|---|---|---|---|---|---|---|---|---|---|
| N1 | 10.8% (4377/40635) | +195.81 | +1 | 84.6% (34387/40635) | 9.94e-03 | 2.98e-06 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| N2 | 95.1% (38656/40635) | +194.93 | +0 | 0.2% (97/40635) | 9.93e-03 | 6.22e-07 | 4.83e-01 | 9.80e-01 | 100.0% (40635/40635) |
| B2 | 8.1% (3276/40635) | +228.62 | +2 | 25.2% (10254/40635) | 1.64e-02 | 1.37e-05 | 8.01e-01 | 1.00e+00 | 99.5% (40433/40635) |

- Official kept set: −log2 Z_K > δ = 0.01 at 88.1% (35816/40635) of steps; mean −log2 Z_K = 0.03693 bits, max 5.66477.
- Official truncated mass outside B2's message grammar: mean 0.0049 per step, > 0.01 at 0.5% (200/40635) of steps.

### A.2 Encoding (text → seed / bits): rejections on all Shen sentences

Official (`decode_saac`, never raises): *out-of-set* = at least one step where the true token was outside the truncated set (the code then tries its BPE fix); (a) = printed "Unable to fix BPE error" (it substitutes rank 0); (b) = the round trip `encode_saac(decode_saac(text))` does not reproduce the sentence as a prefix; crash = exception. (a) or (b) = messages the official code silently corrupts. B2 (`DTE.encode` of " {text}\n"): out_of_support = OutOfSupportError, grammar = message grammar or tokenization round trip, capacity = more than 256 tokens.

| dataset | n | off out-of-set | off (a) unable | off (b) round trip fails | off (a) or (b) | off crash | B2 out_of_support | B2 grammar | B2 capacity |
|---|---|---|---|---|---|---|---|---|---|
| Drug | 3972 | 79.5% (3158/3972) | 40.6% (1614/3972) | 40.7% (1617/3972) | 40.7% (1617/3972) | 0.0% (1/3972) | 31.5% (1251/3972) | 0.0% (0/3972) | 0.1% (4/3972) |
| News | 6437 | 73.8% (4749/6437) | 37.1% (2385/6437) | 37.2% (2394/6437) | 37.2% (2394/6437) | 0.2% (10/6437) | 34.6% (2226/6437) | 0.0% (0/6437) | 0.0% (0/6437) |
| COVID-19 | 2000 | 73.5% (1470/2000) | 37.4% (747/2000) | 37.4% (747/2000) | 37.4% (747/2000) | 0.1% (1/2000) | 45.0% (899/2000) | 0.0% (0/2000) | 0.0% (0/2000) |
| Pooled | 12409 | 75.6% (9377/12409) | 38.2% (4746/12409) | 38.3% (4758/12409) | 38.3% (4758/12409) | 0.1% (12/12409) | 35.3% (4376/12409) | 0.0% (0/12409) | 0.0% (4/12409) |

Overlap (pooled, n = 12409):

- official out-of-set ∩ B2 out_of_support: 4096; only official: 5281; only B2: 280; neither: 2752
- official (a) or (b) ∩ B2 rejected (any reason): 1974; only official: 2784; only B2: 2406; neither: 5245

Bit strings: sentences (seed 42) accepted by the official code (no out-of-set step, round trip ok) and by B2. Raw B2 vs official bit strings are not comparable (B2 encodes " {text}\n" under its grammar, the official code encodes the raw sentence), so the comparison is on the raw token ids under N2 (exact interval) and N3 (port; bit string). The official code emits the whole 26-bit window bottom at the last token, so its bit count exceeds the interval's information content.

- **official logits (.venv-stegatext)** (200 sentences; 0 skipped because N2 or N3 rejected them): N3 bits == official bits 100.0% (200/200) (common prefix median 144 of 144 bits); official point (bits, zero padded) inside N2's exact interval 0.0% (0/200) (common prefix with N2's interval bottom median 22 bits); official bits − N2 −log2(interval width): mean +17.48, median +17.19 bits per sentence
- **this venv's logits (.venv)** (200 sentences; 1 skipped because N2 or N3 rejected them): N3 bits == official bits 0.0% (0/200) (common prefix median 21 of 144 bits); official point (bits, zero padded) inside N2's exact interval 0.0% (0/200) (common prefix with N2's interval bottom median 21 bits); official bits − N2 −log2(interval width): mean +17.48, median +17.19 bits per sentence

### B.1 Datasets (as released, `plaintext.txt`, non-empty stripped lines as in run_batch_encode.py)

| dataset | sentences | words/sentence (split on ' ', as Shen) | words/sentence (\w+|punct) | GPT-2 tokens/sentence | Shen reports (sentences / words) |
|---|---|---|---|---|---|
| Drug | 3972 | 19.01 | 22.22 | 26.50 | 3,972 / 19.01 |
| News | 6437 | 14.30 | 15.86 | 18.15 | 6,437 / 14.30 |
| COVID-19 | 2000 | 24.21 | 30.20 | 36.50 | 2,000 / 24.21 |
| Pooled | 12409 | 17.40 | 20.21 | 23.78 | – |

### B.2 Decoys of both decoders (Part B seeds; the official decoder on the first 1,000 seeds of each dataset block)

| dataset | B2 n | B2 tokens: mean / median | B2 stop: eom / seed exhausted / 256 tokens | official n | official tokens: mean / median | official stopped at 256 tokens | official max_step warning | official containing \n | official tokens up to first \n: mean |
|---|---|---|---|---|---|---|---|---|---|
| Drug | 3972 | 59.8 / 30 | 3325 / 596 / 51 | 1000 | 203.8 / 201 | 9.5% (95/1000) | 9.5% (95/1000) | 90.2% (902/1000) | 58.1 |
| News | 6437 | 60.4 / 31 | 5378 / 948 / 111 | 1000 | 203.0 / 202 | 6.6% (66/1000) | 6.6% (66/1000) | 91.8% (918/1000) | 59.2 |
| COVID-19 | 2000 | 59.1 / 29 | 1669 / 311 / 20 | 1000 | 201.8 / 200 | 7.3% (73/1000) | 7.3% (73/1000) | 90.9% (909/1000) | 57.5 |
| Pooled | 12409 | 60.0 / 30 | 10372 / 1855 / 182 | 3000 | 202.9 / 201 | 7.8% (234/3000) | 7.8% (234/3000) | 91.0% (2729/3000) | 58.2 |

Examples (same seed for both decoders; texts cut at 400 characters, newlines shown as ⏎):

- **B:drug:0** B2 (exhausted, 145 tokens): `At 3:12 am May 24, 2015 we received more trouble with the gold route ledge. After realizing that the CPU also tells us "pipeline below % star height," Someone on the UKMB4030 forum published a guide on how to pull the route once across the gap to keep it short. It sets up some aspects of the issue roughly: 1) you have to do the REW approach… Look up "compBinary #58, climb up break ledge, contact P`
  official (165 tokens): `These treacherous and unpredictable rollercoasters take riders from Atlanta's downtown to Kentucky's hotheros. In addition to stopping at Walt Disney World and Universal Studios, runners stop down Corn Exchange, Hurricane stops at Milwaukee, starting at Madagascar. What you'll be facing at each stop is a tremendous nostalgia trip, which might soon be like a ripe popcorn taste unlike anything you'v`
- **B:drug:1** B2 (eom, 10 tokens): `NOW! More FAQs on the Elves!`
  official (165 tokens): `DISCLAIMER: Day 4 of my recon mission will be tomorrow, starting at 10am local time. Daily level history is revised. I don't plan on working through evasive orders. Today's zombies will return us to our prior course entry point, for now, we have the most heavy information yet. I am scrimping on my beam rifle and versatile forces behind the scenes as well. But at least we're about to sic the heroes`
- **B:cnn_dm:0** B2 (eom, 11 tokens): `were taking risks revealed during a recent NHS inspection.`
  official (204 tokens): `What is 'Priority Selling'⏎⏎Priority Selling is the consumption of higher priced goods at more favourable prices than other products.⏎⏎BREAKING DOWN 'Priority Selling'⏎⏎Priority Selling generally operates in sectors such as hospitality and airport delivery where consumers drive profit and selectively portion the potential savings from retailers. Therefore, some customers put money on travel packag`
- **B:cnn_dm:1** B2 (max_tokens, 256 tokens): `<<'If'>> <<replace $BlankChoice with $OtherUnknown>>You... spelled carefully. You don't need me to confuse this 'something' with 'nothing'... <<Pause>>You think of me coz so quick! I couldn't catch you misreading my motions when I swung myself backwards a few times! My silhouette disappearing instantaneously from your vision as it caught your eye.<</replace>> <<If $BlankChoice is "$OtherUnknown" a`
  official (181 tokens): `Air Bender Bush Con⏎⏎We're at Crazy Bottom Brewery! Cease and desist for any dining indecency while this adventure awaits you. For those on Colby are Proud. For those who are not, here's that free beer on tap. And here's what makes this exclusive Air Bender tour Cuba special. There's not a lot of beer at Crazy Bottom but a few delicious hops at the bar (that're ours by the way). A few minutes walk`
- **B:covid_19:0** B2 (eom, 28 tokens): `================ Required! Probably the best CHD demo where asilweR is used. Author : X370_StupidKnown`
  official (178 tokens): `After Toby charged me $75 for my purchase of his unmarked, flat-screen TV hooked up to an old IKEA TV, I finally got value from a dealer in Winnipeg called Canada Safewave for a replacement Windows 8 PC (included in the advertised unit at $281 including shipping) that came just a few years later with virtually nothing in the way of parts (PC components, power supplies, related tools at less than $`
- **B:covid_19:1** B2 (eom, 18 tokens): `"The cliff notes have not been published, we expect it to occur very soon."`
  official (196 tokens): `A lengthy column by Jack Pitney in Monday's New York Times skews badly at the allegations against Armando Franco, Juan Manuel Marquez's teammate, in the death of Jose Giovinco. Pitney makes a very interesting point, explaining, among other things:⏎⏎[T]heSF Giants by their own admission seem to know very little about Jesse Martínez's last blocks, missed gas spots, and fading stare. The papers about`

### B.3 Perplexity under gpt2-medium (decoy ids as generated, conditioned on <|endoftext|>; full softmax unless noted)

Liu Table I (SAAC): **PPL 71.82**. Liu's example decoys are multi-sentence, so the uncut official decoys (encode_saac runs until all 1024 bits are consumed, max 256 tokens) are the closest comparison to Liu's PPL; B2 and the cut official decoys are single lines.

| impl | dataset | n | tokens/msg | excluded (≤1 token/empty) | PPL mean | PPL median | PPL corpus | PPL mean excl | PPL median excl | PPL corpus excl | PPL Shen-style mean | Shen-style: msgs excluded (token with P = 0) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 (all seeds) | Drug | 3972 | 59.8 | 3 | 1879.23 | 81.03 | 50.67 | 1868.78 | 81.00 | 50.66 | 1959.16 | 186 |
| B2 (all seeds) | News | 6437 | 60.4 | 3 | 2186.50 | 83.98 | 50.94 | 2182.04 | 83.98 | 50.96 | 2291.23 | 333 |
| B2 (all seeds) | COVID-19 | 2000 | 59.1 | 1 | 2681.99 | 81.61 | 54.24 | 2675.48 | 81.48 | 54.24 | 2814.88 | 109 |
| B2 (all seeds) | Pooled | 12409 | 60.0 | 7 | 2168.01 | 82.59 | 51.36 | 2161.32 | 82.55 | 51.37 | 2268.57 | 628 |
| B2 (official's 3,000 seeds) | Drug | 1000 | 61.7 | 0 | 2243.35 | **76.03** ◀ | 47.42 | 2243.35 | 76.03 | 47.42 | 2342.17 | 47 |
| B2 (official's 3,000 seeds) | News | 1000 | 57.6 | 0 | 1802.13 | 86.08 | 49.52 | 1802.13 | 86.08 | 49.52 | 1866.42 | 40 |
| B2 (official's 3,000 seeds) | COVID-19 | 1000 | 57.1 | 1 | 3226.40 | 82.06 | 56.07 | 3213.92 | 81.73 | 56.06 | 3368.40 | 50 |
| B2 (official's 3,000 seeds) | Pooled | 3000 | 58.8 | 1 | 2423.96 | 81.75 | 50.78 | 2419.53 | 81.73 | 50.77 | 2523.17 | 137 |
| official (uncut) | Drug | 1000 | 203.8 | 0 | 45.10 | 38.47 | 34.26 | 45.10 | 38.47 | 34.26 | 44.95 | 0 |
| official (uncut) | News | 1000 | 203.0 | 0 | 45.83 | 37.92 | 35.36 | 45.83 | 37.92 | 35.36 | 45.70 | 0 |
| official (uncut) | COVID-19 | 1000 | 201.8 | 0 | 48.33 | 39.15 | 36.38 | 48.33 | 39.15 | 36.38 | 48.18 | 0 |
| official (uncut) | Pooled | 3000 | 202.9 | 0 | 46.42 | 38.36 | 35.32 | 46.42 | 38.36 | 35.32 | 46.28 | 0 |
| official (cut at first \n) | Drug | 1000 | 58.1 | 0 | 90.14 | 42.28 | 40.55 | 90.14 | 42.28 | 40.55 | 89.87 | 0 |
| official (cut at first \n) | News | 1000 | 59.2 | 1 | 85.98 | 41.01 | 42.11 | 84.67 | 40.99 | 42.11 | 85.60 | 0 |
| official (cut at first \n) | COVID-19 | 1000 | 57.5 | 1 | 89.27 | 42.18 | 42.21 | 87.97 | 42.07 | 42.20 | 88.94 | 0 |
| official (cut at first \n) | Pooled | 3000 | 58.2 | 2 | 88.46 | 41.73 | 41.62 | 87.59 | 41.73 | 41.61 | 88.13 | 0 |

Reference, real sentences (raw tokenization, given <|endoftext|>):

| dataset | n | tokens/msg | PPL mean | PPL median | PPL corpus |
|---|---|---|---|---|---|
| Drug | 3972 | 26.50 | 900.61 | 351.23 | 243.48 |
| News | 6437 | 18.15 | 291.12 | 166.17 | 159.79 |
| COVID-19 | 2000 | 36.50 | 137.58 | 82.34 | 71.83 |
| Pooled | 12409 | 23.78 | 461.46 | 175.99 | 152.37 |

Closest PPL variant to Liu's 71.82: B2 (official's 3,000 seeds), Drug, PPL median = 76.03 (|Δ| = 4.21); among pooled rows: B2 (official's 3,000 seeds), PPL median excl = 81.73 (|Δ| = 9.91). 'excl' = decoys with ≤ 1 token or empty text removed. 'Shen-style' = per-message exp(mean NLL) with <|endoftext|> and "\n\n" masked, as saac.py computes its ppl; messages containing a token with P = 0 under that masking (B2 can emit <|endoftext|>) are left out and counted.

### B.4 KL variants

Liu Table I (SAAC): **D_KL 2.6955** (unit and definition not stated).

- −log2 Z_K: Shen's D_KL(Q‖P_LM) of the truncated distribution, per step = −log2 of the LM mass kept. /token = mean over all steps; /msg = mean over messages of the per-message sum (bits). Three P_LM: raw GPT-2 softmax; GPT-2 with <|endoftext|> and "\n\n" masked (the official P); and for B2 the distribution renormalized over B2's message grammar (the distribution B2's nucleus is computed on). Official kept sets are rebuilt from its returned topk_list on this venv's logits.
- Shen kl()/token: saac.py's own kl(q, logq, logp) with the quantized q (official: returned avg_KL, mean over messages; B2: same formula with B2's 2^32 quantization).
- Unigram: word unigrams (lowercase, \w+|punct), add-one smoothing over the joint vocabulary; decoys of each dataset block vs that dataset's sentences, pooled vs the union.

| impl | dataset | n | −log2 Z_K/token (raw GPT-2) | −log2 Z_K/msg (raw GPT-2) | −log2 Z_K/token (P w/o EOT,\n\n) | −log2 Z_K/msg (P w/o EOT,\n\n) | −log2 Z_K/token (B2 grammar) | −log2 Z_K/msg (B2 grammar) | Shen kl()/token | uni D(decoy‖data) nats | uni D(decoy‖data) bits | uni D(data‖decoy) nats | uni D(data‖decoy) bits | Shen kl(): steps = ∞ % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B2 (all seeds) | Drug | 3972 | 0.2740 | 16.40 | 0.2723 | 16.30 | 0.0090 | 0.5407 | 0.8487 | 1.2018 | 1.7338 | 1.0148 | 1.4641 | 68.72 |
| B2 (all seeds) | News | 6437 | 0.2716 | 16.41 | 0.2698 | 16.30 | 0.0090 | 0.5442 | 0.8567 | 0.7514 | 1.0840 | 0.4534 | 0.6542 | 69.31 |
| B2 (all seeds) | COVID-19 | 2000 | 0.2777 | 16.40 | 0.2759 | 16.29 | 0.0091 | 0.5388 | 0.9062 | 0.7620 | 1.0993 | 0.7322 | 1.0563 | 70.33 |
| B2 (all seeds) | Pooled | 12409 | 0.2733 | 16.40 | 0.2716 | 16.30 | 0.0090 | 0.5422 | 0.8617 | 0.5961 | 0.8600 | 0.5475 | 0.7899 | 69.28 |
| B2 (official's 3,000 seeds) | Drug | 1000 | 0.2661 | 16.42 | 0.2643 | 16.31 | 0.0090 | 0.5534 | 0.7830 | 1.2208 | **1.7612** ◀ | 1.0390 | 1.4989 | 67.09 |
| B2 (official's 3,000 seeds) | News | 1000 | 0.2841 | 16.37 | 0.2824 | 16.27 | 0.0090 | 0.5194 | 0.8760 | 0.6986 | 1.0078 | 0.4540 | 0.6550 | 68.54 |
| B2 (official's 3,000 seeds) | COVID-19 | 1000 | 0.2871 | 16.40 | 0.2849 | 16.28 | 0.0092 | 0.5242 | 0.9704 | 0.7774 | 1.1216 | 0.7143 | 1.0305 | 71.37 |
| B2 (official's 3,000 seeds) | Pooled | 3000 | 0.2788 | 16.40 | 0.2769 | 16.29 | 0.0090 | 0.5323 | 0.8697 | 0.5960 | 0.8599 | 0.5237 | 0.7555 | 68.95 |
| official (uncut) | Drug | 1000 | 0.0436 | 8.8765 | 0.0375 | 7.6323 | – | – | 0.0394 | 0.7895 | 1.1390 | 0.9722 | 1.4025 | – |
| official (uncut) | News | 1000 | 0.0417 | 8.4637 | 0.0380 | 7.7099 | – | – | 0.0398 | 0.3382 | 0.4879 | 0.3192 | 0.4605 | – |
| official (uncut) | COVID-19 | 1000 | 0.0436 | 8.8020 | 0.0385 | 7.7735 | – | – | 0.0406 | 0.6850 | 0.9882 | 0.7287 | 1.0512 | – |
| official (uncut) | Pooled | 3000 | 0.0430 | 8.7141 | 0.0380 | 7.7052 | – | – | 0.0399 | 0.3295 | 0.4753 | 0.4585 | 0.6614 | – |
| official (cut at first \n) | Drug | 1000 | 0.0223 | 1.2949 | 0.0195 | 1.1353 | – | – | – | 0.8051 | 1.1615 | 0.9729 | 1.4036 | – |
| official (cut at first \n) | News | 1000 | 0.0207 | 1.2248 | 0.0180 | 1.0642 | – | – | – | 0.3651 | 0.5268 | 0.3285 | 0.4739 | – |
| official (cut at first \n) | COVID-19 | 1000 | 0.0227 | 1.3048 | 0.0194 | 1.1123 | – | – | – | 0.6465 | 0.9328 | 0.6644 | 0.9586 | – |
| official (cut at first \n) | Pooled | 3000 | 0.0219 | 1.2748 | 0.0190 | 1.1039 | – | – | – | 0.3388 | 0.4888 | 0.4248 | 0.6128 | – |

Closest KL variant to Liu's 2.6955: B2 (official's 3,000 seeds), Drug, uni D(decoy‖data) bits = 1.7612 (|Δ| = 0.9343); among pooled rows: official (cut at first \n), −log2 Z_K/msg (raw GPT-2) = 1.2748 (|Δ| = 1.4207). B2's Shen kl() is the mean over finite steps (B2's kept set can contain <|endoftext|> or "

", which the official P assigns 0; share of such steps in the last column).

Share of steps where the kept set violates the bound (−log2 Z_K > δ = 0.01):

| impl | dataset | steps −log2 Z_K>δ (raw GPT-2) % | steps −log2 Z_K>δ (P w/o EOT,\n\n) % | steps −log2 Z_K>δ (B2 grammar) % | Shen kl(): steps = ∞ % |
|---|---|---|---|---|---|
| B2 (all seeds) | Drug | 78.13 | 33.04 | 0.00 | 68.72 |
| B2 (all seeds) | News | 78.34 | 33.31 | 0.00 | 69.31 |
| B2 (all seeds) | COVID-19 | 79.77 | 33.74 | 0.00 | 70.33 |
| B2 (all seeds) | Pooled | 78.50 | 33.29 | 0.00 | 69.28 |
| B2 (official's 3,000 seeds) | Drug | 76.83 | 31.70 | 0.00 | 67.09 |
| B2 (official's 3,000 seeds) | News | 77.97 | 32.85 | 0.00 | 68.54 |
| B2 (official's 3,000 seeds) | COVID-19 | 80.57 | 34.80 | 0.00 | 71.37 |
| B2 (official's 3,000 seeds) | Pooled | 78.41 | 33.08 | 0.00 | 68.95 |
| official (uncut) | Drug | 88.51 | 87.50 | – | – |
| official (uncut) | News | 89.28 | 88.30 | – | – |
| official (uncut) | COVID-19 | 90.00 | 89.02 | – | – |
| official (uncut) | Pooled | 89.26 | 88.27 | – | – |
| official (cut at first \n) | Drug | 91.38 | 90.45 | – | – |
| official (cut at first \n) | News | 91.77 | 90.92 | – | – |
| official (cut at first \n) | COVID-19 | 91.70 | 90.88 | – | – |
| official (cut at first \n) | Pooled | 91.62 | 90.75 | – | – |

