# B2-Liu: Liu et al.'s method as in the reference SAAC code, on DailyDialog

Numbers only. B2 = the paper's B2 (outputs/b2_fix, outputs/genuine_check); B2-ref = B2 with the reference coder (outputs/b2_ref); B2-Liu = this run (outputs/b2_liu).

## Definition

- Official StegaText `saac.py` / `utils.py` (commit 125f1b23, unmodified; clone `git status` clean), run in `.venv-stegatext` through `scripts/b2val_official.py` exactly as the Liu-faithful run (`scripts/b2val_b3_official.py`): gpt2-medium (same local weights), δ = 0.01 (nucleus 2^−0.01), topk 50, precision 26, temp 1, context "" (prompt `[<|endoftext|>]`), TF32 off, one warm-up decode per process. Its own masking (`<|endoftext|>`, `\n\n` token 628), nucleus rule, arithmetic and stopping rule (all L bits consumed, or 256 steps). No message grammar, no terminal token, no fixed seed length.
- Every turn is encrypted on its own, without conversational context.
- Encryption: raw turn text → `decode_saac` → L bits → AES-256-CTR (Argon2id key, `src/cipher.py`) → ciphertext whose length depends on L.
- Correct-key decryption: AES-CTR decryption (bits identical, asserted) → `encode_saac` on the L bits; the text is `enc.decode(ids)` exactly as returned.
- Wrong-key decryption: L uniformly random bits → `encode_saac` → decoy turn, as returned (newlines included, nothing cleaned or cut). Decoy dialogue k has, turn by turn, the L of genuine dialogue k.

## Decisions forced by the chat setting (approved)

- D1 plaintext: the normalized utterance of `data/processed/dialogs_test.jsonl` (no leading space, no "\n"), as Shen's stripped lines.
- D2 recovery: exact = decrypted text == genuine text; prefix = decrypted text starts with the genuine text; tail = the rest (characters; tokens = len(ids) − the smallest m with decode(ids[:m]) == genuine). Measurements only.
- D3 crashes of `decode_saac` (no L): the dialogue is dropped from every row of a setting on both sides when the crash is among that setting's turns (per setting: a crash at turn 9 drops the dialogue from dd10 only). With fewer dialogues the CV folds and bootstrap draws of the B2-Liu rows are not those of the B2 runs (same functions and seeds).
- D4 ciphertext: nonce (16 B) || AES-256-CTR(L bits zero-padded to ceil(L/8) bytes) || 1 byte = number of pad bits; wire length 17 + ceil(L/8) bytes.
- D5 password and salt per dialogue from `b1.dialog_seed(42, id, "password")` as B1; default KDFParams; nonces from `dialog_seed(42, id, "b2liu-nonce")`.
- D6 wrong-key bits: `random.Random(42).getrandbits(L)` per turn, L-bit string MSB first; one stream per setting (dd8: 478 × 8 turns, dd10: 322 × 10 turns), dialogues in FED order (decoy k ↔ genuine k).
- D7 model-free flags: `genuine_check_run.run_flags` → `eval_dte.decoys()` unchanged. Main row: canonical = Liu's own tokenization (enc.encode(text) with 628 → 198 198, as decode_saac), status eom = all bits consumed, max_tokens = 256-step stop. Second row (literal): B2's dte and the official stop names as status, i.e. the existing flags as they are.
- D8 A_DTE: B2's S4 function unchanged (gpt2-medium, B2's message grammar and `" {text}\n"`, no SAAC truncation); tokens outside the grammar are scored unmasked (fallback tokens).
- D9 distinguishing: `eval_security.main()` with B2-Liu in B2's slot (n, folds and bootstrap streams of the B2 runs). Key guessing: `eval_b1.grouped_oof` (StratifiedGroupKFold by dialogue, all pairs of the setting) + `kg_ranks`; 95% CIs `eval_security.boot_ci` over dialogues (1000).
- D10 unigram reference: all messages of dialogs_train.jsonl + dialogs_attack_train.jsonl.
- D11 genuine row "correct-key": B2 real rows (S1, S2, S4) and eval_security's real set (S3) replaced by the correct-key decryptions; only the B2-Liu row of that run is reported.
- D12 FED genuine side: raw genuine text through `--reuse-real`, as for B2.
- D13 B2's ciphertext is a constant 144 bytes, so its length correlation is undefined.

Dialogues with a crashed turn: 5 (test-00363, test-00671, test-00729, test-00805, test-00953)
- dd8: dropped 4 → kept 474; test-00729 turn 6, test-00805 turn 3, test-00363 turn 1, test-00671 turn 7
- dd10: dropped 5 → kept 317; test-00953 turn 9, test-00805 turn 3, test-00363 turn 1, test-00671 turn 7, test-00729 turn 6

## 1. Encryption of genuine turns (correct key)

Every message on its own; 8 turns = first 8 turns of the 478 test dialogues, 10 turns = first 10 turns of the 322 with ≥ 10 turns. B2 / B2-ref: their unencryptable messages (out of SAAC support) are rejected at encryption; B2-Liu's decode_saac never rejects (it prints "Unable to fix BPE error" and substitutes rank 0).

### 8 turns

| quantity | B2 | B2-ref | B2-Liu |
|---|---|---|---|
| messages | 3824 | 3824 | 3824 |
| dialogues | 478 | 478 | 478 |
| unencryptable (B2/B2-ref: rejected, out of support) / B2-Liu: "Unable to fix BPE error" | 158 (4.13%) | 159 (4.16%) | 146 (3.82%) |
| B2-Liu: steps with the true token outside the truncated set (messages with ≥ 1) | – | – | 290 (7.58%) |
| crashes | 0 | 0 | 4 (0.10%) |
| genuine messages above 256 tokens (Liu tokenization) | 0 | 0 | 0 (0.00%) |
| correct-key decryption hit 256 steps | – | – | 220 (5.75%) |
| exact recovery | 3666 (95.87%) | 3665 (95.84%) | 0 (0.00%) |
| silent corruption: text differs (decrypted, not exact) | 0 (0.00%) | 0 (0.00%) | 3820 (99.90%) |
| prefix recovery (decryption starts with the genuine text) | – | – | 3676 (96.13%) |
| tail tokens, mean / median (prefix-recovered, token boundary found: 3676) | – | – | 28.07 / 11.0 |
| tail characters, mean / median (prefix-recovered) | – | – | 97.70 / 36.0 |
| tail contains a newline (of prefix-recovered) | – | – | 2832 (77.04%) |
| decrypted tokens per message, mean / median | – | – | 41.95 / 24.0 |
| L bits per message, mean / median / max | – | – | 97.13 / 84.0 / 515 |
| dialogues with ≥ 1 unencryptable / Unable message | 127 (26.57%) | 127 (26.57%) | 82 (17.15%) |
| dialogues with ≥ 1 problem (Unable, crash, not exact, or 256 steps) | 127 (26.57%) | 127 (26.57%) | 478 (100.00%) |

### 10 turns

| quantity | B2 | B2-ref | B2-Liu |
|---|---|---|---|
| messages | 3220 | 3220 | 3220 |
| dialogues | 322 | 322 | 322 |
| unencryptable (B2/B2-ref: rejected, out of support) / B2-Liu: "Unable to fix BPE error" | 121 (3.76%) | 122 (3.79%) | 135 (4.19%) |
| B2-Liu: steps with the true token outside the truncated set (messages with ≥ 1) | – | – | 271 (8.42%) |
| crashes | 0 | 0 | 5 (0.16%) |
| genuine messages above 256 tokens (Liu tokenization) | 0 | 0 | 0 (0.00%) |
| correct-key decryption hit 256 steps | – | – | 196 (6.09%) |
| exact recovery | 3099 (96.24%) | 3098 (96.21%) | 0 (0.00%) |
| silent corruption: text differs (decrypted, not exact) | 0 (0.00%) | 0 (0.00%) | 3215 (99.84%) |
| prefix recovery (decryption starts with the genuine text) | – | – | 3082 (95.71%) |
| tail tokens, mean / median (prefix-recovered, token boundary found: 3082) | – | – | 28.61 / 11.0 |
| tail characters, mean / median (prefix-recovered) | – | – | 99.13 / 37.0 |
| tail contains a newline (of prefix-recovered) | – | – | 2352 (76.31%) |
| decrypted tokens per message, mean / median | – | – | 42.24 / 24.0 |
| L bits per message, mean / median / max | – | – | 95.99 / 83.0 / 515 |
| dialogues with ≥ 1 unencryptable / Unable message | 92 (28.57%) | 92 (28.57%) | 65 (20.19%) |
| dialogues with ≥ 1 problem (Unable, crash, not exact, or 256 steps) | 92 (28.57%) | 92 (28.57%) | 322 (100.00%) |

B2 / B2-ref "dialogues with ≥ 1 problem" = dialogues with ≥ 1 rejected or corrupted message (outputs/b2_ref/summary.md section 2).

## 2 and 9. Wrong-key decoys: count and length

One decoy per genuine dialogue (D6). Tokens = token ids as each scheme generated them (B2 / B2-ref: decoy.csv n_tokens; B2-Liu: encode_saac ids). Sentences: `b2val_b3_report.n_sent` (split after . ! ? + whitespace and at newlines, segments with a word character).

| setting | scheme | decoy turns | tokens mean / median | sentences mean / median | turns with a newline | 256-step stop |
|---|---|---|---|---|---|---|
| dd8 | B2 | 3824 | 60.27 / 28.0 | 2.29 / 1.0 | 0 (0.00%) | – |
| dd8 | B2-ref | 3824 | 63.53 / 31.0 | 2.42 / 1.0 | 0 (0.00%) | – |
| dd8 | B2-Liu | 3792 | 28.31 / 23.0 | 2.04 / 2.0 | 1508 (39.77%) | 27 (0.71%) |
| dd10 | B2 | 3220 | 60.79 / 28.0 | 2.31 / 1.0 | 0 (0.00%) | – |
| dd10 | B2-ref | 3220 | 63.69 / 32.0 | 2.44 / 1.0 | 0 (0.00%) | – |
| dd10 | B2-Liu | 3170 | 27.70 / 23.0 | 2.05 / 2.0 | 1295 (40.85%) | 21 (0.66%) |

## 3. Distinguishing attack: ROC-AUC and Adv (TPR − FPR at 0.5), 95% bootstrap CI

B2 = outputs/b2_fix/security, B2-Ref = outputs/b2_ref/eval/security_full (both vs the raw genuine text). B2-Liu rows: genuine side = raw genuine text (`security_raw`) or the correct-key decryptions as returned (`security_ck`).

| turns | scheme / genuine side | n (genuine / decoy) | attacker | ROC-AUC | Adv |
|---|---|---|---|---|---|
| 8 | B2 | 478 / 478 | A_stat | 0.999 [0.997, 1.000] | 0.992 [0.983, 0.998] |
| 8 | B2 | 478 / 478 | A_PPL | 0.982 [0.972, 0.990] | 0.897 [0.870, 0.927] |
| 8 | B2 | 478 / 478 | A_DTE | 0.988 [0.981, 0.994] | 0.918 [0.893, 0.942] |
| 8 | B2-ref | 478 / 478 | A_stat | 1.000 [0.999, 1.000] | 0.992 [0.983, 0.998] |
| 8 | B2-ref | 478 / 478 | A_PPL | 0.979 [0.969, 0.988] | 0.900 [0.872, 0.925] |
| 8 | B2-ref | 478 / 478 | A_DTE | 0.989 [0.982, 0.994] | 0.908 [0.881, 0.934] |
| 8 | B2-Liu (genuine = raw text) | 474 / 474 | A_stat | 0.999 [0.998, 1.000] | 0.992 [0.983, 0.998] |
| 8 | B2-Liu (genuine = raw text) | 474 / 474 | A_PPL | 0.917 [0.895, 0.940] | 0.821 [0.785, 0.857] |
| 8 | B2-Liu (genuine = raw text) | 474 / 474 | A_DTE | 0.947 [0.934, 0.961] | 0.764 [0.723, 0.805] |
| 8 | B2-Liu (genuine = correct-key decryptions) | 474 / 474 | A_stat | 0.996 [0.993, 0.999] | 0.956 [0.937, 0.974] |
| 8 | B2-Liu (genuine = correct-key decryptions) | 474 / 474 | A_PPL | 0.968 [0.958, 0.978] | 0.867 [0.838, 0.897] |
| 8 | B2-Liu (genuine = correct-key decryptions) | 474 / 474 | A_DTE | 0.921 [0.903, 0.938] | 0.722 [0.676, 0.765] |
| 10 | B2 | 322 / 322 | A_stat | 1.000 [1.000, 1.000] | 0.991 [0.978, 1.000] |
| 10 | B2 | 322 / 322 | A_PPL | 0.991 [0.985, 0.995] | 0.925 [0.896, 0.954] |
| 10 | B2 | 322 / 322 | A_DTE | 0.997 [0.994, 0.999] | 0.947 [0.923, 0.971] |
| 10 | B2-ref | 322 / 322 | A_stat | 1.000 [0.999, 1.000] | 0.991 [0.978, 1.000] |
| 10 | B2-ref | 322 / 322 | A_PPL | 0.992 [0.985, 0.997] | 0.929 [0.899, 0.957] |
| 10 | B2-ref | 322 / 322 | A_DTE | 0.996 [0.992, 0.999] | 0.944 [0.916, 0.968] |
| 10 | B2-Liu (genuine = raw text) | 317 / 317 | A_stat | 0.997 [0.990, 1.000] | 0.994 [0.984, 1.000] |
| 10 | B2-Liu (genuine = raw text) | 317 / 317 | A_PPL | 0.930 [0.903, 0.955] | 0.868 [0.828, 0.905] |
| 10 | B2-Liu (genuine = raw text) | 317 / 317 | A_DTE | 0.957 [0.942, 0.971] | 0.770 [0.719, 0.820] |
| 10 | B2-Liu (genuine = correct-key decryptions) | 317 / 317 | A_stat | 0.997 [0.994, 0.999] | 0.950 [0.925, 0.972] |
| 10 | B2-Liu (genuine = correct-key decryptions) | 317 / 317 | A_PPL | 0.975 [0.964, 0.985] | 0.883 [0.846, 0.918] |
| 10 | B2-Liu (genuine = correct-key decryptions) | 317 / 317 | A_DTE | 0.939 [0.920, 0.957] | 0.763 [0.715, 0.812] |

### A_KL (eval_security S3: unigram [a-z']+, add-one smoothing; 1000 label permutations)

| turns | scheme / genuine side | KL(genuine ‖ decoy) bits | null 95th | p | KL − null95 | KL(decoy ‖ genuine) | null 95th  | p  |
|---|---|---|---|---|---|---|---|---|
| 8 | B2 | 0.525 | 0.201 | 0.0010 | 0.324 | 0.550 | 0.201 | 0.0010 |
| 8 | B2-ref | 0.507 | 0.197 | 0.0010 | 0.310 | 0.532 | 0.197 | 0.0010 |
| 8 | B2-Liu (genuine = raw text) | 0.658 | 0.221 | 0.0010 | 0.437 | 0.632 | 0.222 | 0.0010 |
| 8 | B2-Liu (genuine = correct-key decryptions) | 1.035 | 0.288 | 0.0010 | 0.747 | 0.973 | 0.288 | 0.0010 |
| 10 | B2 | 0.525 | 0.215 | 0.0010 | 0.310 | 0.541 | 0.214 | 0.0010 |
| 10 | B2-ref | 0.497 | 0.209 | 0.0010 | 0.288 | 0.518 | 0.209 | 0.0010 |
| 10 | B2-Liu (genuine = raw text) | 0.667 | 0.219 | 0.0010 | 0.448 | 0.618 | 0.219 | 0.0010 |
| 10 | B2-Liu (genuine = correct-key decryptions) | 1.089 | 0.309 | 0.0010 | 0.780 | 0.977 | 0.309 | 0.0010 |

### A_DTE inputs (B2's S4 function)

| turns | B2-Liu genuine side | bits/msg genuine | bits/msg decoy | fallback tokens genuine / decoy |
|---|---|---|---|---|
| 8 | raw | 78.848 | 141.217 | 0 / 62 |
| 8 | ck | 112.489 | 141.217 | 84 / 62 |
| 10 | raw | 77.287 | 139.867 | 0 / 42 |
| 10 | ck | 110.997 | 139.867 | 67 / 42 |

Reproduction check, A1–A4 rows of both B2-Liu runs vs outputs/b2_fix/security/distinguish.csv (max abs diff): raw, 8 turns (12 rows): point estimates 0, CI bounds 0; raw, 10 turns (12 rows): point estimates 0, CI bounds 0.00353; ck, 8 turns (12 rows): point estimates 0, CI bounds 0; ck, 10 turns (12 rows): point estimates 0, CI bounds 0.00353. eval_security draws the AUC / accuracy CIs of all rows from one shared generator in the order (8 turns: A1–A4, B2; 10 turns: A1–A4, B2); B2's smaller n after D3 changes the number of draws at 8 turns, so the CI bounds of the later 10-turn rows shift.

## 4. Key guessing (N = 100 candidates per ciphertext)

B2-Liu: 100 dialogues, `random.Random(42).sample` of the 322 with ≥ 10 turns; for each, its own ciphertext decrypted under the correct key (cand 0), the item-2 decoy key (cand 1) and 98 further wrong keys (own bit stream per key, `kg.json`); 8 turns = the first 8 turns of the same decryptions (except cand 1 = the dd8 decoy). Fit: grouped_oof on all genuine/decoy pairs of the setting; ranks by P(real), ties against the attacker. B2 / B2-ref: eval_security's built-in key guessing (each of the 478 / 322 genuine dialogues against 99 decoys drawn from the shared decoy pool), no CI. Random guessing: S@1 0.010, S@10 0.100, MRR 0.052.

| turns | attacker | scheme / genuine side | n | S@1 | S@10 | MRR |
|---|---|---|---|---|---|---|
| 8 | A_stat | B2 (shared pool) | 478 | 0.937 | 1.000 | 0.969 |
| 8 | A_stat | B2-ref (shared pool) | 478 | 0.998 | 0.998 | 0.998 |
| 8 | A_stat | B2-Liu (own ciphertext; genuine = correct-key decryptions) | 98 | 0.857 [0.786, 0.918] | 0.990 [0.969, 1.000] | 0.924 [0.883, 0.959] |
| 8 | A_stat | B2-Liu (own ciphertext; genuine = raw text) | 98 | 0.959 [0.918, 0.990] | 1.000 [1.000, 1.000] | 0.978 [0.954, 0.995] |
| 8 | A_PPL | B2 (shared pool) | 478 | 0.305 | 0.977 | 0.551 |
| 8 | A_PPL | B2-ref (shared pool) | 478 | 0.220 | 0.981 | 0.487 |
| 8 | A_PPL | B2-Liu (own ciphertext; genuine = correct-key decryptions) | 98 | 0.418 [0.326, 0.520] | 0.939 [0.888, 0.980] | 0.538 [0.464, 0.618] |
| 8 | A_PPL | B2-Liu (own ciphertext; genuine = raw text) | 98 | 0.000 [0.000, 0.000] | 0.816 [0.745, 0.888] | 0.143 [0.131, 0.155] |
| 8 | A_DTE | B2 (shared pool) | 478 | 0.506 | 0.985 | 0.693 |
| 8 | A_DTE | B2-ref (shared pool) | 478 | 0.542 | 0.992 | 0.720 |
| 8 | A_DTE | B2-Liu (own ciphertext; genuine = correct-key decryptions) | 98 | 0.357 [0.265, 0.449] | 0.827 [0.745, 0.898] | 0.461 [0.390, 0.540] |
| 8 | A_DTE | B2-Liu (own ciphertext; genuine = raw text) | 98 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| 10 | A_stat | B2 (shared pool) | 322 | 0.988 | 1.000 | 0.993 |
| 10 | A_stat | B2-ref (shared pool) | 322 | 0.988 | 1.000 | 0.993 |
| 10 | A_stat | B2-Liu (own ciphertext; genuine = correct-key decryptions) | 98 | 0.867 [0.796, 0.929] | 0.990 [0.969, 1.000] | 0.923 [0.880, 0.962] |
| 10 | A_stat | B2-Liu (own ciphertext; genuine = raw text) | 98 | 0.990 [0.969, 1.000] | 1.000 [1.000, 1.000] | 0.995 [0.985, 1.000] |
| 10 | A_PPL | B2 (shared pool) | 322 | 0.674 | 0.984 | 0.782 |
| 10 | A_PPL | B2-ref (shared pool) | 322 | 0.550 | 0.991 | 0.741 |
| 10 | A_PPL | B2-Liu (own ciphertext; genuine = correct-key decryptions) | 98 | 0.561 [0.469, 0.653] | 0.918 [0.867, 0.969] | 0.651 [0.566, 0.730] |
| 10 | A_PPL | B2-Liu (own ciphertext; genuine = raw text) | 98 | 0.020 [0.000, 0.051] | 0.765 [0.673, 0.847] | 0.158 [0.133, 0.191] |
| 10 | A_DTE | B2 (shared pool) | 322 | 0.823 | 0.997 | 0.895 |
| 10 | A_DTE | B2-ref (shared pool) | 322 | 0.804 | 1.000 | 0.886 |
| 10 | A_DTE | B2-Liu (own ciphertext; genuine = correct-key decryptions) | 98 | 0.469 [0.367, 0.571] | 0.837 [0.765, 0.908] | 0.547 [0.470, 0.629] |
| 10 | A_DTE | B2-Liu (own ciphertext; genuine = raw text) | 98 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

Candidates per subset dialogue (min): 100; fit pairs: 317, 474. Max abs feature difference of cand 0/1 between the key-guessing and the security feature runs (same texts, other batches): ck|dd8 8.8e-05, ck|dd10 7.2e-05, raw|dd8 0.0001, raw|dd10 4.5e-05

## 5. FED (DialoGPT-large, conditional): decoy − genuine, 95% bootstrap CI (* = CI excludes 0)

Genuine side = raw genuine text, reused from outputs/fed_478 / fed_t10 (`--reuse-real`), as for B2. B2-Liu: eval_fed.summarize (rng 42) on the genuine dialogues kept by D3 and the B2-Liu decoys (eval/fed.json); n = genuine / decoy.

| turns | quality | B2 (n = 478 / 478) | B2-ref (n = 478 / 478) | B2-Liu (n = 474 / 474) | B2 (n = 322 / 322) | B2-ref (n = 322 / 322) | B2-Liu (n = 317 / 317) |
|---|---|---|---|---|---|---|---|
| 8 | turn/relevant | +0.692 [+0.633, +0.749]* | +0.775 [+0.716, +0.839]* | +0.293 [+0.245, +0.342]* | – | – | – |
| 8 | turn/understandable | +0.256 [+0.226, +0.285]* | +0.251 [+0.221, +0.281]* | -0.009 [-0.034, +0.015] | – | – | – |
| 8 | turn/correct | +0.715 [+0.644, +0.787]* | +0.810 [+0.738, +0.882]* | +0.357 [+0.302, +0.416]* | – | – | – |
| 8 | turn/fluent | +0.266 [+0.237, +0.293]* | +0.257 [+0.226, +0.286]* | +0.015 [-0.007, +0.037] | – | – | – |
| 8 | dialog/coherent | +0.768 [+0.671, +0.867]* | +0.838 [+0.734, +0.939]* | +0.300 [+0.205, +0.393]* | – | – | – |
| 8 | dialog/error recovery | +1.461 [+1.339, +1.582]* | +1.557 [+1.432, +1.684]* | +0.977 [+0.860, +1.091]* | – | – | – |
| 8 | dialog/depth | +0.691 [+0.582, +0.795]* | +0.781 [+0.680, +0.885]* | +0.271 [+0.179, +0.367]* | – | – | – |
| 8 | dialog/diverse | +0.722 [+0.611, +0.837]* | +0.810 [+0.699, +0.920]* | +0.205 [+0.105, +0.304]* | – | – | – |
| 10 | turn/relevant | – | – | – | +0.836 [+0.768, +0.913]* | +0.839 [+0.773, +0.909]* | +0.425 [+0.365, +0.486]* |
| 10 | turn/understandable | – | – | – | +0.262 [+0.227, +0.294]* | +0.278 [+0.245, +0.312]* | +0.052 [+0.022, +0.083]* |
| 10 | turn/correct | – | – | – | +0.880 [+0.798, +0.966]* | +0.877 [+0.801, +0.958]* | +0.537 [+0.470, +0.605]* |
| 10 | turn/fluent | – | – | – | +0.292 [+0.259, +0.326]* | +0.310 [+0.277, +0.343]* | +0.078 [+0.051, +0.105]* |
| 10 | dialog/coherent | – | – | – | +0.890 [+0.759, +1.020]* | +0.853 [+0.714, +0.980]* | +0.446 [+0.324, +0.567]* |
| 10 | dialog/error recovery | – | – | – | +1.466 [+1.304, +1.634]* | +1.418 [+1.253, +1.585]* | +1.183 [+1.025, +1.334]* |
| 10 | dialog/depth | – | – | – | +0.759 [+0.630, +0.894]* | +0.713 [+0.587, +0.851]* | +0.266 [+0.148, +0.380]* |
| 10 | dialog/diverse | – | – | – | +0.734 [+0.596, +0.875]* | +0.690 [+0.558, +0.819]* | +0.211 [+0.087, +0.333]* |

## 6. Model-free check (eval_dte.decoys flags): rejectable messages and dialogues (%)

Main row: D7 adapter (Liu's own tokenization, status eom = all bits consumed). Literal row: the existing flags as they are (B2's grammar; status ≠ eom for every B2-Liu turn). B2 / B2-ref decoys: their decoy reports; B2 / B2-ref genuine correct-key decryptions: 0.0% (outputs/b2_ref/summary.md).

| turns | set | messages | truncated | non_canonical | non_normalized | empty | rejectable msgs | rejectable dialogues |
|---|---|---|---|---|---|---|---|---|
| 8 | B2 decoys | 3824 | 17.312 | 25.235 | 15.873 | 0.026 | 31.590 | 96.862 |
| 8 | B2-ref decoys | 3824 | 16.893 | 24.817 | 17.207 | 0.026 | 32.244 | 95.188 |
| 8 | B2-Liu decoys, main (Liu tokenization) | 3792 | 0.712 | 5.934 | 41.034 | 0.000 | 42.985 | 98.734 |
| 8 | B2-Liu decoys, literal (existing flags as they are) | 3792 | 100.000 | 100.000 | 41.034 | 0.000 | 100.000 | 100.000 |
| 8 | B2-Liu genuine correct-key decryptions, main (Liu tokenization) | 3792 | 5.802 | 11.023 | 75.686 | 0.000 | 77.004 | 100.000 |
| 8 | B2-Liu genuine correct-key decryptions, literal (existing flags as they are) | 3792 | 100.000 | 100.000 | 75.686 | 0.000 | 100.000 | 100.000 |
| 10 | B2 decoys | 3220 | 17.764 | 25.559 | 16.242 | 0.031 | 32.019 | 98.447 |
| 10 | B2-ref decoys | 3220 | 16.925 | 24.565 | 16.894 | 0.031 | 32.329 | 99.379 |
| 10 | B2-Liu decoys, main (Liu tokenization) | 3170 | 0.662 | 6.120 | 41.830 | 0.000 | 44.164 | 99.369 |
| 10 | B2-Liu decoys, literal (existing flags as they are) | 3170 | 100.000 | 100.000 | 41.830 | 0.000 | 100.000 | 100.000 |
| 10 | B2-Liu genuine correct-key decryptions, main (Liu tokenization) | 3170 | 6.183 | 11.640 | 74.732 | 0.000 | 75.962 | 100.000 |
| 10 | B2-Liu genuine correct-key decryptions, literal (existing flags as they are) | 3170 | 100.000 | 100.000 | 74.732 | 0.000 | 100.000 | 100.000 |

## 7. Length leakage: Spearman correlation per message

B2-Liu: wire bytes = 17 + ceil(L/8) (D4); genuine tokens = Liu tokenization of the genuine text; words = lexical_longrange.tokens. B1: diagnostics.length_leak_spearman_bytes_vs_words (Spearman of message bytes vs words) from outputs/b1(/t10)/report.json. B2: constant 144 bytes per message (undefined).

| turns | messages | B1 ρ(bytes, words) | B2 | B2-Liu ρ(wire bytes, GPT-2 tokens) | B2-Liu ρ(L bits, GPT-2 tokens) | B2-Liu ρ(wire bytes, words) |
|---|---|---|---|---|---|---|
| 8 | 3820 | 0.980 | undefined (constant) | 0.934 | 0.937 | 0.913 |
| 10 | 3215 | 0.979 | undefined (constant) | 0.933 | 0.935 | 0.911 |

## 8. Liu et al.'s metrics: PPL under gpt2-medium and unigram D_KL vs DailyDialog training messages

Code of the Liu-faithful run: `b2val_ours.forward_logits` + `step_stats` NLL (full gpt2-medium softmax given <|endoftext|>), `b2val_report.ppl_block` (mean / median of per-message PPL, corpus PPL), `b2val_report.unigram` / `kl_uni` (lowercase `\w+|[^\w\s]`, add-one smoothing over the joint vocabulary). Reference: 76032 training messages. Token ids: B2-Liu decoys and correct-key decryptions as returned by encode_saac; raw genuine text and B2 / B2-ref decoy texts in Liu's tokenization. Liu-faithful run on Shen's COVID-19 data: PPL mean 44.54, unigram D(decoy‖data) 0.96 bits.

| set | setting | n | excluded (0 tokens) | PPL mean | PPL median | PPL corpus | D(set‖train) nats | D(set‖train) bits | D(train‖set) nats | D(train‖set) bits |
|---|---|---|---|---|---|---|---|---|---|---|
| B2-Liu decoys | dd8 | 3792 | 0 | 71.786 | 35.443 | 21.963 | 1.023 | 1.476 | 0.773 | 1.115 |
| B2-Liu correct-key decryptions | dd8 | 3792 | 0 | 16.717 | 12.948 | 5.126 | 0.206 | 0.298 | 0.159 | 0.229 |
| DailyDialog test (raw genuine) | dd8 | 3792 | 0 | 90.882 | 39.593 | 37.387 | 0.263 | 0.379 | 0.162 | 0.234 |
| B2 decoys | dd8 | 3824 | 0 | 102284.9 | 74.868 | 47.150 | 1.350 | 1.948 | 0.794 | 1.146 |
| B2-ref decoys | dd8 | 3824 | 0 | 97429.4 | 69.455 | 45.580 | 1.277 | 1.842 | 0.760 | 1.097 |
| B2-Liu decoys | dd10 | 3170 | 0 | 61.971 | 35.379 | 22.602 | 1.052 | 1.517 | 0.796 | 1.148 |
| B2-Liu correct-key decryptions | dd10 | 3170 | 0 | 16.598 | 12.915 | 4.947 | 0.226 | 0.326 | 0.171 | 0.246 |
| DailyDialog test (raw genuine) | dd10 | 3170 | 0 | 87.041 | 39.971 | 37.039 | 0.319 | 0.460 | 0.195 | 0.282 |
| B2 decoys | dd10 | 3220 | 0 | 148259.1 | 74.725 | 47.311 | 1.393 | 2.009 | 0.831 | 1.199 |
| B2-ref decoys | dd10 | 3220 | 0 | 86509.8 | 68.306 | 44.997 | 1.312 | 1.893 | 0.782 | 1.128 |

## Provenance, commands, runtime

- Inputs: data/processed/dialogs_test.jsonl (FED orders outputs/fed_478, outputs/fed_t10); outputs/b2_liu/inputs (prep), encode/, aes/, decrypt/, decoys/{dd8,dd10}/, kg/shard{0,1}_of2/, fed8/, fed10/, eval/.
- Comparison rows: outputs/b2_fix/{security, fed8, fed10, decoys}, outputs/genuine_check/genuine_flags.csv, outputs/b2_ref/{eval/security_full, l1, l2, l3/genuine}, outputs/b1(/t10)/report.json.

```
bash scripts/b2liu_lanes.sh g     # prep, encode, AES, decrypt, decoys dd8 / dd10, key guessing shard 0/2
bash scripts/b2liu_lanes.sh k     # key guessing shard 1/2
bash scripts/b2liu_lanes.sh f8    # FED 8 turns
bash scripts/b2liu_lanes.sh f10   # FED 10 turns
python scripts/b2liu_eval.py flags && python scripts/b2liu_eval.py features && python scripts/b2liu_eval.py security
python scripts/b2liu_eval.py kg && python scripts/b2liu_eval.py liu && python scripts/b2liu_eval.py lengths
python scripts/b2liu_eval.py fed
python scripts/b2liu_report.py
```

- f10: done fed10 in 93 min
- f8: done fed8 in 89 min
- g: done prep in 0 min
- g: done encode in 16 min
- g: done aes in 0 min
- g: done decrypt in 75 min
- g: done dd8 in 43 min
- g: done dd10 in 59 min
- g: done kg0 in 492 min
- k: done kg1 in 543 min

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


## Regression check (2026-11-21)

| check | result |
|---|---|
| scripts/test_b1.py (log: outputs/b2_liu/regression/test_b1.log) | all B1 tests passed (exit 0, 10 s) |
| DailyDialog exact recovery, 5 test dialogs, A1–A4 (Qwen2.5-0.5B + lora_base_r16_lr0.0001, 1024-bit seed; same command as outputs/b2_ref/regression/recovery_a; outputs/b2_liu/regression/recovery_a) | 59 messages per variant, exact recovery 100.0% for A1, A2, A3, A4; overflow 0, out of support 0; cross-process identical 1.0 each (444 s) |
| .venv pip freeze vs outputs/b2_liu/env/pip_freeze_venv_before.txt | identical (123 lines) |
| .venv-stegatext pip freeze vs outputs/b2_liu/env/pip_freeze_venv_stegatext_before.txt | identical (26 lines) |
| StegaText clone (data/processed/stegatext/StegaText) | clean, HEAD 125f1b23b2ff0316320ad5aa3a7db1f029129a1d |
| git status | only untracked new paths: outputs/b2_liu/, scripts/b2liu_aes.py, b2liu_eval.py, b2liu_fed_after_kg.sh, b2liu_lanes.sh, b2liu_official.py, b2liu_prep.py, b2liu_report.py; scripts/b2ref_lanes.sh was already untracked before this run; no tracked file modified |

Command for the recovery check:

```
python scripts/eval_dte.py --model Qwen/Qwen2.5-0.5B --adapter outputs/runs/lora_base_r16_lr0.0001 --split test --n-dialogs 5 --variants A1,A2,A3,A4 --decoy-variants "" --xproc-variants A1,A2,A3,A4 --seed-bits 1024 --out outputs/b2_liu/regression/recovery_a
```

