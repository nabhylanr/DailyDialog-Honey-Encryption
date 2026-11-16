# Model-free check on genuine conversations (false-rejection rate)

Genuine = plaintext as returned by correct-key decryption. Per-turn flags are those of the decoys, computed by the same code (scripts/eval_dte.py decoys() called with the stored correct-key decryptions; B1: scripts/b1_decoys.py flags()). A dialogue is rejectable if any checked turn is. Messages that could not be encrypted never reach the check and are not counted as passes.

- False-rejection rate (FRR) = rejectable dialogues / fully encrypted dialogues; pass rate (fully encrypted) = 100 − FRR.
- Overall pass rate = fully encrypted dialogues with no flagged turn / all dialogues of the test set (dialogues not fully encrypted count as failures).
- Decoy − genuine = decoy rejectable dialogues (decoy file value) − FRR, in percentage points.

## Main table

| setting | scheme | dialogues | messages | not encrypted msgs | dialogues with ≥1 not encrypted | fully encrypted dialogues | messages checked | rejectable msgs (%) | rejectable dialogues (fully encrypted) | FRR (%) | pass rate, fully encrypted (%) | overall pass rate (%) | exact recovery | decoy rejectable (file, %) | decoy (paper, %) | decoy − genuine (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DailyDialog, 8 turns | V4 | 3 | 24 | 0 | 0 | 3 | 24 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 24/24 | 4.393 | 4.4 | +4.4 |
| DailyDialog, 8 turns | B1 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 0.000 | 0.0 | +0.0 |
| DailyDialog, 8 turns | B2 | 3 | 24 | 1 | 1 | 2 | 23 | 0 (0.0) | 0 | 0.0 | 100.0 | 66.7 | 23/23 | 96.862 | 96.9 | +96.9 |
| DailyDialog, 10 turns | V4 | 2 | 20 | 0 | 0 | 2 | 20 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 20/20 | 5.590 | 5.6 | +5.6 |
| DailyDialog, 10 turns | B1 | 322 | 3220 | 0 | 0 | 322 | 3220 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3220/3220 | 0.000 | 0.0 | +0.0 |
| DailyDialog, 10 turns | B2 | 2 | 20 | 0 | 0 | 2 | 20 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 20/20 | 98.447 | 98.4 | +98.4 |
| CORD-19, sequence (8 sentences) | V1 | 3 | 24 | 0 | 0 | 3 | 24 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 24/24 | 36.600 | – | +36.6 |
| CORD-19, sequence (8 sentences) | B2 | 3 | 24 | 9 | 3 | 0 | 15 | 0 (0.0) | 0 | nan | nan | 0.0 | 15/15 | 96.900 | – | +nan |
| CORD-19, single message | V1 | 3 | 3 | 0 | 0 | 3 | 3 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3/3 | 5.500 | – | +5.5 |
| CORD-19, single message | B2 | 3 | 3 | 1 | 1 | 2 | 2 | 0 (0.0) | 0 | 0.0 | 100.0 | 66.7 | 2/2 | 30.600 | – | +30.6 |

Flags of B1: non-normalized, empty, [unk] (no truncated / non-canonical).

## Not encrypted (never reach the check)

| setting | scheme | SAAC out-of-support | capacity > 1024 bits (seed exhausted) | capacity > 1024 bits (empty interval) | > 256 tokens | other (message_ids error) | not reached (after the first failure) | any other | total messages | dialogues with ≥ 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| DailyDialog, 8 turns | V4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 8 turns | B1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 8 turns | B2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| DailyDialog, 10 turns | V4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 10 turns | B1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 10 turns | B2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CORD-19, sequence (8 sentences) | V1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CORD-19, sequence (8 sentences) | B2 | 9 | 0 | 0 | 0 | 0 | 0 | 0 | 9 | 3 |
| CORD-19, single message | V1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CORD-19, single message | B2 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |

## Partially encrypted dialogues (own row, never counted as passes)

| setting | scheme | partial dialogues | of which with a flagged checked turn | checked messages in them |
|---|---|---|---|---|
| DailyDialog, 8 turns | B2 | 1 | 0 | 7 |
| CORD-19, sequence (8 sentences) | B2 | 3 | 0 | 15 |
| CORD-19, single message | B2 | 1 | 0 | 0 |

## Flags on checked genuine messages: count (% of checked)

| setting | scheme | checked | truncated | non-canonical | non-normalized | empty | [unk] | messages with > 1 flag | rejectable |
|---|---|---|---|---|---|---|---|---|---|
| DailyDialog, 8 turns | V4 | 24 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 8 turns | B1 | 3824 | – | – | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 | 0 |
| DailyDialog, 8 turns | B2 | 23 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 10 turns | V4 | 20 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 10 turns | B1 | 3220 | – | – | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 | 0 |
| DailyDialog, 10 turns | B2 | 20 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, sequence (8 sentences) | V1 | 24 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, sequence (8 sentences) | B2 | 15 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, single message | V1 | 3 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, single message | B2 | 2 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |

## Exact recovery mismatches (correct-key decryption ≠ plaintext)

None.

## Decoy values: files vs paper

All paper values listed equal the file values rounded to one decimal.

Sources: outputs/b1/report.json (decoy.dialog_rejectable_pct); outputs/b1/t10/report.json (decoy.dialog_rejectable_pct); outputs/b2_fix/cord19/summary.md (Rejectable items); outputs/b2_fix/cord19/summary.md (Rejectable sequences); outputs/b2_fix/decoys/dd10/report.json (decoy.dialog_rejectable_pct); outputs/b2_fix/decoys/dd8/report.json (decoy.dialog_rejectable_pct); outputs/temperature/decoys_a/A1/report.json (decoy.dialog_rejectable_pct); outputs/temperature/decoys_a/A2/report.json (decoy.dialog_rejectable_pct); outputs/temperature/decoys_a/A3/report.json (decoy.dialog_rejectable_pct); outputs/temperature/decoys_a/A4/report.json (decoy.dialog_rejectable_pct); outputs/temperature/t10/decoys_a/A1/report.json (decoy.dialog_rejectable_pct); outputs/temperature/t10/decoys_a/A2/report.json (decoy.dialog_rejectable_pct); outputs/temperature/t10/decoys_a/A3/report.json (decoy.dialog_rejectable_pct); outputs/temperature/t10/decoys_a/A4/report.json (decoy.dialog_rejectable_pct)

## Failing genuine messages (up to 10 per scheme and setting)

None: no checked genuine message is flagged.

## Sanity: imported flag code on 20 saved decoys per scheme (re-decoded from their seeds; B1: saved text)

| job | setting | decoy dir | dialogs | messages | flags identical | texts identical (dialogs) |
|---|---|---|---|---|---|---|
| dd_B1 | dd8 | outputs\b1 | 20 | 160 | 160/160 | – (text input) |
| dd_B1 | dd10 | outputs\b1\t10 | 20 | 200 | 200/200 | – (text input) |
| dd_A4 | dd8 | outputs\temperature\decoys_a\A4 | 3 | 24 | 24/24 | 3 |
| dd_A4 | dd10 | outputs\temperature\t10\decoys_a\A4 | 3 | 30 | 30/30 | 3 |
| dd_B2 | dd8 | outputs\b2_fix\decoys\dd8 | 3 | 24 | 24/24 | 3 |
| dd_B2 | dd10 | outputs\b2_fix\decoys\dd10 | 3 | 30 | 30/30 | 3 |
| cord19_A1 | seq8 | outputs\cord19\decoys\A1 | 3 | 24 | 24/24 | 3 |
| cord19_A1 | single | outputs\cord19\decoys_single\A1 | 3 | 3 | 3/3 | 3 |
| cord19_B2 | seq8 | outputs\b2_fix\decoys\cord19_seq\B2 | 3 | 24 | 24/24 | 3 |
| cord19_B2 | single | outputs\b2_fix\decoys\cord19_single\B2 | 3 | 3 | 3/3 | 3 |

## Shortcut check (DailyDialog V schemes): 5 of the 322 dialogues encrypted directly at 8 turns vs the first 8 turns of the 10-turn run (decrypted text, ids, status, all flags)

| job | dialogues | messages | identical |
|---|---|---|---|
| dd_A4 | test-00651, test-00023 | 16 | True |

## B1 decryptions

Source: outputs/b1{,/t10}/progress.jsonl, candidate 0 = correct-key decryption (batch 1, as at encryption). outputs/b1/real_b1.jsonl holds the B1-normalized plaintext, not the decryption; it is used as the reference.

| setting | dialogues | messages | candidate 0 = real_b1 (dialogues) | round_trip true (messages) |
|---|---|---|---|---|
| dd8 | 478 | 3824 | 478 | 3824 |
| dd10 | 322 | 3220 | 322 | 3220 |

## Settings and data

| job | model | adapter | T | seed bits | SAAC δ | top-k | encoding | minutes (enc/dec) | minutes (total) |
|---|---|---|---|---|---|---|---|---|---|
| dd_B1 | ELECTRA-base generator, K = 5 (stored run) | – | – | – | – | – | stored | – | 0.0 |
| dd_A4 | Qwen/Qwen2.5-0.5B | outputs/runs/lora_base_r16_lr0.0001 | 0.922 | 1024 | – | 50 | encode_prefix / decode_dialog | 0.5 | 1.1 |
| dd_B2 | gpt2-medium | – | 1.0 | 1024 | 0.01 | 50 | per message | 0.5 | 2.1 |
| cord19_A1 | Qwen/Qwen2.5-0.5B | outputs/cord19/runs/lora_r16_lr0.0001 | 0.9655823987016035 | 1024 | – | 50 | encode_prefix / decode_dialog | 0.8 | 1.3 |
| cord19_B2 | gpt2-medium | – | 1.0 | 1024 | 0.01 | 50 | per message | 0.5 | 1.2 |

- DailyDialog: the 478 test dialogues with ≥ 8 turns (real ids of outputs/fed_478/scores_conditional.csv), text from data/processed/dialogs_test.jsonl; 10 turns: the 322 with ≥ 10 turns (all inside the 478). V schemes encrypt the 322 at 10 turns and use their first 8 turns for the 8-turn setting; the other 156 are encrypted at 8 turns.
- CORD-19: data/processed/cord19/dialogs_test.jsonl (478 abstracts × 8 sentences) and single_test.jsonl (1,000 sentences); T* from outputs/cord19/seed_bits.json.
- k = 2, max entities 10, spaCy extractor, max 256 tokens, precision 32, min range 16 bits, rng seed 42 (seed choice inside the interval only).
- Lane runtimes: outputs/genuine_check/<lane>/logs/lane.log.

## Commands

```
bash scripts/genuine_check_lanes.sh dd     # B1, DailyDialog A1-A4, B2
bash scripts/genuine_check_lanes.sh c19a   # CORD-19 A1, A2
bash scripts/genuine_check_lanes.sh c19b   # CORD-19 A4, B2
python scripts/genuine_check_report.py
```

| lane | start | end |
|---|---|---|
