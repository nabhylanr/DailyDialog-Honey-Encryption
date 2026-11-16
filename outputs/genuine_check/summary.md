# Model-free check on genuine conversations (false-rejection rate)

Genuine = plaintext as returned by correct-key decryption. Per-turn flags are those of the decoys, computed by the same code (scripts/eval_dte.py decoys() called with the stored correct-key decryptions; B1: scripts/b1_decoys.py flags()). A dialogue is rejectable if any checked turn is. Messages that could not be encrypted never reach the check and are not counted as passes.

- False-rejection rate (FRR) = rejectable dialogues / fully encrypted dialogues; pass rate (fully encrypted) = 100 − FRR.
- Overall pass rate = fully encrypted dialogues with no flagged turn / all dialogues of the test set (dialogues not fully encrypted count as failures).
- Decoy − genuine = decoy rejectable dialogues (decoy file value) − FRR, in percentage points.

## Main table

| setting | scheme | dialogues | messages | not encrypted msgs | dialogues with ≥1 not encrypted | fully encrypted dialogues | messages checked | rejectable msgs (%) | rejectable dialogues (fully encrypted) | FRR (%) | pass rate, fully encrypted (%) | overall pass rate (%) | exact recovery | decoy rejectable (file, %) | decoy (paper, %) | decoy − genuine (pp) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DailyDialog, 8 turns | V1 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 5.858 | 5.9 | +5.9 |
| DailyDialog, 8 turns | V2 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 3.766 | 3.8 | +3.8 |
| DailyDialog, 8 turns | V3 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 4.184 | 4.2 | +4.2 |
| DailyDialog, 8 turns | V4 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 4.393 | 4.4 | +4.4 |
| DailyDialog, 8 turns | B1 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 0.000 | 0.0 | +0.0 |
| DailyDialog, 8 turns | B2 | 478 | 3824 | 158 | 127 | 351 | 3666 | 0 (0.0) | 0 | 0.0 | 100.0 | 73.4 | 3666/3666 | 96.862 | 96.9 | +96.9 |
| DailyDialog, 10 turns | V1 | 322 | 3220 | 0 | 0 | 322 | 3220 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3220/3220 | 8.075 | 8.1 | +8.1 |
| DailyDialog, 10 turns | V2 | 322 | 3220 | 0 | 0 | 322 | 3220 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3220/3220 | 4.969 | 5.0 | +5.0 |
| DailyDialog, 10 turns | V3 | 322 | 3220 | 0 | 0 | 322 | 3220 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3220/3220 | 6.832 | 6.8 | +6.8 |
| DailyDialog, 10 turns | V4 | 322 | 3220 | 0 | 0 | 322 | 3220 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3220/3220 | 5.590 | 5.6 | +5.6 |
| DailyDialog, 10 turns | B1 | 322 | 3220 | 0 | 0 | 322 | 3220 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3220/3220 | 0.000 | 0.0 | +0.0 |
| DailyDialog, 10 turns | B2 | 322 | 3220 | 121 | 92 | 230 | 3099 | 0 (0.0) | 0 | 0.0 | 100.0 | 71.4 | 3099/3099 | 98.447 | 98.4 | +98.4 |
| CORD-19, sequence (8 sentences) | V1 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 36.600 | – | +36.6 |
| CORD-19, sequence (8 sentences) | V2 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 22.800 | – | +22.8 |
| CORD-19, sequence (8 sentences) | V4 | 478 | 3824 | 0 | 0 | 478 | 3824 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 3824/3824 | 24.500 | 24.5 | +24.5 |
| CORD-19, sequence (8 sentences) | B2 | 478 | 3824 | 933 | 423 | 55 | 2891 | 0 (0.0) | 0 | 0.0 | 100.0 | 11.5 | 2891/2891 | 96.900 | – | +96.9 |
| CORD-19, single message | V1 | 1000 | 1000 | 0 | 0 | 1000 | 1000 | 0 (0.0) | 0 | 0.0 | 100.0 | 100.0 | 1000/1000 | 5.500 | – | +5.5 |
| CORD-19, single message | B2 | 1000 | 1000 | 301 | 301 | 699 | 699 | 0 (0.0) | 0 | 0.0 | 100.0 | 69.9 | 699/699 | 30.600 | – | +30.6 |

Flags of B1: non-normalized, empty, [unk] (no truncated / non-canonical).

## Not encrypted (never reach the check)

| setting | scheme | SAAC out-of-support | capacity > 1024 bits (seed exhausted) | capacity > 1024 bits (empty interval) | > 256 tokens | other (message_ids error) | not reached (after the first failure) | any other | total messages | dialogues with ≥ 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| DailyDialog, 8 turns | V1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 8 turns | V2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 8 turns | V3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 8 turns | V4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 8 turns | B1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 8 turns | B2 | 158 | 0 | 0 | 0 | 0 | 0 | 0 | 158 | 127 |
| DailyDialog, 10 turns | V1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 10 turns | V2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 10 turns | V3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 10 turns | V4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 10 turns | B1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| DailyDialog, 10 turns | B2 | 121 | 0 | 0 | 0 | 0 | 0 | 0 | 121 | 92 |
| CORD-19, sequence (8 sentences) | V1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CORD-19, sequence (8 sentences) | V2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CORD-19, sequence (8 sentences) | V4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CORD-19, sequence (8 sentences) | B2 | 933 | 0 | 0 | 0 | 0 | 0 | 0 | 933 | 423 |
| CORD-19, single message | V1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CORD-19, single message | B2 | 301 | 0 | 0 | 0 | 0 | 0 | 0 | 301 | 301 |

## Partially encrypted dialogues (own row, never counted as passes)

| setting | scheme | partial dialogues | of which with a flagged checked turn | checked messages in them |
|---|---|---|---|---|
| DailyDialog, 8 turns | B2 | 127 | 0 | 858 |
| DailyDialog, 10 turns | B2 | 92 | 0 | 799 |
| CORD-19, sequence (8 sentences) | B2 | 423 | 0 | 2451 |
| CORD-19, single message | B2 | 301 | 0 | 0 |

## Flags on checked genuine messages: count (% of checked)

| setting | scheme | checked | truncated | non-canonical | non-normalized | empty | [unk] | messages with > 1 flag | rejectable |
|---|---|---|---|---|---|---|---|---|---|
| DailyDialog, 8 turns | V1 | 3824 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 8 turns | V2 | 3824 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 8 turns | V3 | 3824 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 8 turns | V4 | 3824 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 8 turns | B1 | 3824 | – | – | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 | 0 |
| DailyDialog, 8 turns | B2 | 3666 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 10 turns | V1 | 3220 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 10 turns | V2 | 3220 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 10 turns | V3 | 3220 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 10 turns | V4 | 3220 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| DailyDialog, 10 turns | B1 | 3220 | – | – | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 | 0 |
| DailyDialog, 10 turns | B2 | 3099 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, sequence (8 sentences) | V1 | 3824 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, sequence (8 sentences) | V2 | 3824 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, sequence (8 sentences) | V4 | 3824 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, sequence (8 sentences) | B2 | 2891 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, single message | V1 | 1000 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |
| CORD-19, single message | B2 | 699 | 0 (0.0) | 0 (0.0) | 0 (0.0) | 0 (0.0) | – | 0 | 0 |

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
| dd_A1 | dd8 | outputs\temperature\decoys_a\A1 | 20 | 160 | 160/160 | 20 |
| dd_A1 | dd10 | outputs\temperature\t10\decoys_a\A1 | 20 | 200 | 200/200 | 20 |
| dd_A2 | dd8 | outputs\temperature\decoys_a\A2 | 20 | 160 | 160/160 | 20 |
| dd_A2 | dd10 | outputs\temperature\t10\decoys_a\A2 | 20 | 200 | 200/200 | 20 |
| dd_A3 | dd8 | outputs\temperature\decoys_a\A3 | 20 | 160 | 160/160 | 20 |
| dd_A3 | dd10 | outputs\temperature\t10\decoys_a\A3 | 20 | 200 | 200/200 | 20 |
| dd_A4 | dd8 | outputs\temperature\decoys_a\A4 | 20 | 160 | 160/160 | 20 |
| dd_A4 | dd10 | outputs\temperature\t10\decoys_a\A4 | 20 | 200 | 200/200 | 20 |
| dd_B2 | dd8 | outputs\b2_fix\decoys\dd8 | 20 | 160 | 160/160 | 20 |
| dd_B2 | dd10 | outputs\b2_fix\decoys\dd10 | 20 | 200 | 200/200 | 20 |
| cord19_A1 | seq8 | outputs\cord19\decoys\A1 | 20 | 160 | 160/160 | 20 |
| cord19_A1 | single | outputs\cord19\decoys_single\A1 | 20 | 20 | 20/20 | 20 |
| cord19_A2 | seq8 | outputs\cord19\decoys\A2 | 20 | 160 | 160/160 | 20 |
| cord19_A4 | seq8 | outputs\cord19\decoys\A4 | 20 | 160 | 160/160 | 20 |
| cord19_B2 | seq8 | outputs\b2_fix\decoys\cord19_seq\B2 | 20 | 160 | 160/160 | 20 |
| cord19_B2 | single | outputs\b2_fix\decoys\cord19_single\B2 | 20 | 20 | 20/20 | 20 |

## Shortcut check (DailyDialog V schemes): 5 of the 322 dialogues encrypted directly at 8 turns vs the first 8 turns of the 10-turn run (decrypted text, ids, status, all flags)

| job | dialogues | messages | identical |
|---|---|---|---|
| dd_A1 | test-00651, test-00023, test-00786, test-00287, test-00246 | 40 | True |
| dd_A2 | test-00651, test-00023, test-00786, test-00287, test-00246 | 40 | True |
| dd_A3 | test-00651, test-00023, test-00786, test-00287, test-00246 | 40 | True |
| dd_A4 | test-00651, test-00023, test-00786, test-00287, test-00246 | 40 | True |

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
| dd_A1 | Qwen/Qwen2.5-0.5B | outputs/runs/lora_base_r16_lr0.0001 | 0.966 | 1024 | – | 50 | encode_prefix / decode_dialog | 99.2 | 103.4 |
| dd_A2 | Qwen/Qwen2.5-0.5B | outputs/runs/lora_base_r16_lr0.0001 | 0.925 | 1024 | – | 50 | encode_prefix / decode_dialog | 103.6 | 108.1 |
| dd_A3 | Qwen/Qwen2.5-0.5B | outputs/runs/lora_base_r16_lr0.0001 | 0.941 | 1024 | – | 50 | encode_prefix / decode_dialog | 101.4 | 105.2 |
| dd_A4 | Qwen/Qwen2.5-0.5B | outputs/runs/lora_base_r16_lr0.0001 | 0.922 | 1024 | – | 50 | encode_prefix / decode_dialog | 76.5 | 80.0 |
| dd_B2 | gpt2-medium | – | 1.0 | 1024 | 0.01 | 50 | per message | 59.9 | 70.6 |
| cord19_A1 | Qwen/Qwen2.5-0.5B | outputs/cord19/runs/lora_r16_lr0.0001 | 0.9655823987016035 | 1024 | – | 50 | encode_prefix / decode_dialog | 230.5 | 235.0 |
| cord19_A2 | Qwen/Qwen2.5-0.5B | outputs/cord19/runs/lora_r16_lr0.0001 | 0.9248658840125747 | 1024 | – | 50 | encode_prefix / decode_dialog | 155.3 | 158.0 |
| cord19_A4 | Qwen/Qwen2.5-0.5B | outputs/cord19/runs/lora_r16_lr0.0001 | 0.9208110744154314 | 1024 | – | 50 | encode_prefix / decode_dialog | 186.2 | 190.2 |
| cord19_B2 | gpt2-medium | – | 1.0 | 1024 | 0.01 | 50 | per message | 107.3 | 113.1 |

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
| dd | 2026-11-15 23:00:34 | 2026-11-16 06:48:23 |
| c19a | 2026-11-15 23:00:34 | 2026-11-16 05:33:43 |
| c19b | 2026-11-15 23:00:34 | 2026-11-16 04:04:09 |

## Regression check (after all lanes; outputs/genuine_check/regression)

| check | result |
|---|---|
| scripts/test_b1.py | all B1 tests passed (exit 0) |
| DailyDialog exact recovery A1 / A2 / A3 / A4 (5 test dialogues, 59 messages each, 1024-bit seeds) | 100.0 / 100.0 / 100.0 / 100.0 %; fresh process 1.0 / 1.0 / 1.0 / 1.0 |
| .venv pip freeze (123 lines) | identical to outputs/genuine_check/pip_freeze_venv_before.txt |
| git status | untracked only: outputs/genuine_check/, scripts/genuine_check_{run,b1,report}.py, scripts/genuine_check_lanes.sh; no tracked file modified |

genuine_flags.csv: 59,560 rows (one per genuine message of every scheme × setting). Smoke tests (3 dialogues per job type, before the full run): outputs/genuine_check/_smoke, _smoke_report.
