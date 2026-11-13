# B2 special-token fix: old vs new B2 numbers

Fix: src/dte.py MessageVocab excludes tokenizer.all_special_ids and added tokens from the body, terminal and first-token sets. Old = the earlier summaries; new = the same scripts on B2 decoys regenerated with the fixed mask (same seeds and settings), real side reused. Δ = new − old of the point estimate (first number of a cell; for FED cells also of the delta to real). CIs as printed by each summary.

## Proof that the proposed scheme is unchanged

| check | result |
|---|---|
| MessageVocab qwen_body | identical True; 148070 → 148070 ids; removed []; added [] |
| MessageVocab qwen_terminal | identical True; 1109 → 1109 ids; removed []; added [] |
| MessageVocab qwen_first | identical True; 52573 → 52573 ids; removed []; added [] |
| MessageVocab qwen_allowed | identical True; 149179 → 149179 ids; removed []; added [] |
| MessageVocab gpt2_body | identical False; 50252 → 50251 ids; removed [50256]; added [] |
| MessageVocab gpt2_terminal | identical True; 1 → 1 ids; removed []; added [] |
| MessageVocab gpt2_first | identical True; 33135 → 33135 ids; removed []; added [] |
| MessageVocab gpt2_allowed | identical False; 50253 → 50252 ids; removed [50256]; added [] |
| A4 T* decoys (DailyDialog, 8 turns, seed 42, T 0.922), first 20 re-decoded | 20/20 identical to outputs/temperature/decoys_a/A4 |
| exact recovery A1 (5 test dialogs, 59 messages) | 100.0%; fresh process 1.0 |
| exact recovery A2 (5 test dialogs, 59 messages) | 100.0%; fresh process 1.0 |
| exact recovery A3 (5 test dialogs, 59 messages) | 100.0%; fresh process 1.0 |
| exact recovery A4 (5 test dialogs, 59 messages) | 100.0%; fresh process 1.0 |

## Special tokens in the new B2 decoys

| set | dialogs | with special | messages | with special |
|---|---|---|---|---|
| DailyDialog 8 turns | 478 | 0 | 3824 | 0 |
| DailyDialog 10 turns | 322 | 0 | 3220 | 0 |
| CORD-19 sequence | 478 | 0 | 3824 | 0 |
| CORD-19 single | 1000 | 0 | 1000 | 0 |

Strings checked: 22 special/added tokens of GPT-2 and Qwen2.5 plus any "<|...|>". Decoy texts are decoded without skip_special_tokens, so a decoded special id would appear as its literal string.

## DailyDialog 8 turns

### FED (eval_fed.py; old outputs/fed_478)

| table | row | column | old | new | Δ | Δ delta |
|---|---|---|---|---|---|---|
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/interesting | B2 | -2.069 (+0.448 [+0.425, +0.473]) | -2.062 (+0.455 [+0.431, +0.481]) | +0.0070 | +0.0070 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/relevant | B2 | 8.944 (+0.689 [+0.625, +0.748]) | 8.946 (+0.692 [+0.633, +0.749]) | +0.0020 | +0.0030 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/understandable | B2 | 1.467 (+0.254 [+0.226, +0.282]) | 1.469 (+0.256 [+0.226, +0.285]) | +0.0020 | +0.0020 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/coherent | B2 | 8.416 (+0.815 [+0.715, +0.914]) | 8.370 (+0.768 [+0.671, +0.867]) | -0.0460 | -0.0470 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/depth | B2 | 9.423 (+0.717 [+0.612, +0.819]) | 9.397 (+0.691 [+0.582, +0.795]) | -0.0260 | -0.0260 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/diverse | B2 | 10.790 (+0.755 [+0.641, +0.856]) | 10.757 (+0.722 [+0.611, +0.837]) | -0.0330 | -0.0330 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/flexible | B2 | -0.792 (-0.180 [-0.224, -0.137]) | -0.785 (-0.173 [-0.217, -0.130]) | +0.0070 | +0.0070 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/error recovery | B2 | 8.002 (+1.518 [+1.393, +1.641]) | 7.945 (+1.461 [+1.339, +1.582]) | -0.0570 | -0.0570 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/engaging | B2 | -2.985 (+0.387 [+0.355, +0.420]) | -2.963 (+0.409 [+0.375, +0.442]) | +0.0220 | +0.0220 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/specific | B2 | -1.235 (-0.116 [-0.141, -0.090]) | -1.227 (-0.108 [-0.132, -0.082]) | +0.0080 | +0.0080 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/correct | B2 | 9.378 (+0.715 [+0.640, +0.791]) | 9.377 (+0.715 [+0.644, +0.787]) | -0.0010 | +0.0000 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/semantically appropriate | B2 | 1.866 (+0.146 [+0.118, +0.175]) | 1.880 (+0.160 [+0.132, +0.187]) | +0.0140 | +0.0140 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/fluent | B2 | 1.659 (+0.252 [+0.224, +0.279]) | 1.673 (+0.266 [+0.237, +0.293]) | +0.0140 | +0.0140 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/consistent | B2 | 10.933 (+0.699 [+0.602, +0.797]) | 10.881 (+0.646 [+0.543, +0.747]) | -0.0520 | -0.0530 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/likeable | B2 | -2.025 (+0.255 [+0.208, +0.303]) | -2.025 (+0.255 [+0.206, +0.303]) | +0.0000 | +0.0000 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/understand | B2 | 9.293 (+1.346 [+1.234, +1.455]) | 9.238 (+1.291 [+1.180, +1.413]) | -0.0550 | -0.0550 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/informative | B2 | -1.187 (+0.323 [+0.278, +0.370]) | -1.195 (+0.315 [+0.270, +0.359]) | -0.0080 | -0.0080 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/inquisitive | B2 | -1.827 (+0.797 [+0.738, +0.857]) | -1.832 (+0.792 [+0.736, +0.849]) | -0.0050 | -0.0050 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/interesting | B2 | -0.105 (+0.210 [+0.200, +0.221]) | -0.102 (+0.213 [+0.202, +0.224]) | +0.0030 | +0.0030 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/relevant | B2 | 9.764 (+2.562 [+2.438, +2.683]) | 9.839 (+2.638 [+2.515, +2.762]) | +0.0750 | +0.0760 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/understandable | B2 | 0.063 (-0.128 [-0.133, -0.124]) | 0.061 (-0.130 [-0.134, -0.126]) | -0.0020 | -0.0020 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/coherent | B2 | 10.247 (+3.302 [+3.180, +3.432]) | 10.342 (+3.397 [+3.278, +3.516]) | +0.0950 | +0.0950 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/depth | B2 | 10.267 (+3.259 [+3.137, +3.384]) | 10.362 (+3.355 [+3.227, +3.480]) | +0.0950 | +0.0960 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/diverse | B2 | 10.289 (+3.228 [+3.103, +3.352]) | 10.385 (+3.324 [+3.198, +3.451]) | +0.0960 | +0.0960 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/flexible | B2 | -0.022 (+0.023 [+0.020, +0.026]) | -0.022 (+0.023 [+0.020, +0.025]) | +0.0000 | +0.0000 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/error recovery | B2 | 10.236 (+3.386 [+3.266, +3.511]) | 10.331 (+3.481 [+3.359, +3.605]) | +0.0950 | +0.0950 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/engaging | B2 | -0.159 (+0.252 [+0.237, +0.268]) | -0.156 (+0.255 [+0.239, +0.270]) | +0.0030 | +0.0030 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/specific | B2 | -0.068 (+0.113 [+0.108, +0.119]) | -0.066 (+0.116 [+0.110, +0.121]) | +0.0020 | +0.0030 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/correct | B2 | 9.791 (+2.520 [+2.398, +2.652]) | 9.866 (+2.595 [+2.473, +2.720]) | +0.0750 | +0.0750 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/semantically appropriate | B2 | 0.086 (-0.144 [-0.151, -0.137]) | 0.085 (-0.145 [-0.152, -0.138]) | -0.0010 | -0.0010 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | turn/fluent | B2 | 0.073 (-0.140 [-0.145, -0.135]) | 0.072 (-0.142 [-0.147, -0.137]) | -0.0010 | -0.0020 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/consistent | B2 | 10.296 (+3.195 [+3.073, +3.318]) | 10.391 (+3.290 [+3.167, +3.418]) | +0.0950 | +0.0950 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/likeable | B2 | -0.035 (+0.089 [+0.083, +0.094]) | -0.036 (+0.088 [+0.083, +0.094]) | -0.0010 | -0.0010 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/understand | B2 | 10.260 (+3.309 [+3.184, +3.436]) | 10.354 (+3.404 [+3.282, +3.529]) | +0.0940 | +0.0950 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/informative | B2 | -0.017 (+0.081 [+0.079, +0.084]) | -0.016 (+0.081 [+0.079, +0.084]) | +0.0010 | +0.0000 |
| FED (microsoft/DialoGPT-large), 8-turn conversations / Reference implementation: loss of the whole string, context included | dialog/inquisitive | B2 | -0.038 (+0.154 [+0.147, +0.161]) | -0.038 (+0.154 [+0.147, +0.161]) | +0.0000 | +0.0000 |

### Security (eval_security.py; old outputs/security/summary.md)

| table | row | column | old | new | Δ |
|---|---|---|---|---|---|
| Security evaluation: distinguishing and key guessing / 8 turns / Distinguishing (S1, S2, S4) | B2 | S1 AUC | 0.998 [0.995, 1.000] | 0.999 [0.997, 1.000] | +0.0010 |
| Security evaluation: distinguishing and key guessing / 8 turns / Distinguishing (S1, S2, S4) | B2 | S1 accuracy | 0.995 [0.990, 0.999] | 0.996 [0.992, 0.999] | +0.0010 |
| Security evaluation: distinguishing and key guessing / 8 turns / Distinguishing (S1, S2, S4) | B2 | S2 AUC | 0.985 [0.976, 0.992] | 0.982 [0.972, 0.990] | -0.0030 |
| Security evaluation: distinguishing and key guessing / 8 turns / Distinguishing (S1, S2, S4) | B2 | S2 accuracy | 0.956 [0.941, 0.969] | 0.949 [0.934, 0.962] | -0.0070 |
| Security evaluation: distinguishing and key guessing / 8 turns / Distinguishing (S1, S2, S4) | B2 | S4 AUC | 0.990 [0.985, 0.994] | 0.988 [0.981, 0.994] | -0.0020 |
| Security evaluation: distinguishing and key guessing / 8 turns / Distinguishing (S1, S2, S4) | B2 | S4 accuracy | 0.960 [0.947, 0.973] | 0.959 [0.947, 0.972] | -0.0010 |
| Security evaluation: distinguishing and key guessing / 8 turns / S3 divergence (bits) | B2 | KL(real ‖ decoy) | 0.534 | 0.525 | -0.0090 |
| Security evaluation: distinguishing and key guessing / 8 turns / S3 divergence (bits) | B2 | null 95th pct | 0.197 | 0.201 | +0.0040 |
| Security evaluation: distinguishing and key guessing / 8 turns / S3 divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 8 turns / S3 divergence (bits) | B2 | KL(decoy ‖ real) | 0.551 | 0.550 | -0.0010 |
| Security evaluation: distinguishing and key guessing / 8 turns / S3 divergence (bits) | B2 | null 95th pct | 0.196 | 0.201 | +0.0050 |
| Security evaluation: distinguishing and key guessing / 8 turns / S3 divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 8 turns / S3 divergence (bits) | B2 | Noise floor (real vs real) | 0.100 | 0.100 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S1 S@1 | 0.860 | 0.937 | +0.0770 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S1 S@10 | 1.000 | 1.000 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S1 MRR | 0.928 | 0.969 | +0.0410 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S2 S@1 | 0.377 | 0.305 | -0.0720 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S2 S@10 | 0.994 | 0.977 | -0.0170 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S2 MRR | 0.604 | 0.551 | -0.0530 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S4 S@1 | 0.605 | 0.506 | -0.0990 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S4 S@10 | 0.987 | 0.985 | -0.0020 |
| Security evaluation: distinguishing and key guessing / 8 turns / Key guessing (N = 100) | B2 | S4 MRR | 0.747 | 0.693 | -0.0540 |
| Security evaluation: distinguishing and key guessing / 8 turns / Level 0 (model-free): rejectable decoy dialogs (%) | B2 | Rejectable dialogs % | 94.8 | 96.9 | +2.1000 |
| Security evaluation: distinguishing and key guessing / 8 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/msg | 79.24 | 79.23 | -0.0100 |
| Security evaluation: distinguishing and key guessing / 8 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/msg | 323.82 | 327.48 | +3.6600 |
| Security evaluation: distinguishing and key guessing / 8 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/token | 5.188 | 5.187 | -0.0010 |
| Security evaluation: distinguishing and key guessing / 8 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/token | 5.474 | 5.503 | +0.0290 |
| Security evaluation: distinguishing and key guessing / 8 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Fallback tokens (real / decoy) | 0 / 0 | 0 / 0 | +0.0000 |

### Adversarial advantage (old outputs/security/adversarial_advantage.csv, T = 1; new outputs/b2_fix/security/distinguish.csv)

| table | row | column | old | new | Δ |
|---|---|---|---|---|---|
| 8 turns | S1 | auc | 0.998 [0.995, 1.000] | 0.999 [0.997, 1.000] | +0.0009 |
| 8 turns | S1 | ba | 0.995 [0.990, 0.999] | 0.996 [0.991, 0.999] | +0.0010 |
| 8 turns | S1 | adv | 0.990 [0.979, 0.998] | 0.992 [0.983, 0.998] | +0.0021 |
| 8 turns | S1 | adv_max | 0.992 | 0.994 [0.985, 1.000] | +0.0021 |
| 8 turns | S2 | auc | 0.985 [0.976, 0.992] | 0.982 [0.972, 0.990] | -0.0029 |
| 8 turns | S2 | ba | 0.956 [0.942, 0.969] | 0.949 [0.935, 0.963] | -0.0073 |
| 8 turns | S2 | adv | 0.912 [0.885, 0.937] | 0.897 [0.870, 0.927] | -0.0146 |
| 8 turns | S2 | adv_max | 0.914 | 0.910 [0.891, 0.939] | -0.0042 |
| 8 turns | S4 | auc | 0.990 [0.984, 0.994] | 0.988 [0.981, 0.994] | -0.0019 |
| 8 turns | S4 | ba | 0.960 [0.948, 0.972] | 0.959 [0.947, 0.971] | -0.0010 |
| 8 turns | S4 | adv | 0.921 [0.895, 0.944] | 0.918 [0.893, 0.942] | -0.0021 |
| 8 turns | S4 | adv_max | 0.925 | 0.921 [0.898, 0.945] | -0.0042 |

### Lexical long-range (lexical_longrange.py; old outputs/length_analysis/lexical.md)

| table | row | column | old | new | Δ |
|---|---|---|---|---|---|
| Lexical long-range measures (exploratory) / 8 turns | adj | B2 | 0.076 | 0.075 | -0.0010 |
| Lexical long-range measures (exploratory) / 8 turns | lr_any | B2 | 0.194 | 0.195 | +0.0010 |
| Lexical long-range measures (exploratory) / 8 turns | lr_share | B2 | 0.016 | 0.015 | -0.0010 |
| Lexical long-range measures (exploratory) / 8 turns | words | B2 | 38.672 | 38.988 | +0.3160 |
| Lexical long-range measures (exploratory) / 8 turns | distinct_1 | B2 | 0.719 | 0.717 | -0.0020 |
| Lexical long-range measures (exploratory) / 8 turns | distinct_2 | B2 | 0.962 | 0.957 | -0.0050 |
| Lexical long-range measures (exploratory) / 8 turns | question | B2 | 0.015 | 0.018 | +0.0030 |

### B1 comparison rows (eval_b1.py; old outputs/b1/summary.md, new outputs/b2_fix/b1/summary.md)

| table | row | column | old | new | Δ | Δ delta |
|---|---|---|---|---|---|---|
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_stat (S1) AUC | 0.998 [0.995, 1.000] | 0.999 [0.997, 1.000] | +0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_stat accuracy | 0.995 [0.990, 0.999] | 0.996 [0.992, 0.999] | +0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_PPL (S2) AUC | 0.985 [0.975, 0.992] | 0.982 [0.971, 0.990] | -0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_PPL accuracy | 0.956 [0.944, 0.968] | 0.949 [0.935, 0.961] | -0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_DTE (S4) AUC | 0.990 [0.984, 0.994] | 0.988 [0.981, 0.994] | -0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_DTE accuracy | 0.960 [0.947, 0.973] | 0.959 [0.947, 0.972] | -0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_rank (S4r) AUC | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Distinguishing | B2 | A_rank accuracy | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_stat BA | 0.995 [0.990, 0.999] | 0.996 [0.991, 0.999] | +0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_stat adv. | 0.990 [0.979, 0.998] | 0.992 [0.982, 0.998] | +0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_stat max adv. | 0.992 [0.983, 0.998] | 0.994 [0.985, 1.000] | +0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_PPL BA | 0.956 [0.944, 0.968] | 0.949 [0.935, 0.961] | -0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_PPL adv. | 0.912 [0.887, 0.937] | 0.897 [0.870, 0.923] | -0.0150 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_PPL max adv. | 0.914 [0.896, 0.941] | 0.910 [0.889, 0.937] | -0.0040 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_DTE BA | 0.960 [0.949, 0.972] | 0.959 [0.946, 0.970] | -0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_DTE adv. | 0.921 [0.897, 0.945] | 0.918 [0.893, 0.940] | -0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_DTE max adv. | 0.925 [0.904, 0.950] | 0.921 [0.898, 0.944] | -0.0040 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_rank BA | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_rank adv. | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Adversarial advantage | B2 | A_rank max adv. | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / A_KL (S3) divergence (bits) | B2 | KL(real ‖ decoy) | 0.534 | 0.525 | -0.0090 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.197 | 0.201 | +0.0040 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / A_KL (S3) divergence (bits) | B2 | KL(decoy ‖ real) | 0.551 | 0.550 | -0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.196 | 0.201 | +0.0050 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / A_KL (S3) divergence (bits) | B2 | Noise floor | 0.100 | 0.100 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | A_stat S@1 | 0.860 | 0.937 | +0.0770 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | S@10 | 1.000 | 1.000 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | MRR | 0.928 | 0.969 | +0.0410 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | A_PPL S@1 | 0.377 | 0.305 | -0.0720 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | S@10 | 0.994 | 0.977 | -0.0170 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | MRR | 0.604 | 0.551 | -0.0530 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | A_DTE S@1 | 0.605 | 0.506 | -0.0990 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | S@10 | 0.987 | 0.985 | -0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | MRR | 0.747 | 0.693 | -0.0540 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | A_rank S@1 | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | S@10 | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Key guessing (N = 100) | B2 | MRR | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Level 0 (model-free): rejectable decoy dialogs (%) | B2 | Rejectable dialogs % | 94.8 | 96.9 | +2.1000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | turn/interesting | B2 − real | +0.448 [+0.425, +0.473] | +0.455 [+0.431, +0.481] | +0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | turn/relevant | B2 − real | +0.689 [+0.625, +0.748] | +0.692 [+0.633, +0.749] | +0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | turn/understandable | B2 − real | +0.254 [+0.226, +0.282] | +0.256 [+0.226, +0.285] | +0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/coherent | B2 − real | +0.815 [+0.715, +0.914] | +0.768 [+0.671, +0.867] | -0.0470 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/depth | B2 − real | +0.717 [+0.612, +0.819] | +0.691 [+0.582, +0.795] | -0.0260 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/diverse | B2 − real | +0.755 [+0.641, +0.856] | +0.722 [+0.611, +0.837] | -0.0330 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/flexible | B2 − real | -0.180 [-0.224, -0.137] | -0.173 [-0.217, -0.130] | +0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/error recovery | B2 − real | +1.518 [+1.393, +1.641] | +1.461 [+1.339, +1.582] | -0.0570 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Lexical long-range measures (lexical_longrange.measures) | adj | B2 | 0.076 | 0.075 | -0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Lexical long-range measures (lexical_longrange.measures) | lr_any (B1 not comparable†) | B2 | 0.194 | 0.195 | +0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Lexical long-range measures (lexical_longrange.measures) | lr_share | B2 | 0.016 | 0.015 | -0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Lexical long-range measures (lexical_longrange.measures) | words | B2 | 38.672 | 38.988 | +0.3160 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Lexical long-range measures (lexical_longrange.measures) | distinct_1 | B2 | 0.719 | 0.717 | -0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Lexical long-range measures (lexical_longrange.measures) | distinct_2 | B2 | 0.962 | 0.957 | -0.0050 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 8 turns / Lexical long-range measures (lexical_longrange.measures) | question | B2 | 0.015 | 0.018 | +0.0030 |  |

## DailyDialog 10 turns

### FED (eval_fed.py; old outputs/fed_t10)

| table | row | column | old | new | Δ | Δ delta |
|---|---|---|---|---|---|---|
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/interesting | B2 | -2.066 (+0.443 [+0.413, +0.474]) | -2.064 (+0.444 [+0.415, +0.475]) | +0.0020 | +0.0010 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/relevant | B2 | 9.035 (+0.795 [+0.725, +0.869]) | 9.077 (+0.836 [+0.768, +0.913]) | +0.0420 | +0.0410 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/understandable | B2 | 1.532 (+0.236 [+0.203, +0.267]) | 1.558 (+0.262 [+0.227, +0.294]) | +0.0260 | +0.0260 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/coherent | B2 | 8.573 (+0.866 [+0.729, +1.004]) | 8.597 (+0.890 [+0.759, +1.020]) | +0.0240 | +0.0240 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/depth | B2 | 9.584 (+0.717 [+0.573, +0.854]) | 9.626 (+0.759 [+0.630, +0.894]) | +0.0420 | +0.0420 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/diverse | B2 | 10.928 (+0.712 [+0.570, +0.855]) | 10.950 (+0.734 [+0.596, +0.875]) | +0.0220 | +0.0220 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/flexible | B2 | -0.828 (-0.170 [-0.224, -0.114]) | -0.791 (-0.133 [-0.188, -0.079]) | +0.0370 | +0.0370 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/error recovery | B2 | 8.155 (+1.431 [+1.268, +1.586]) | 8.190 (+1.466 [+1.304, +1.634]) | +0.0350 | +0.0350 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/engaging | B2 | -2.958 (+0.383 [+0.344, +0.421]) | -2.952 (+0.389 [+0.352, +0.427]) | +0.0060 | +0.0060 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/specific | B2 | -1.240 (-0.157 [-0.187, -0.126]) | -1.222 (-0.139 [-0.169, -0.112]) | +0.0180 | +0.0180 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/correct | B2 | 9.476 (+0.832 [+0.748, +0.919]) | 9.524 (+0.880 [+0.798, +0.966]) | +0.0480 | +0.0480 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/semantically appropriate | B2 | 1.916 (+0.128 [+0.093, +0.164]) | 1.925 (+0.137 [+0.104, +0.170]) | +0.0090 | +0.0090 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | turn/fluent | B2 | 1.729 (+0.254 [+0.222, +0.288]) | 1.767 (+0.292 [+0.259, +0.326]) | +0.0380 | +0.0380 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/consistent | B2 | 11.046 (+0.592 [+0.457, +0.732]) | 11.087 (+0.633 [+0.499, +0.767]) | +0.0410 | +0.0410 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/likeable | B2 | -2.018 (+0.082 [+0.020, +0.146]) | -2.059 (+0.042 [-0.018, +0.103]) | -0.0410 | -0.0400 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/understand | B2 | 9.441 (+1.271 [+1.117, +1.420]) | 9.468 (+1.297 [+1.143, +1.457]) | +0.0270 | +0.0260 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/informative | B2 | -1.196 (+0.345 [+0.284, +0.403]) | -1.191 (+0.350 [+0.291, +0.407]) | +0.0050 | +0.0050 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Conditional (main): NLL of the follow-up tokens only | dialog/inquisitive | B2 | -1.764 (+0.629 [+0.541, +0.719]) | -1.774 (+0.619 [+0.535, +0.706]) | -0.0100 | -0.0100 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/interesting | B2 | -0.092 (+0.189 [+0.177, +0.201]) | -0.086 (+0.196 [+0.185, +0.206]) | +0.0060 | +0.0070 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/relevant | B2 | 9.910 (+2.754 [+2.619, +2.889]) | 9.987 (+2.830 [+2.700, +2.957]) | +0.0770 | +0.0760 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/understandable | B2 | 0.057 (-0.117 [-0.122, -0.113]) | 0.054 (-0.120 [-0.124, -0.115]) | -0.0030 | -0.0030 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/coherent | B2 | 10.569 (+3.613 [+3.471, +3.759]) | 10.648 (+3.693 [+3.547, +3.839]) | +0.0790 | +0.0800 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/depth | B2 | 10.584 (+3.575 [+3.431, +3.732]) | 10.664 (+3.655 [+3.507, +3.809]) | +0.0800 | +0.0800 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/diverse | B2 | 10.602 (+3.548 [+3.400, +3.695]) | 10.681 (+3.627 [+3.488, +3.777]) | +0.0790 | +0.0790 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/flexible | B2 | -0.017 (+0.024 [+0.021, +0.027]) | -0.016 (+0.025 [+0.021, +0.028]) | +0.0010 | +0.0010 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/error recovery | B2 | 10.561 (+3.677 [+3.541, +3.820]) | 10.641 (+3.757 [+3.620, +3.906]) | +0.0800 | +0.0800 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/engaging | B2 | -0.140 (+0.225 [+0.207, +0.242]) | -0.130 (+0.235 [+0.219, +0.251]) | +0.0100 | +0.0100 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/specific | B2 | -0.060 (+0.099 [+0.093, +0.105]) | -0.055 (+0.104 [+0.098, +0.110]) | +0.0050 | +0.0050 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/correct | B2 | 9.935 (+2.717 [+2.575, +2.848]) | 10.010 (+2.792 [+2.660, +2.927]) | +0.0750 | +0.0750 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/semantically appropriate | B2 | 0.077 (-0.130 [-0.138, -0.123]) | 0.072 (-0.135 [-0.142, -0.128]) | -0.0050 | -0.0050 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | turn/fluent | B2 | 0.066 (-0.127 [-0.133, -0.122]) | 0.063 (-0.130 [-0.136, -0.125]) | -0.0030 | -0.0030 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/consistent | B2 | 10.607 (+3.518 [+3.372, +3.668]) | 10.686 (+3.596 [+3.461, +3.748]) | +0.0790 | +0.0780 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/likeable | B2 | -0.028 (+0.065 [+0.060, +0.071]) | -0.028 (+0.065 [+0.060, +0.071]) | +0.0000 | +0.0000 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/understand | B2 | 10.579 (+3.615 [+3.475, +3.762]) | 10.659 (+3.694 [+3.554, +3.836]) | +0.0800 | +0.0790 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/informative | B2 | -0.013 (+0.071 [+0.068, +0.074]) | -0.012 (+0.071 [+0.068, +0.075]) | +0.0010 | +0.0000 |
| FED (microsoft/DialoGPT-large), 10-turn conversations / Reference implementation: loss of the whole string, context included | dialog/inquisitive | B2 | -0.028 (+0.120 [+0.113, +0.128]) | -0.027 (+0.121 [+0.113, +0.129]) | +0.0010 | +0.0010 |

### Security (eval_security.py; old outputs/security/summary.md)

| table | row | column | old | new | Δ |
|---|---|---|---|---|---|
| Security evaluation: distinguishing and key guessing / 10 turns / Distinguishing (S1, S2, S4) | B2 | S1 AUC | 0.998 [0.994, 1.000] | 1.000 [1.000, 1.000] | +0.0020 |
| Security evaluation: distinguishing and key guessing / 10 turns / Distinguishing (S1, S2, S4) | B2 | S1 accuracy | 0.992 [0.984, 0.998] | 0.995 [0.989, 1.000] | +0.0030 |
| Security evaluation: distinguishing and key guessing / 10 turns / Distinguishing (S1, S2, S4) | B2 | S2 AUC | 0.989 [0.978, 0.996] | 0.991 [0.985, 0.995] | +0.0020 |
| Security evaluation: distinguishing and key guessing / 10 turns / Distinguishing (S1, S2, S4) | B2 | S2 accuracy | 0.966 [0.952, 0.980] | 0.963 [0.947, 0.977] | -0.0030 |
| Security evaluation: distinguishing and key guessing / 10 turns / Distinguishing (S1, S2, S4) | B2 | S4 AUC | 0.994 [0.987, 0.999] | 0.997 [0.994, 0.999] | +0.0030 |
| Security evaluation: distinguishing and key guessing / 10 turns / Distinguishing (S1, S2, S4) | B2 | S4 accuracy | 0.969 [0.955, 0.981] | 0.974 [0.961, 0.984] | +0.0050 |
| Security evaluation: distinguishing and key guessing / 10 turns / S3 divergence (bits) | B2 | KL(real ‖ decoy) | 0.525 | 0.525 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 10 turns / S3 divergence (bits) | B2 | null 95th pct | 0.213 | 0.215 | +0.0020 |
| Security evaluation: distinguishing and key guessing / 10 turns / S3 divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 10 turns / S3 divergence (bits) | B2 | KL(decoy ‖ real) | 0.543 | 0.541 | -0.0020 |
| Security evaluation: distinguishing and key guessing / 10 turns / S3 divergence (bits) | B2 | null 95th pct | 0.213 | 0.214 | +0.0010 |
| Security evaluation: distinguishing and key guessing / 10 turns / S3 divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 10 turns / S3 divergence (bits) | B2 | Noise floor (real vs real) | 0.104 | 0.104 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S1 S@1 | 0.792 | 0.988 | +0.1960 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S1 S@10 | 1.000 | 1.000 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S1 MRR | 0.896 | 0.993 | +0.0970 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S2 S@1 | 0.447 | 0.674 | +0.2270 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S2 S@10 | 0.991 | 0.984 | -0.0070 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S2 MRR | 0.676 | 0.782 | +0.1060 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S4 S@1 | 0.649 | 0.823 | +0.1740 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S4 S@10 | 0.997 | 0.997 | +0.0000 |
| Security evaluation: distinguishing and key guessing / 10 turns / Key guessing (N = 100) | B2 | S4 MRR | 0.806 | 0.895 | +0.0890 |
| Security evaluation: distinguishing and key guessing / 10 turns / Level 0 (model-free): rejectable decoy dialogs (%) | B2 | Rejectable dialogs % | 97.2 | 98.4 | +1.2000 |
| Security evaluation: distinguishing and key guessing / 10 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/msg | 78.05 | 78.04 | -0.0100 |
| Security evaluation: distinguishing and key guessing / 10 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/msg | 322.58 | 330.66 | +8.0800 |
| Security evaluation: distinguishing and key guessing / 10 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/token | 5.172 | 5.171 | -0.0010 |
| Security evaluation: distinguishing and key guessing / 10 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/token | 5.436 | 5.479 | +0.0430 |
| Security evaluation: distinguishing and key guessing / 10 turns / S4 inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Fallback tokens (real / decoy) | 0 / 0 | 0 / 0 | +0.0000 |

### Adversarial advantage (old outputs/security/adversarial_advantage.csv, T = 1; new outputs/b2_fix/security/distinguish.csv)

| table | row | column | old | new | Δ |
|---|---|---|---|---|---|
| 10 turns | S1 | auc | 0.998 [0.994, 1.000] | 1.000 [1.000, 1.000] | +0.0019 |
| 10 turns | S1 | ba | 0.992 [0.984, 0.998] | 0.995 [0.989, 1.000] | +0.0031 |
| 10 turns | S1 | adv | 0.984 [0.969, 0.997] | 0.991 [0.978, 1.000] | +0.0062 |
| 10 turns | S1 | adv_max | 0.994 | 0.991 [0.981, 1.000] | -0.0031 |
| 10 turns | S2 | auc | 0.989 [0.980, 0.997] | 0.991 [0.985, 0.995] | +0.0016 |
| 10 turns | S2 | ba | 0.966 [0.952, 0.980] | 0.963 [0.948, 0.977] | -0.0031 |
| 10 turns | S2 | adv | 0.932 [0.904, 0.960] | 0.925 [0.896, 0.954] | -0.0062 |
| 10 turns | S2 | adv_max | 0.938 | 0.925 [0.902, 0.956] | -0.0124 |
| 10 turns | S4 | auc | 0.994 [0.987, 0.999] | 0.997 [0.994, 0.999] | +0.0025 |
| 10 turns | S4 | ba | 0.969 [0.955, 0.981] | 0.974 [0.961, 0.986] | +0.0047 |
| 10 turns | S4 | adv | 0.938 [0.910, 0.963] | 0.947 [0.923, 0.971] | +0.0093 |
| 10 turns | S4 | adv_max | 0.950 | 0.957 [0.939, 0.979] | +0.0062 |

### Lexical long-range (lexical_longrange.py; old outputs/length_analysis/lexical.md)

| table | row | column | old | new | Δ |
|---|---|---|---|---|---|
| Lexical long-range measures (exploratory) / 10 turns | adj | B2 | 0.079 | 0.078 | -0.0010 |
| Lexical long-range measures (exploratory) / 10 turns | lr_any | B2 | 0.226 | 0.232 | +0.0060 |
| Lexical long-range measures (exploratory) / 10 turns | lr_share | B2 | 0.019 | 0.020 | +0.0010 |
| Lexical long-range measures (exploratory) / 10 turns | words | B2 | 38.457 | 39.135 | +0.6780 |
| Lexical long-range measures (exploratory) / 10 turns | distinct_1 | B2 | 0.701 | 0.695 | -0.0060 |
| Lexical long-range measures (exploratory) / 10 turns | distinct_2 | B2 | 0.961 | 0.955 | -0.0060 |
| Lexical long-range measures (exploratory) / 10 turns | question | B2 | 0.016 | 0.019 | +0.0030 |

### B1 comparison rows (eval_b1.py; old outputs/b1/summary.md, new outputs/b2_fix/b1/summary.md)

| table | row | column | old | new | Δ | Δ delta |
|---|---|---|---|---|---|---|
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_stat (S1) AUC | 0.998 [0.994, 1.000] | 1.000 [1.000, 1.000] | +0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_stat accuracy | 0.992 [0.984, 0.998] | 0.995 [0.989, 1.000] | +0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_PPL (S2) AUC | 0.989 [0.980, 0.997] | 0.991 [0.985, 0.995] | +0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_PPL accuracy | 0.966 [0.952, 0.980] | 0.963 [0.949, 0.977] | -0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_DTE (S4) AUC | 0.994 [0.987, 0.999] | 0.997 [0.994, 0.999] | +0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_DTE accuracy | 0.969 [0.955, 0.981] | 0.974 [0.961, 0.984] | +0.0050 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_rank (S4r) AUC | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Distinguishing | B2 | A_rank accuracy | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_stat BA | 0.992 [0.984, 0.998] | 0.995 [0.989, 1.000] | +0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_stat adv. | 0.984 [0.969, 0.997] | 0.991 [0.978, 1.000] | +0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_stat max adv. | 0.994 [0.984, 1.000] | 0.991 [0.981, 1.000] | -0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_PPL BA | 0.966 [0.952, 0.978] | 0.963 [0.948, 0.977] | -0.0030 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_PPL adv. | 0.932 [0.903, 0.957] | 0.925 [0.896, 0.954] | -0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_PPL max adv. | 0.938 [0.916, 0.963] | 0.925 [0.900, 0.956] | -0.0130 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_DTE BA | 0.969 [0.955, 0.982] | 0.974 [0.961, 0.985] | +0.0050 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_DTE adv. | 0.938 [0.910, 0.963] | 0.947 [0.921, 0.969] | +0.0090 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_DTE max adv. | 0.950 [0.931, 0.975] | 0.957 [0.938, 0.981] | +0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_rank BA | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_rank adv. | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Adversarial advantage | B2 | A_rank max adv. | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / A_KL (S3) divergence (bits) | B2 | KL(real ‖ decoy) | 0.525 | 0.525 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.213 | 0.215 | +0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / A_KL (S3) divergence (bits) | B2 | KL(decoy ‖ real) | 0.543 | 0.541 | -0.0020 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.213 | 0.214 | +0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / A_KL (S3) divergence (bits) | B2 | Noise floor | 0.104 | 0.104 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | A_stat S@1 | 0.792 | 0.988 | +0.1960 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | S@10 | 1.000 | 1.000 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | MRR | 0.896 | 0.993 | +0.0970 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | A_PPL S@1 | 0.447 | 0.674 | +0.2270 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | S@10 | 0.991 | 0.984 | -0.0070 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | MRR | 0.676 | 0.782 | +0.1060 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | A_DTE S@1 | 0.649 | 0.823 | +0.1740 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | S@10 | 0.997 | 0.997 | +0.0000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | MRR | 0.806 | 0.895 | +0.0890 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | A_rank S@1 | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | S@10 | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Key guessing (N = 100) | B2 | MRR | – | – |  |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Level 0 (model-free): rejectable decoy dialogs (%) | B2 | Rejectable dialogs % | 97.2 | 98.4 | +1.2000 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | turn/interesting | B2 − real | +0.443 [+0.413, +0.474] | +0.444 [+0.415, +0.475] | +0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | turn/relevant | B2 − real | +0.795 [+0.725, +0.869] | +0.836 [+0.768, +0.913] | +0.0410 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | turn/understandable | B2 − real | +0.236 [+0.203, +0.267] | +0.262 [+0.227, +0.294] | +0.0260 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/coherent | B2 − real | +0.866 [+0.729, +1.004] | +0.890 [+0.759, +1.020] | +0.0240 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/depth | B2 − real | +0.717 [+0.573, +0.854] | +0.759 [+0.630, +0.894] | +0.0420 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/diverse | B2 − real | +0.712 [+0.570, +0.855] | +0.734 [+0.596, +0.875] | +0.0220 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/flexible | B2 − real | -0.170 [-0.224, -0.114] | -0.133 [-0.188, -0.079] | +0.0370 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / FED (DialoGPT-large, conditional), from the unchanged eval_fed.py run | dialog/error recovery | B2 − real | +1.431 [+1.268, +1.586] | +1.466 [+1.304, +1.634] | +0.0350 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Lexical long-range measures (lexical_longrange.measures) | adj | B2 | 0.079 | 0.078 | -0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Lexical long-range measures (lexical_longrange.measures) | lr_any (B1 not comparable†) | B2 | 0.226 | 0.232 | +0.0060 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Lexical long-range measures (lexical_longrange.measures) | lr_share | B2 | 0.019 | 0.020 | +0.0010 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Lexical long-range measures (lexical_longrange.measures) | words | B2 | 38.457 | 39.135 | +0.6780 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Lexical long-range measures (lexical_longrange.measures) | distinct_1 | B2 | 0.701 | 0.695 | -0.0060 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Lexical long-range measures (lexical_longrange.measures) | distinct_2 | B2 | 0.961 | 0.955 | -0.0060 |  |
| Baseline B1 (Firza & Barmawi 2026): evaluation / 10 turns / Lexical long-range measures (lexical_longrange.measures) | question | B2 | 0.016 | 0.019 | +0.0030 |  |

### DailyDialog B2 exact recovery, SAAC support, capacity (old outputs/runs/eval_b2_saac, validation)

| table | row | column | old | new | Δ |
|---|---|---|---|---|---|
| eval_b2_saac | recovery messages |  | 190 | 190 | 0 |
| eval_b2_saac | recovery exact_recovery_pct |  | +100.0000 | +100.0000 | +0.0000 |
| eval_b2_saac | recovery overflow_msgs |  | 7 | 7 | 0 |
| eval_b2_saac | recovery out_of_support_msgs |  | 6 | 6 | 0 |
| eval_b2_saac | recovery dialogs_fully_encoded_pct |  | +76.6670 | +76.6670 | +0.0000 |
| eval_b2_saac | cross_process_identical |  | +1.0000 | +1.0000 | +0.0000 |
| eval_b2_saac | saac messages |  | 212 | 212 | 0 |
| eval_b2_saac | saac msg_in_support_pct |  | +96.6981 | +96.6981 | +0.0000 |
| eval_b2_saac | saac dialog_in_support_pct |  | +80.0000 | +80.0000 | +0.0000 |
| eval_b2_saac | capacity mean_bits |  | +74.7400 | +74.7280 | -0.0120 |
| eval_b2_saac | capacity p50 |  | +59.1710 | +59.1560 | -0.0150 |
| eval_b2_saac | capacity p95 |  | +174.3220 | +174.3000 | -0.0220 |
| eval_b2_saac | capacity max_bits |  | +356.2590 | +356.2150 | -0.0440 |
| eval_b2_saac | capacity real_tokens_mean |  | +14.3230 | +14.3230 | +0.0000 |
| eval_b2_saac | capacity msg_fit_256_pct |  | +99.4790 | +99.4790 | +0.0000 |
| eval_b2_saac | capacity dialog_fit_256_pct |  | +96.6670 | +96.6670 | +0.0000 |
| eval_b2_saac | capacity msg_fit_384_pct |  | +100.0000 | +100.0000 | +0.0000 |
| eval_b2_saac | capacity dialog_fit_384_pct |  | +100.0000 | +100.0000 | +0.0000 |
| eval_b2_saac | capacity msg_fit_512_pct |  | +100.0000 | +100.0000 | +0.0000 |
| eval_b2_saac | capacity dialog_fit_512_pct |  | +100.0000 | +100.0000 | +0.0000 |
| eval_b2_saac | decoy messages |  | 400 | 400 | 0 |
| eval_b2_saac | decoy truncated_pct |  | +33.7500 | +40.5000 | +6.7500 |
| eval_b2_saac | decoy non_canonical_pct |  | +38.2500 | +42.5000 | +4.2500 |
| eval_b2_saac | decoy non_normalized_pct |  | +8.5000 | +8.5000 | +0.0000 |
| eval_b2_saac | decoy empty_pct |  | +0.0000 | +0.0000 | +0.0000 |
| eval_b2_saac | decoy rejectable_pct |  | +42.2500 | +46.2500 | +4.0000 |
| eval_b2_saac | decoy dialog_rejectable_pct |  | +100.0000 | +100.0000 | +0.0000 |
| eval_b2_saac | decoy decoy_tokens_mean |  | +26.1800 | +28.3650 | +2.1850 |

## CORD-19 (cord19_eval.py; old outputs/cord19/summary.md, new outputs/b2_fix/cord19/summary.md)

| table | row | column | old | new | Δ | Δ delta |
|---|---|---|---|---|---|---|
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Exact recovery (test) | B2 | Messages | 800 | 800 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Exact recovery (test) | B2 | Encoded | 610 | 610 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Exact recovery (test) | B2 | Exact recovery % | 100.0 | 100.0 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Exact recovery (test) | B2 | Rejected (SAAC) | 190 (23.8%) | 190 (23.8%) | +0.0000 | +0.0000 |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Exact recovery (test) | B2 | Single: encoded / exact % | 65 / 100.0 | 65 / 100.0 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Exact recovery (test) | B2 | Fresh process identical | 20/20 | 20/20 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | DailyDialog validation (outputs/runs/eval_b2_saac (validation)) | Messages | 212 | 212 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | DailyDialog validation (outputs/runs/eval_b2_saac (validation)) | Rejected | 7 | 7 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | DailyDialog validation (outputs/runs/eval_b2_saac (validation)) | Rejected % | 3.3 | 3.3 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | DailyDialog validation (outputs/runs/eval_b2_saac (validation)) | Sequences fully encodable % | 80.0 | 80.0 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 validation | Messages | 3728 | 3728 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 validation | Rejected | 968 | 968 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 validation | Rejected % | 26.0 | 26.0 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 validation | Sequences fully encodable % | 13.3 | 13.3 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 test | Messages | 3824 | 3824 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 test | Rejected | 933 | 933 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 test | Rejected % | 24.4 | 24.4 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / SAAC rejection rate (B2) | CORD-19 test | Sequences fully encodable % | 11.5 | 11.5 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Part 1: Liu et al.'s metrics | B2 (ours) | PPL gpt2-medium (mean / median / corpus) | 125320.61 / 72.79 / 45.97 | 125916.65 / 74.87 / 47.09 | +596.0400 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Part 1: Liu et al.'s metrics | B2 (ours) | PPL gpt2-large (mean / median / corpus) | 5405.11 / 98.28 / 62.99 | 5546.76 / 98.80 / 64.74 | +141.6500 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Part 1: Liu et al.'s metrics | B2 (ours) | DKL ‖ ref (nats / bits) | 1.0130 / 1.4614 | 0.9974 / 1.4390 | -0.0156 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Part 1: Liu et al.'s metrics | B2 (ours) | DKL ref ‖ (nats / bits) | 1.0298 / 1.4856 | 1.0223 / 1.4748 | -0.0075 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 | A_stat (S1) AUC | 0.836 [0.817, 0.854] | 0.843 [0.826, 0.860] | +0.0070 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 | A_stat (S1) accuracy | 0.777 [0.759, 0.794] | 0.791 [0.773, 0.809] | +0.0140 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 | A_PPL (S2) AUC | 0.686 [0.661, 0.709] | 0.684 [0.661, 0.706] | -0.0020 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 | A_PPL (S2) accuracy | 0.653 [0.632, 0.674] | 0.645 [0.624, 0.667] | -0.0080 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 | A_DTE (S4) AUC | 0.511 [0.484, 0.536] | 0.492 [0.465, 0.520] | -0.0190 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 | A_DTE (S4) accuracy | 0.583 [0.561, 0.602] | 0.612 [0.589, 0.632] | +0.0290 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 (encodable real) | A_stat (S1) AUC | 0.850 [0.828, 0.869] | 0.847 [0.825, 0.867] | -0.0030 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 (encodable real) | A_stat (S1) accuracy | 0.801 [0.780, 0.820] | 0.796 [0.775, 0.818] | -0.0050 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 (encodable real) | A_PPL (S2) AUC | 0.705 [0.678, 0.731] | 0.704 [0.677, 0.730] | -0.0010 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 (encodable real) | A_PPL (S2) accuracy | 0.665 [0.642, 0.690] | 0.658 [0.634, 0.683] | -0.0070 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 (encodable real) | A_DTE (S4) AUC | 0.489 [0.457, 0.525] | 0.489 [0.459, 0.521] | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Distinguishing | B2 (encodable real) | A_DTE (S4) accuracy | 0.604 [0.577, 0.630] | 0.617 [0.592, 0.642] | +0.0130 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_stat (S1) balanced acc. | 0.777 [0.759, 0.795] | 0.791 [0.772, 0.807] | +0.0140 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_stat (S1) advantage | 0.554 [0.517, 0.589] | 0.582 [0.544, 0.615] | +0.0280 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_stat (S1) max advantage | 0.567 [0.536, 0.604] | 0.587 [0.553, 0.623] | +0.0200 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_PPL (S2) balanced acc. | 0.653 [0.633, 0.673] | 0.645 [0.624, 0.666] | -0.0080 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_PPL (S2) advantage | 0.307 [0.266, 0.347] | 0.291 [0.249, 0.332] | -0.0160 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_PPL (S2) max advantage | 0.324 [0.288, 0.369] | 0.310 [0.283, 0.353] | -0.0140 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_DTE (S4) balanced acc. | 0.583 [0.563, 0.602] | 0.612 [0.594, 0.630] | +0.0290 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_DTE (S4) advantage | 0.165 [0.125, 0.205] | 0.223 [0.188, 0.260] | +0.0580 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 | A_DTE (S4) max advantage | 0.277 [0.251, 0.309] | 0.288 [0.263, 0.323] | +0.0110 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_stat (S1) balanced acc. | 0.801 [0.780, 0.823] | 0.796 [0.776, 0.817] | -0.0050 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_stat (S1) advantage | 0.602 [0.560, 0.645] | 0.592 [0.551, 0.633] | -0.0100 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_stat (S1) max advantage | 0.602 [0.562, 0.646] | 0.599 [0.565, 0.644] | -0.0030 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_PPL (S2) balanced acc. | 0.665 [0.640, 0.689] | 0.658 [0.634, 0.683] | -0.0070 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_PPL (S2) advantage | 0.330 [0.280, 0.378] | 0.316 [0.269, 0.366] | -0.0140 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_PPL (S2) max advantage | 0.353 [0.316, 0.402] | 0.340 [0.308, 0.388] | -0.0130 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_DTE (S4) balanced acc. | 0.604 [0.580, 0.626] | 0.617 [0.594, 0.639] | +0.0130 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_DTE (S4) advantage | 0.207 [0.160, 0.251] | 0.233 [0.187, 0.278] | +0.0260 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Adversarial advantage | B2 (encodable real) | A_DTE (S4) max advantage | 0.285 [0.253, 0.321] | 0.303 [0.271, 0.343] | +0.0180 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 | KL(real ‖ decoy) | 0.908 | 0.897 | -0.0110 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.263 | 0.269 | +0.0060 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 | KL(decoy ‖ real) | 0.724 | 0.729 | +0.0050 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.263 | 0.269 | +0.0060 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 | Noise floor | 0.150 | 0.149 | -0.0010 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 (encodable real) | KL(real ‖ decoy) | 0.799 | 0.791 | -0.0080 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 (encodable real) | null 95th pct | 0.280 | 0.289 | +0.0090 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 (encodable real) | p | 0.0010 | 0.0010 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 (encodable real) | KL(decoy ‖ real) | 0.655 | 0.659 | +0.0040 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 (encodable real) | null 95th pct | 0.280 | 0.290 | +0.0100 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 (encodable real) | p | 0.0010 | 0.0010 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_KL (S3) divergence (bits) | B2 (encodable real) | Noise floor | 0.158 | 0.156 | -0.0020 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_stat (S1) S@1 | 0.023 | 0.014 | -0.0090 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_stat (S1) S@10 | 0.394 | 0.380 | -0.0140 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_stat (S1) MRR | 0.133 | 0.117 | -0.0160 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_PPL (S2) S@1 | 0.003 | 0.004 | +0.0010 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_PPL (S2) S@10 | 0.155 | 0.171 | +0.0160 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_PPL (S2) MRR | 0.061 | 0.067 | +0.0060 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_DTE (S4) S@1 | 0.000 | 0.000 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_DTE (S4) S@10 | 0.008 | 0.002 | -0.0060 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 | A_DTE (S4) MRR | 0.024 | 0.021 | -0.0030 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_stat (S1) S@1 | 0.014 | 0.010 | -0.0040 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_stat (S1) S@10 | 0.448 | 0.375 | -0.0730 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_stat (S1) MRR | 0.132 | 0.113 | -0.0190 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_PPL (S2) S@1 | 0.007 | 0.013 | +0.0060 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_PPL (S2) S@10 | 0.179 | 0.196 | +0.0170 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_PPL (S2) MRR | 0.068 | 0.079 | +0.0110 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_DTE (S4) S@1 | 0.000 | 0.000 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_DTE (S4) S@10 | 0.000 | 0.000 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Key guessing (N = 100) | B2 (encodable real) | A_DTE (S4) MRR | 0.021 | 0.021 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Model-free rejection of decoys (%) | B2 | Messages | 1000 | 1000 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Model-free rejection of decoys (%) | B2 | Truncated | 14.4 | 16.9 | +2.5000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Model-free rejection of decoys (%) | B2 | Non-canonical | 22.9 | 23.8 | +0.9000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Model-free rejection of decoys (%) | B2 | Non-normalized | 13.7 | 14.7 | +1.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Model-free rejection of decoys (%) | B2 | Empty | 0.1 | 0.1 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Model-free rejection of decoys (%) | B2 | Rejectable messages | 30.3 | 30.6 | +0.3000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / Model-free rejection of decoys (%) | B2 | Rejectable items | 30.3 | 30.6 | +0.3000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/msg | 178.75 | 178.74 | -0.0100 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/msg | 307.42 | 323.40 | +15.9800 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/token | 5.869 | 5.869 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/token | 5.734 | 5.771 | +0.0370 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Fallback tokens (real / decoy) | 0 / 0 | 0 / 0 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 (encodable real) | Real bits/msg | 167.21 | 167.20 | -0.0100 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 (encodable real) | Decoy bits/msg | 306.51 | 323.51 | +17.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 (encodable real) | Real bits/token | 5.757 | 5.757 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 (encodable real) | Decoy bits/token | 5.735 | 5.769 | +0.0340 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Single-message setting / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 (encodable real) | Fallback tokens (real / decoy) | 0 / 0 | 0 / 0 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Distinguishing | B2 | A_stat (S1) AUC | 0.998 [0.995, 1.000] | 1.000 [0.999, 1.000] | +0.0020 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Distinguishing | B2 | A_stat (S1) accuracy | 0.994 [0.988, 0.998] | 0.994 [0.988, 0.998] | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Distinguishing | B2 | A_PPL (S2) AUC | 0.951 [0.936, 0.964] | 0.953 [0.939, 0.966] | +0.0020 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Distinguishing | B2 | A_PPL (S2) accuracy | 0.901 [0.881, 0.919] | 0.900 [0.880, 0.917] | -0.0010 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Distinguishing | B2 | A_DTE (S4) AUC | 0.915 [0.895, 0.933] | 0.903 [0.882, 0.925] | -0.0120 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Distinguishing | B2 | A_DTE (S4) accuracy | 0.859 [0.836, 0.879] | 0.873 [0.854, 0.894] | +0.0140 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_stat (S1) balanced acc. | 0.994 [0.988, 0.998] | 0.994 [0.988, 0.998] | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_stat (S1) advantage | 0.987 [0.977, 0.996] | 0.987 [0.977, 0.996] | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_stat (S1) max advantage | 0.987 [0.979, 0.996] | 0.990 [0.983, 0.998] | +0.0030 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_PPL (S2) balanced acc. | 0.901 [0.883, 0.921] | 0.900 [0.880, 0.917] | -0.0010 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_PPL (S2) advantage | 0.801 [0.765, 0.841] | 0.799 [0.759, 0.834] | -0.0020 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_PPL (S2) max advantage | 0.818 [0.783, 0.857] | 0.816 [0.782, 0.854] | -0.0020 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_DTE (S4) balanced acc. | 0.859 [0.836, 0.879] | 0.873 [0.852, 0.892] | +0.0140 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_DTE (S4) advantage | 0.718 [0.671, 0.758] | 0.747 [0.704, 0.784] | +0.0290 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Adversarial advantage | B2 | A_DTE (S4) max advantage | 0.743 [0.704, 0.783] | 0.749 [0.713, 0.790] | +0.0060 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_KL (S3) divergence (bits) | B2 | KL(real ‖ decoy) | 1.049 | 1.041 | -0.0080 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.209 | 0.210 | +0.0010 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_KL (S3) divergence (bits) | B2 | KL(decoy ‖ real) | 0.947 | 0.937 | -0.0100 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_KL (S3) divergence (bits) | B2 | null 95th pct | 0.209 | 0.211 | +0.0020 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_KL (S3) divergence (bits) | B2 | p | 0.0010 | 0.0010 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_KL (S3) divergence (bits) | B2 | Noise floor | 0.172 | 0.171 | -0.0010 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_stat (S1) S@1 | 0.839 | 0.979 | +0.1400 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_stat (S1) S@10 | 1.000 | 1.000 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_stat (S1) MRR | 0.917 | 0.989 | +0.0720 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_PPL (S2) S@1 | 0.126 | 0.123 | -0.0030 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_PPL (S2) S@10 | 0.891 | 0.872 | -0.0190 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_PPL (S2) MRR | 0.349 | 0.349 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_DTE (S4) S@1 | 0.031 | 0.008 | -0.0230 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_DTE (S4) S@10 | 0.686 | 0.590 | -0.0960 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Key guessing (N = 100) | B2 | A_DTE (S4) MRR | 0.198 | 0.145 | -0.0530 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Model-free rejection of decoys (%) | B2 | Messages | 3824 | 3824 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Model-free rejection of decoys (%) | B2 | Truncated | 16.1 | 17.9 | +1.8000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Model-free rejection of decoys (%) | B2 | Non-canonical | 23.4 | 25.3 | +1.9000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Model-free rejection of decoys (%) | B2 | Non-normalized | 15.0 | 16.2 | +1.2000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Model-free rejection of decoys (%) | B2 | Empty | 0.1 | 0.1 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Model-free rejection of decoys (%) | B2 | Rejectable messages | 30.8 | 31.9 | +1.1000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / Model-free rejection of decoys (%) | B2 | Rejectable sequences | 95.2 | 96.9 | +1.7000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/msg | 177.51 | 177.50 | -0.0100 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/msg | 326.40 | 331.66 | +5.2600 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Real bits/token | 5.807 | 5.807 | +0.0000 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Decoy bits/token | 5.461 | 5.493 | +0.0320 |  |
| CORD-19 (COVID-19 subset): Liu et al.'s metrics and the attack suite / Sequence setting (8 sentences) / A_DTE inputs: mean bits per message (real / decoy) and fallback tokens | B2 | Fallback tokens (real / decoy) | 0 / 0 | 0 / 0 | +0.0000 |  |

## Reproduction check: cells that are not B2 numbers (A1-A4, B1, real), old vs new summary

| summaries | cells compared | differing |
|---|---|---|
| security\summary.md vs b2_fix\security\summary.md | 242 | 0 |
| fed_478\summary.md vs b2_fix\fed8\summary.md | 36 | 0 |
| fed_t10\summary.md vs b2_fix\fed10\summary.md | 36 | 0 |
| length_analysis\lexical.md vs b2_fix\lexical\lexical.md | 112 | 0 |
| b1\summary.md vs b2_fix\b1\summary.md | 694 | 0 |
| cord19\summary.md vs b2_fix\cord19\summary.md | 228 | 0 |

## Real side: B2 real-dialog features recomputed vs stored (max |new − old| over matched dialogs)

S1/S2 do not depend on the scheme; S4 for B2 uses MessageVocab, so the fixed mask can change it.

| run | real rows old / new / matched | words | logppl | bits_per_msg | bits_per_token | fallback_tokens |
|---|---|---|---|---|---|---|
| DailyDialog (8 + 10 turns) | 800 / 800 / 800 | 0 | 8.88e-16 | 0.0883 | 0.00393 | 0 |
| CORD-19 (sequence + single) | 1478 / 1478 / 1478 | 0 | 8.88e-16 | 0.287 | 0.00821 | 0 |

Max |Δ| over all six S1 features: security 8.88e-16, eval 8.88e-16

## Regression check (after all runs; outputs/b2_fix/regression)

| check | result |
|---|---|
| scripts/test_b1.py | all B1 tests passed (exit 0) |
| exact recovery A1 / A2 / A3 / A4 (5 test dialogs, 59 messages each, seed_bits 1024) | 100.0 / 100.0 / 100.0 / 100.0 %; fresh process 1.0 / 1.0 / 1.0 / 1.0 |
| .venv pip freeze (123 lines) | identical to outputs/b2_fix/pip_freeze_venv_before.txt |
| git status | modified: src/dte.py; untracked: outputs/b2_fix/, scripts/b2fix_{b1,cord19_b2,cord19_eval,masks,merge,report,security}.py, scripts/b2fix_{decoys,eval}.sh |

## Not rerun

outputs/temperature/summary.md (B2 rows at T = 1, 10 turns) and outputs/runs/eval_b2_saac's SAAC-support text cited inside outputs/security/summary.md are not regenerated; the new SAAC support is in the eval_b2_saac table above.
