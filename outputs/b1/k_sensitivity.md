# B1: sensitivity of A_PPL and A_rank to the ELECTRA top-K (D8)

Same 30 validation dialogs (8 turns, never test) and caches as outputs/b1/k_calibration.md; no model rerun. Distinguishing: B1_real (correct key) vs wrong key 1, 30 + 30 dialogs, logistic regression with 5 folds grouped by dialog (eval_b1.grouped_oof), AUC with 95% bootstrap CI (1000 resamples). Key guessing: rank of the correct key among the 11 decryptions of its own ciphertext (random S@1 = 0.091). A_PPL = gpt2-large log-perplexity (S2); A_rank = mean rank and mean log-prob of the decoded general tokens in their ELECTRA tables (S4r). n = 30 per class, so this is a sensitivity check, not a final result (final runs: K = 5, outputs/b1/summary.md); a bootstrap CI of an AUC of 1.000 collapses to [1.000, 1.000] because every resample is still perfectly separated.

| K | gap (bits/token) | A_PPL AUC | A_PPL S@1 | A_rank AUC | A_rank S@1 |
|---|---|---|---|---|---|
| 5 **(chosen)** | 4.142 | 1.000 [1.000, 1.000] | 1.000 | 1.000 [1.000, 1.000] | 1.000 |
| 10 | 4.317 | 0.999 [0.993, 1.000] | 1.000 | 1.000 [1.000, 1.000] | 1.000 |
| 20 | 4.734 | 1.000 [1.000, 1.000] | 1.000 | 1.000 [1.000, 1.000] | 1.000 |
| 50 | 5.400 | 1.000 [1.000, 1.000] | 1.000 | 1.000 [1.000, 1.000] | 1.000 |
