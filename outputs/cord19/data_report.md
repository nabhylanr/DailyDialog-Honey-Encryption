# CORD-19 COVID-19 subset: data report

Source: https://ai2-semanticscholar-cord-19.s3-us-west-2.amazonaws.com/2022-06-02/metadata.csv (1,648,942,196 bytes, SHA-256 ec2e3c55f698f01f2faa2bf7d80fd72d488bb762270565c9967b54f82bf31ae5).

## Filter

| Step | Abstracts |
|---|---|
| rows | 1,056,660 |
| with_abstract | 821,121 |
| year_ge_2020 | 737,226 |
| covid_mention | 505,960 |
| english | 497,378 |
| deduplicated | 421,474 |

## Sentences

Abstracts examined (shuffled, seed 42) until the splits were filled: 18,867; eligible (8 consecutive kept sentences): 5,621 (29.8%).

| Sentence outcome (examined abstracts) | Sentences |
|---|---|
| kept | 143,987 |
| boilerplate | 2,276 |
| control_char | 234 |
| too_short | 14,624 |
| too_long | 12,728 |
| grammar_qwen | 0 |
| grammar_gpt2 | 0 |

## Splits (8 sentences per abstract)

| Split | Abstracts | Sentences | Words / sentence | Qwen tokens / message | GPT-2 tokens / message |
|---|---|---|---|---|---|
| train | 4,213 | 33,704 | 20.6 ± 7.6 (p5 10, median 20, p95 35, max 40) | 30.7 ± 14.1 (p5 13, median 28, p95 56, max 185) | 30.7 ± 12.9 (p5 14, median 29, p95 54, max 194) |
| attack_train | 464 | 3,712 | 20.6 ± 7.5 (p5 10, median 20, p95 34, max 40) | 30.5 ± 13.5 (p5 14, median 28, p95 56, max 124) | 30.7 ± 12.5 (p5 15, median 29, p95 53, max 120) |
| validation | 466 | 3,728 | 20.7 ± 7.4 (p5 10, median 20, p95 35, max 40) | 30.8 ± 14.0 (p5 13, median 28, p95 55, max 135) | 31.0 ± 13.0 (p5 14, median 29, p95 54, max 116) |
| test | 478 | 3,824 | 20.8 ± 7.6 (p5 10, median 20, p95 35, max 40) | 30.7 ± 13.9 (p5 13, median 28, p95 56, max 140) | 30.8 ± 12.7 (p5 14, median 29, p95 54, max 121) |

Single-message test set: 1000 messages (478 first sentences); words / sentence 21.0 ± 7.6 (p5 10, median 20, p95 35, max 40).
Sentences also in train: attack_train 32, validation 42, test 24.
