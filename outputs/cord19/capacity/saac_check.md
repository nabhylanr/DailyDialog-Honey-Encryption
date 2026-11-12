# SAAC (B2) rejection check

CORD-19 validation: 968 of 3728 messages rejected (26.0%). DailyDialog reproduced with the same check: 7 of 212 rejected (3.3%; eval_b2_saac: 3.3% of 212).
B2 prompt ids [50256] (<|endoftext|>: True); every first message token starts with a space (Ġ): True.

## First token outside the SAAC support (10 rejected validation messages, seed 42)

| Message | Pos | Token | Rank | p (full) | p (allowed) | Truncation size | Kept mass |
|---|---|---|---|---|---|---|---|
|  The** assay**… | 1 | ` assay` | 26974 | 1.21e-06 | 1.21e-06 | 25537 | 0.9931 |
|  In a panel of 60 low** positives**… | 6 | ` positives` | 37296 | 2.06e-09 | 2.06e-09 | 1253 | 0.9931 |
|  Main Outcomes and Measures Nationwide changes in the frequency of billing for urgent or emergent** vit**… | 17 | ` vit` | 2875 | 3.01e-06 | 3.01e-06 | 2804 | 0.9931 |
|  An electronic questionnaire was administered** nationally**… | 5 | ` nationally` | 211 | 1.92e-05 | 1.92e-05 | 149 | 0.9931 |
|  Practical implications: The research suggests that managers can adopt stakeholder engagement, flexible proactiveness and democratic** durability**… | 21 | ` durability` | 6035 | 8.11e-07 | 8.11e-07 | 3378 | 0.9931 |
|  In India, country-wide immunization drive was initiated in January** 2021**… | 13 | ` 2021` | 338 | 1.17e-05 | 1.17e-05 | 228 | 0.9931 |
|  Based on the recently revealed crystal structures of SARS-CoV-2 M**pro**… | 16 | `pro` | 13333 | 4.22e-07 | 4.22e-07 | 7884 | 0.9931 |
|  In analogy to the cytokine release syndrome (CRS) after CAR-T cell therapy, the therapeutic activity of the IL-6 receptor antibody to**cil**… | 30 | `cil` | 19041 | 3.17e-07 | 3.17e-07 | 11299 | 0.9931 |
|  The survey included demographics and measures of experiences of COVID-19 testing, self-isolation, shielding, perceived risk, mental health and indices** capturing**… | 29 | ` capturing` | 359 | 8.99e-06 | 8.99e-06 | 187 | 0.9931 |
|  We present an automated general purpose hypothesis generation systems** AG**… | 9 | ` AG` | 3337 | 2.07e-06 | 2.07e-06 | 2890 | 0.9931 |

## Rejection rate by sentence position

| Position | Messages | Rejected % |
|---|---|---|
| 1st | 466 | 31.8 |
| 2-8 | 3262 | 25.1 |

| Sentence | Messages | Rejected % |
|---|---|---|
| 1 | 466 | 31.8 |
| 2 | 466 | 23.2 |
| 3 | 466 | 25.3 |
| 4 | 466 | 27.3 |
| 5 | 466 | 29.2 |
| 6 | 466 | 24.5 |
| 7 | 466 | 24.7 |
| 8 | 466 | 21.9 |

## Rejection rate by length

| Words | Messages | Rejected % |
|---|---|---|
| 8-12 | 512 | 15.2 |
| 13-17 | 909 | 22.3 |
| 18-22 | 907 | 25.6 |
| 23-27 | 680 | 29.7 |
| 28-32 | 421 | 35.2 |
| 33-40 | 299 | 35.1 |
