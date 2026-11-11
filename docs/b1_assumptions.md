# Baseline B1: reimplementation assumptions

B1 = Firza & Barmawi, "Increasing Plaintext Indistinguishability in Honey Encryption using Context Relation-based
Decoy Chat Message", JOIN 11(2):256–268, 2026, doi 10.15575/join.v11i2.1776. No official code exists and the paper
leaves several parts open, so this is a **reimplementation under the assumptions below**, not a reproduction. Code:
`src/b1.py` (scheme), `scripts/b1_decoys.py` (encryption / decryption of the evaluated dialogs), `scripts/eval_b1.py`
(evaluation), `scripts/test_b1.py` (model-free tests), `scripts/run_b1.sh` (full run). Results: `outputs/b1/summary.md`.
Labels A1–A11 are the assumptions fixed before implementation; D1–D4 are the decisions taken after reviewing them;
D5–D8 are the fixes after the first smoke test (scheme version `v2`), chosen by the rule **where the paper is silent,
take the option most favorable to B1**. Where a D overrides an A, the D holds. "V1–V4" in the task description are the
ablation variants A1–A4 of `docs/experiment_design.md`.

## Summary: paper vs. reimplementation

| Component | Stated in paper | Our assumption | Expected effect on B1 |
|---|---|---|---|
| Tokenization (A1) | Words of a chat message | Lowercase, `[a-z0-9]+` runs and single punctuation characters; `don't` = `don ' t` | Neutral for the round trip; lowercase real side (A10) removes casing as a tell |
| Clitics (D6) | Not addressed | `'t 's 've 're 'll 'm 'd` copied in clear (role `c`, in the identifier); the host is drawn from a table filtered to valid hosts of that clitic | Favorable: removes broken contractions (`aren of`, `didn 2009`); costs structural leakage (clitic positions and types are public) |
| Keyword detection (A2) | KeyBERT | all-MiniLM-L6-v2, unigrams, English stop words, top_n = max(1, round(0.4 × content tokens)); clitic tokens and n't hosts never keywords (D6) | Neutral; the 0.4 ratio is a guess |
| Alternative keyword mapping (A3) | Keyword replaced by an alternative from a context relation; Table 1 shows **semantically related** alternatives | One context per conversation = its keyword set; public list C of all train (and evaluated) conversations' keyword sets; a wrong key picks **another conversation's** set | **Unfavorable, likely underestimates B1**: decoy keywords are topically consistent across turns but unrelated to the real topic and to the surrounding generated words; a related-word mapping as in Table 1 could look more natural |
| Context list content (D2) | Not specified | C contains the evaluated dialogs' own keyword sets | Leakage reported; no effect on the decoy-vs-real attacks beyond the keyword source |
| General seed table (A4, D5, D8) | ELECTRA masked LM over the masked sentence | google/electra-base-generator, left-to-right filling; table = top-K single wordpieces that are ASCII, not on the LDNOOBW bad-word list, not `'`; host positions filtered (D6); **K calibrated on validation** (D8) | Favorable: removes non-ASCII punctuation and profanity tells; K is tuned for fluency matching |
| Out-of-table words (A5) | Not addressed | Forced to keyword status, message re-encoded | Unfavorable side: forced keywords are copied from another context in decoys; larger K forces fewer |
| Yes/No table (A6) | Yes/No question first word from a table | 20 auxiliaries; only if the message has `?`, token 0 is not a keyword and not a clitic host | Neutral |
| Pronoun table (A7, D3, D7) | Pronoun table, presence and type in the identifier | Three cases (subject / object / possessive) from spaCy en_core_web_sm; resampled within the case; consistency bit = 1 iff the case-aware pair map of the previous message's pronoun reproduces the real one; clitic hosts filtered | Favorable: no case errors (`thank they`); costs 1 extra bit of leakage per pronoun |
| Seed encoding (A8, D4) | 16 bits per word, seed 0 for keywords | i + n·r over the actual table size; 32-bit context ID; no seed for clitic tokens | Neutral (near-uniform decoding); shorter wire size |
| Cipher (A9) | AES with the user's key; identifier sent with the ciphertext | Argon2id + AES-256-CTR, no MAC, identifier in clear | Neutral for indistinguishability |
| Real side (A10) | — | B1_real = B1-normalized plaintext | Favorable: like-for-like comparison |
| Temperature (A11) | — | None (uniform table choice) | — |
| Attacker (D1) | — | A_DTE degenerate; A_rank (ELECTRA rank / log-prob) is the scheme-aware attacker | Unfavorable but correct: real tokens sit at the top of their tables, decoy tokens are uniform |

**Note on A3.** Firza & Barmawi's Table 1 shows alternative keywords that are semantically related to the real
keyword (a decoy keeps the topic). Our A3 draws the decoy keyword set from another conversation of the public list,
which keeps the decoy keywords consistent across turns but unrelated to the real topic. B1's decoy quality (FED,
lexical, A_stat / A_PPL) may therefore be **underestimated** relative to a mapping that follows Table 1 more
closely; the paper does not specify how related alternatives are found, so we could not implement that faithfully.

## What the paper states (implemented as stated)

Per chat message: (1) keyword processing — KeyBERT keyword detection, alternative keyword mapping, identifier;
(2) seed tables — a Yes/No-question first-word table, a pronoun table, and a general table from the ELECTRA masked LM
over the masked sentence (non-keywords → `[MASK]`); (3) encryption — each non-keyword word → its index in its seed
table (the DTE), keyword seeds = 0, 16 bits per word, AES with the user's key; keyword IDs encrypted with the same key;
the identifier is sent with the ciphertext. Decryption: AES-decrypt, keyword ID' mod (table size) → keyword, masked
sentence from keyword code + keywords, each word seed' mod (table size) → word (Eq. 18), Yes/No status = 1 → first word
from the Yes/No table, pronouns from the pronoun table.

## Assumptions

**A1 Tokenization.** Lowercase; a token is a run of `[a-z0-9]` or any single other non-space character
(`b1.tokenize`). Detokenization joins with spaces except: no space before `. , ! ? ; : % ) ] } ' - /`, none after
`( [ { $ ' - /`, none inside numbers (`5.50`, `10,000`, `3:30`). Two word tokens are always separated by a space, so
`tokenize(detokenize(t)) == t` for every token list (tested on all 7,716 test messages). `don't` is three tokens
`don ' t`, each a single ELECTRA wordpiece.

**A2 Keywords.** KeyBERT with `all-MiniLM-L6-v2` (keybert 0.9.0, sentence-transformers 5.1.2), unigrams,
`stop_words="english"` (sklearn list), run on the detokenized lowercase message. `top_n = max(1, round(0.4 × content
tokens))`, rounding half up; content tokens = tokens of ≥ 2 characters `[a-z0-9]` not in the stop list (what KeyBERT's
CountVectorizer can return). A message without content tokens gets no keyword. Every occurrence of a returned keyword
in the message is a keyword position. Messages with the same `top_n` are passed to KeyBERT as one batch.

**A3 Alternative keyword mapping (context relation).** One context per conversation: the ordered set (first
appearance) of all its keyword tokens (KeyBERT + forced, A5). Public list C = the non-empty contexts of all
`data/processed/dialogs_train.jsonl` dialogs (full length) followed by those of the evaluated dialogs (cut to the
evaluated length), deduplicated (first occurrence wins), ≤ 65,535 entries (checked). C is built separately for the
8-turn and the 10-turn run, because the evaluated contexts depend on the cut. The real conversation's context ID is the
index of its own entry. Per keyword token, the keyword ID is its index in the conversation's context. Decryption:
context' = C[ID' mod |C|], keyword = context'[kwID' mod |context'|]. Decoy keywords are therefore drawn from one other
conversation's keyword set and stay consistent across turns (the paper's Table 1 example).
Train contexts are computed with the same forced-keyword rule as the evaluated ones, so a decoy context is not
distinguishable from a real one by the absence of forced keywords.

**A4 General table.** `google/electra-base-generator`, top-K per mask (50 in v1; calibrated in v2, D8),
**left-to-right filling**: general
positions are filled in token order, each predicted from one forward pass with the tokens filled so far in place and
the later general positions still `[MASK]` (real tokens at encryption, decoded tokens at decryption). Keyword,
Yes/No and pronoun positions are known before filling starts (they do not use the MLM). Table entries: single
wordpieces that are valid A1 tokens; special tokens, `[unused…]`, `[UNK]` and `##` pieces are excluded. The MLM input
is the message alone (`[CLS] … [SEP]`), without earlier turns. Implementation details that do not change the scheme:
the table is the top-50 by logit (ties → lower id) but **ordered by token id**, so that the index of a word does not
depend on the order of near-tied logits (the DTE is uniform over the table, so the order is irrelevant to the
distribution); and the correct-key decryption runs with batch 1, the same batch shape as encryption, while the 99
wrong keys of a dialog are batched (padding can change logits in the last bits, which only affects decoy text).

**A5 Out-of-table words.** A real non-keyword token that is not a single allowed wordpiece is forced to keyword status
up front. A real general token outside its top-50 table is forced to keyword status and the message is re-encoded
from scratch (the forced token changes every later and earlier table, because it is no longer masked); this repeats
until no token is forced (it ends because the forced set only grows). Forced keywords join the conversation's
context. Reported: forced-keyword rate per token, per non-KeyBERT token, per message, and in the train corpus.

**A6 Yes/No table.** `am is are was were do does did have has had can could will would shall should may might must`
(this order = ID; 20 words). Yes/No status = 1 iff the first token is in the table, the message contains `?`, and the
first token is not a keyword. Then token 0 is encoded in the Yes/No table instead of the general table.

**A7 / D3 Pronoun table (paper rule; the real pronoun is never copied from the identifier).** *v1 types below; v2
replaces them by three cases and a case-aware pair map (D7), and filters clitic hosts (D6).* Personal `i you we he she
they me us him her them` (11), possessive `my your our his her their mine yours ours theirs` (10); `her` is typed
personal. Every non-keyword pronoun token (outside a Yes/No position 0) is a pronoun position. The identifier carries
only, per position, **presence**, **type** and a **consistency bit**. Each pronoun position gets an encrypted 16-bit
seed into the table of its type: pronoun' = P_type[seed' mod |P_type|]. If consistency = 1, the decoded pronoun is
replaced by pairmap(reference), where the reference is the first pronoun of the same type in the previous decoded
message. Pair map (the speaker always changes between turns): i→you, me→you, we→you, us→you, you→i, my→your,
our→your, your→my, mine→yours, yours→mine, every other pronoun → itself. At encryption, consistency = 1 only if that
rule reproduces the real pronoun exactly (so the round trip stays exact); the first message always has consistency 0.
The seed of a consistency-1 position still encodes the real pronoun's index, so every pronoun position has a seed.

**A8 Seed encoding.** 16 bits per token, big-endian. Index i of a table of size n is sent as i + n·r, r uniform in
[0, ⌊65536/n⌋ − 1], so a uniform wrong-key seed decodes to i with probability within 1/1310 of 1/n for n = 50. Keyword
tokens have word seed 0; their value is the keyword ID (also i + n·r over |context|).

**A9 Crypto (same primitives as our scheme).** Argon2id (t = 3, m = 64 MiB, p = 4) → 256-bit key, from a random
16-character password and a random 16-byte salt per dialog. AES-256-CTR with a fresh 16-byte nonce per message over
`word seeds ‖ keyword IDs`, and once per conversation over the context ID; no MAC, no padding. The identifier (keyword
code, Yes/No status, pronoun presence / type / consistency) is sent **in clear**, as in the paper. **Structural
leakage**: the number of tokens, the keyword positions, the number of keywords (ciphertext length), the Yes/No status,
and pronoun presence + type + consistency per position. The pronoun values themselves, the Yes/No word and the keyword
values are encrypted. Wire size per message = 16 (nonce) + 2·tokens + 2·keywords bytes + identifier
(tokens + 1 + tokens + 2·pronouns bits, rounded up; v2: 2·(tokens − clitic tokens) seed bytes and identifier
tokens + 1 + tokens + 3·pronouns + tokens + 3·clitics bits, D6/D7), plus 20 bytes per conversation for the context ID, against a fixed
144 bytes per message for A1–A4/B2 (16-byte nonce + 1024-bit seed).

**A10 Real side.** For every B1 comparison the real conversation is **B1_real** = the plaintext after A1 normalization,
which equals the correct-key decryption; `b1_decoys.py` asserts this for every message and stops otherwise. FED and
lexical numbers are reported against both B1_real (like for like) and the original real dialogs.

**A11 No temperature calibration.** B1 does not sample from an LM: a wrong key picks uniformly from each table.

## Decisions after review (D1–D4)

**D1 A_DTE is degenerate for B1; A_rank (S4r) is the comparable scheme-aware attacker.** B1's DTE likelihood of a
candidate under a uniform seed is

  −log2 P(candidate) = log2|C| + Σ_messages [ Σ_keyword slots log2|context'| + Yes/No·log2 20
  + Σ_pronouns with consistency 0 log2|P_type| + Σ_general tokens log2 50 ]

(`b1.dte_bits`; bits per message and per token are the S4 features, as for A1–A4/B2). Every term except
log2|context'| is fixed by the clear identifier, which is the same for all 100 decryptions of one ciphertext and for a
real dialog and its decoy. A_DTE can therefore only use |context'|, and an AUC near 0.5 says nothing about B1's
security. The comparable scheme-aware attacker is **A_rank (S4r)**: it recomputes the left-to-right ELECTRA tables from
the candidate itself (it knows the scheme and the clear identifier) and uses the mean rank of each decoded general
token inside its table and its mean log-probability under ELECTRA. Under a wrong key these tokens are uniform over the
table (rank uniform on 0..49, tested); real text concentrates on the top ranks. The values are computed during
decryption, which runs exactly that recomputation.

**D2 The public context list C contains the evaluated dialogs' keyword sets.** Per A3 the real context ID points to
the conversation's own entry, so every evaluated dialog's keyword set (KeyBERT + forced keywords) is in C in clear.
This is part of B1 as reimplemented and is reported as leakage: an observer knows the real keyword set is one of |C|
public sets, and decoys may carry another evaluated dialog's keywords.

**D3** Pronoun rule above (A7 / D3).

**D4 32-bit context ID.** With |C| ≈ 9,300 a 16-bit ID mod |C| would give the first ≈ 470 contexts ~14% more
probability than the rest; 32 bits reduce the bias to ~10⁻⁵ (tested).

## Fixes after the first smoke test (D5–D8, scheme v2)

The v1 smoke test (5 dialogs, `outputs/b1/smoke_v1.log`) showed non-ASCII punctuation in 11.3% of wrong-key messages
(none in real text), profanity, and broken contractions (`aren of`, `didn 2009`, `she'more'but`). The paper is silent on
all three; each fix is the option most favorable to B1.

**D5 Seed-table vocabulary (extends A4).** A wordpiece may enter a general table only if it is one A1 token, ASCII,
not a single-token entry of the LDNOOBW English bad-word list (`src/b1_bad_words_en.txt`, 277 single tokens, 44 of them
in the ELECTRA vocabulary), and not the apostrophe. A real token outside this vocabulary is forced to keyword status
(A5), so the round trip stays exact (e.g. "escort", "sexual", or an apostrophe used as a quote in real text).
Residual: such a forced token joins its conversation's context (A3), so a decoy that draws that context can copy it
(in the v2 smoke test 6 of 3,960 wrong-key messages contained an em-dash from a train context). Removing it from the
context would break that conversation's own round trip, so it stays.

**D6 Clitics (extends A1, A2, A6, A7).** A clitic is `'` followed by `t s ve re ll m d`, preceded by a word token
(the host): `don ' t`, `it ' s`, `i ' m`, also stacked `shouldn ' t ' ve`. Both clitic tokens get role **c**: they are
copied in clear (the identifier carries a presence bit per token and 3 bits per clitic type) and get no seed. This is
structural leakage on top of A9. The host keeps its role but its table is restricted to valid hosts of that clitic:
- n't: `don doesn didn isn aren wasn weren haven hasn hadn can couldn wouldn shouldn won mustn needn` (do does did is are
  was were have has had can could would should won must need in A1 tokenization; mustn / needn are two ELECTRA
  wordpieces and can never be drawn, so a real one is forced).
- 's 've 're 'll 'm 'd: the words hosting that clitic at least twice in `dialogs_train.jsonl`. These are pronouns and
  nouns plus the demonstrative / interrogative / existential words DailyDialog attaches them to (`that's`, `what's`,
  `there's`, `let's`, `how's`): restricting to a strict pronoun / noun list would force those very common hosts to
  keywords, which is worse for B1. Sizes: 's 222, 'd 14, 'll 10, 've 9, 're 7, 'm 2 (i, yes).
- General host: ELECTRA top-K inside the host set (so |table| ≤ K, recorded per slot and used by the seed codec and by
  A_DTE). Pronoun host: the pronoun is a subject pronoun and its case table is filtered to the hosts (`'m` → [i]); a
  consistency-1 pronoun whose pair-mapped value does not fit the clitic under a wrong key keeps its table pick. A real
  pronoun not in its filtered table is left to the general host table.
- An n't host is never a KeyBERT keyword (another context's keyword before n't is always ungrammatical); clitic tokens
  are never keywords; a Yes/No first word that hosts a clitic (`can't you …?`) is a general host instead.
- The apostrophe is excluded from the general tables (D5), so a decoy never creates a new apostrophe.

**D7 Pronoun cases (replaces the type of A7 / D3).** Three cases, resampled within the case:
subject `i you we he she they`, object `me you us him her them`, possessive `my your our his her their mine yours ours
theirs`. Ambiguous tokens are resolved on the plaintext with spaCy `en_core_web_sm` 3.8 (tagger + parser on the A1
tokens as given): `you` is subject iff its dependency is nsubj / nsubjpass / csubj / csubjpass / expl, else object;
`her` is possessive iff tagged PRP$, else object. The case is sent in the identifier (2 bits instead of 1). The
consistency-bit rule is unchanged, with the pair map applied per case so that it stays inside the case table:
subject i/we → you, you → i; object me/us → you, you → me; possessive my/our → your, your → my, mine ↔ yours; every
other pronoun to itself. The reference is the first pronoun of the same case in the previous decoded message.

**D8 Calibrated K.** K ∈ {5, 10, 20, 50}, chosen on 30 validation dialogs (8 turns, `random.Random(42)` sample of
`dialogs_validation.jsonl`; never test) as the K minimizing |mean gpt2-large bits/token(decoy) − mean bits/token
(B1_real)|, with bits/token = `eval_security.s2_logppl` / ln 2, averaged per dialog over 10 wrong keys. For speed the
calibration's context list uses the first 500 train dialogs (+ the validation contexts) at each K. Ties: fewer forced
keywords. Results: `outputs/b1/k_calibration.md`.

## Evaluation protocol choices

- **Dialogs**: exactly the real dialogs FED scored (8 turns: 478 IDs from `outputs/fed_478/scores_conditional.csv`;
  10 turns: 322 IDs from `outputs/fed_t10/scores_conditional.csv`; same order, which matches
  `eval_fed.real_dialogs(test, n, turns, seed=42)`), cut to that length.
- **Wrong keys**: uniform 32-byte keys (KDF modeled as a random oracle; running Argon2 on 99 random passwords per
  dialog would add ≈ 80k derivations at 64 MiB). The existing A/B2 decoys use no AES at all: `scripts/eval_dte.py`,
  `decoys()`, draws each wrong-key seed directly as
  `drng = random.Random(a.seed + 1)` … `drng.randbytes(a.seed_bits // 8)`.
- **Seeds**: every random choice of a dialog comes from `random.Random(sha256("42|<dialog id>|<purpose>"))` with purposes
  `password`, `encrypt`, `wrong-keys`, so results do not depend on iteration order and resuming is exact.
- **Decoy for FED / lexical / A_KL / distinguishing**: the decryption under wrong key 1 (candidate 1 of 100). One decoy
  per real dialog, paired by dialog ID, because B1 decoys depend on the plaintext through the identifier.
- **Key guessing**: per dialog, the 100 decryptions of its own ciphertext (candidate 0 = correct key). A shared decoy
  pool, as for A1–A4/B2, is not valid for B1. Each candidate is scored by the fold model that did not train on that
  dialog; ranked by P(real), ties against the attacker.
- **Distinguishers**: same logistic regression and metrics as `eval_security.py`, but 5-fold **StratifiedGroupKFold by
  dialog**, so a decoy is never scored by a model trained on its own real dialog.
- **Level 0** for B1: a decoy message is rejectable if it is not B1-normalized, empty, or contains `[unk]`.
- **Length-only attacker**: real vs decoy and key guessing by bytes per message are at chance by construction (every
  decryption of a ciphertext has the same structure). The length leakage concerns the plaintext and is reported as
  Spearman(bytes, tokens) and as the identifier anonymity set (how many train messages share the signature).
- **Comparison rows** (A1–A4 at T*, B2 at T = 1) are recomputed from their saved out-of-fold scores with the same
  functions: point estimates equal their summaries; CIs are re-bootstrapped.
