# B1: calibration of the ELECTRA top-K (D8)

30 validation dialogs (dialogs_validation.jsonl, random.Random(42) sample of those with ≥ 8 non-empty turns, cut to 8); never test. Per dialog the B1_real dialog and 10 wrong-key decryptions. Bits/token: gpt2-large mean NLL of the message tokens of "A: …\nB: …" (eval_security.s2_logppl) / ln 2, averaged per dialog over the wrong keys, then over dialogs. C = first 500 train dialogs + the validation contexts, at the same K. **Chosen K = 5** (smallest |gap|).

| K | gap \|decoy − real\| | decoy bits/token | real bits/token | forced keywords (% tokens) | forced (% non-KeyBERT tokens) | all keywords (% tokens) | round trip | \|C\| |
|---|---|---|---|---|---|---|---|---|
| 5 **(chosen)** | 4.142 | 8.188 | 4.046 | 23.9 | 27.9 | 38.1 | 240/240 | 526 |
| 10 | 4.317 | 8.363 | 4.046 | 17.2 | 20.1 | 31.3 | 240/240 | 527 |
| 20 | 4.734 | 8.779 | 4.046 | 13.0 | 15.1 | 27.1 | 240/240 | 526 |
| 50 | 5.400 | 9.446 | 4.046 | 7.5 | 8.8 | 21.6 | 240/240 | 524 |

## Example decoys (wrong key 1, first 3 validation dialogs, first 3 turns)

### K = 5

**validation-00020**

- real: hi, mark.
  decoy: noticed he should-
- real: hi, bill. i'd like to take the apartment i looked at yesterday.
  decoy: gloves, by all you'd ever actually noticed and wanting they already are there-
- real: all right.
  decoy: the dark.

**validation-00021**

- real: good morning! what can i do for you?
  decoy: the, now movie where he can watch you!
- real: i'm thinking of travelling to suzhou in july. could you recommend some tourist programs for that?
  decoy: i'm never even talking up on this on the 1994 he yes chocolates awards am gonna have.
- real: with pleasure. we arrange two kinds of tourist programs for suzhou, a six-day tour by train and a five-day flying journey.
  decoy: yes life behind you in talking also the people people was unbelievable, it impressed the audience. in 6 years we had spoken to people yeah.

**validation-00024**

- real: can i help you?
  decoy: could they harvard us?
- real: yes, do you have any rooms available?
  decoy: like this one they say " sorry,!
- real: a single?
  decoy: just perfect "

### K = 10

**validation-00020**

- real: hi, mark.
  decoy: nice in life-
- real: hi, bill. i'd like to take the apartment i looked at yesterday.
  decoy: like some seafood " you'd expect people see. yes they see seafood.)
- real: all right.
  decoy: well actually)

**validation-00021**

- real: good morning! what can i do for you?
  decoy: our computer were not when you were at us!
- real: i'm thinking of travelling to suzhou in july. could you recommend some tourist programs for that?
  decoy: i'm accuse me computer were the main computer but were i, i computer were the server >
- real: with pleasure. we arrange two kinds of tourist programs for suzhou, a six-day tour by train and a five-day flying journey.
  decoy: access computer we we were the stealing the stealing the stealing the thieves a stealing a software accuse you the taking your personal computer no computer accuse us

**validation-00024**

- real: can i help you?
  decoy: could they when us?
- real: yes, do you have any rooms available?
  decoy: when that was they left out waiting forever!
- real: a single?
  decoy: now come?

### K = 20

**validation-00020**

- real: hi, mark.
  decoy: warn. hurt)
- real: hi, bill. i'd like to take the apartment i looked at yesterday.
  decoy: warn us easy; we'd dangerous a couple from diving they dangerous them quick so
- real: all right.
  decoy: great sounds but

**validation-00021**

- real: good morning! what can i do for you?
  decoy: like gump and me as you sing against us?
- real: i'm thinking of travelling to suzhou in july. could you recommend some tourist programs for that?
  decoy: i'm all right forrest came on but sure made believe i ran over trouble 6 days back,
- real: with pleasure. we arrange two kinds of tourist programs for suzhou, a six-day tour by train and a five-day flying journey.
  decoy: life deserves something we gonna yes'cause six trouble by 6 to august 1994 to see yeah this gucci won go off for everyone together gump it

**validation-00024**

- real: can i help you?
  decoy: could they gates us >
- real: yes, do you have any rooms available?
  decoy: barb said " they came into harvard "?
- real: a single?
  decoy: so please me

### K = 50

**validation-00020**

- real: hi, mark.
  decoy: coming past lee/
- real: hi, bill. i'd like to take the apartment i looked at yesterday.
  decoy: liked uncle linda what they'd met as a peggy lee she merry childhood bond!
- real: all right.
  decoy: just coming door

**validation-00021**

- real: good morning! what can i do for you?
  decoy: children celebrate each week before i could show them so
- real: i'm thinking of travelling to suzhou in july. could you recommend some tourist programs for that?
  decoy: i'm happy having managed several join his route along until you join you parade zhongshan with me so
- real: with pleasure. we arrange two kinds of tourist programs for suzhou, a six-day tour by train and a five-day flying journey.
  decoy: day national stadium we route we pride parade national bank/city school board state school districts route flags parade for those high kids which celebrate celebrate here

**validation-00024**

- real: can i help you?
  decoy: had they hard her ~
- real: yes, do you have any rooms available?
  decoy: hard so soon they had to favor first "
- real: a single?
  decoy: perfect score dan
