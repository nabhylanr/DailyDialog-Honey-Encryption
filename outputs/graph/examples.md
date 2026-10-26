## validation-00077

```
A: Hey, buddy, can't you see there's a line?
B: Oh, sorry. I didn't know.
A: What? You haven't taken the bus before?
B: No, I'm afraid not.
A: Well, you have to wait in line like everyone else. Besides, you should let old people on first.
B: Sorry.
A: It's all right. Where are you going?
B: I wanted to see the White House.
A: Oh, well you don't want this bus, anyway. It goes to Georgetown.
B: Oh, no.
A: It's all right, though. Just get off at the next stop and catch the 79A.
B: Oh, well thank you very much.
A: You're welcome.
```

**rule** (G2, setelah giliran terakhir)

```
[DialogueGraph]
Topics: bus, line, welcome, catch, stop
Entities:
- White House | speaker=B | turn=8
- Georgetown | speaker=A | turn=9
[/DialogueGraph]
```

**spacy** (G2, setelah giliran terakhir)

```
[DialogueGraph]
Topics: bus, line, stop, people, buddy
Relations:
- (B, take, bus)
- (B, wait in, line)
- (B, let, old people)
- (B, see, White House)
- (B, want, bus)
- (it, go to, Georgetown)
- (B, get at, next stop)
- (B, catch, 79A)
[/DialogueGraph]
```

## validation-00668

```
A: Come in and sit down, Jack. Now, what's the trouble?
B: I've got a terrible pain in my stomach, Doctor.
A: I see. When did it start?
B: It started yesterday. I didn't eat any supper.
A: Have you got a temperature?
B: I think so. I feel very hot.
A: Let's see. Yes. You've got quite a high temperature.
B: I've got an awful headache, too, and my throat hurts.
A: Hm... I think you've got the flu.
B: Is it serious?
A: No, not at all, but you must stay in bed for three days and take this medicine.
B: How often must I take it?
A: Three times a day after meals.
B: Thank you, Doctor. Goodbye.
```

**rule** (G2, setelah giliran terakhir)

```
[DialogueGraph]
Topics: temperature, goodbye, day, meals, times
Entities:
- Jack | speaker=A | turn=1
- Doctor | speaker=B | turn=14
[/DialogueGraph]
```

**spacy** (G2, setelah giliran terakhir)

```
[DialogueGraph]
Topics: doctor, temperature, goodbye, day, meal
Entities:
- Jack | speaker=A | turn=1
- yesterday | speaker=B | turn=4
Relations:
- (B, get, terrible pain)
- (B, eat, supper)
- (B, get, temperature)
- (B, get, high temperature)
- (B, get, awful headache)
- (B, get, flu)
- (B, stay in, bed)
- (B, stay for, three days)
- (B, take, medicine)
[/DialogueGraph]
```

## validation-00826

```
A: Do you develop films here?
B: Yes, we shall. What size do you like?
A: Well, the 4 x 6 is fine.
B: Which do you prefer, color or black and white?
A: The last one is black and white, all the rest should need color.
B: OK.
A: I hope they will come out well. When should I pick them up?
B: They will be ready at noon tomorrow. Each negative develops one print, right?
A: Yes, it is. And develop them as glossy as possible.
B: No problem. Do you need another film?
A: Yes, a roll of Kodak film please.
B: It is totally $20 including the deposit for films.
```

**rule** (G2, setelah giliran terakhir)

```
[DialogueGraph]
Topics: films, film, develop, black, color
Entities:
- Kodak | speaker=A | turn=11
[/DialogueGraph]
```

**spacy** (G2, setelah giliran terakhir)

```
[DialogueGraph]
Topics: film, color, deposit, roll, problem
Entities:
- 6 | speaker=A | turn=3
- noon | speaker=B | turn=8
- tomorrow | speaker=B | turn=8
- Kodak | speaker=A | turn=11
- 20 | speaker=B | turn=12
Relations:
- (B, develop, films)
- (rest, need, color)
- (negative, develop, one print)
- (A, need, film)
- (B, include, deposit)
[/DialogueGraph]
```
