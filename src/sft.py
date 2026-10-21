"""Per-turn fine-tuning examples built with the same DialogueState as the DTE.

An example is (prompt ids, message ids): the prompt is exactly what the DTE feeds the LM for that turn under some
variant, and the loss covers only the message `" {text}\\n"`. Each turn draws its variant (and graph size) at random,
which is the context dropout of docs/experiment_design.md: one adapter serves A1-A5.
"""
import json
import math
import random

import torch

from context import DialogueState, variants
from dailydialog import PROCESSED_DIR, message_text
from graph import Facts


def load_dialogs(split, limit=None, seed=0, extractor="spacy"):
    """Processed dialogs with the cached facts of `extractor` (notebooks/03_graph_extraction.ipynb) per turn."""
    with open(PROCESSED_DIR / f"dialogs_{split}.jsonl", encoding="utf-8") as f:
        ds = [json.loads(l) for l in f]
    with open(PROCESSED_DIR / "graph" / f"{extractor}_{split}.jsonl", encoding="utf-8") as f:
        facts = {r["id"]: [Facts.from_dict(x) for x in r["facts"]] for r in map(json.loads, f)}
    for d in ds:
        d["facts"] = facts[d["id"]]
    if limit is not None and limit < len(ds):
        ds = random.Random(seed).sample(ds, limit)
    return ds


def _lookup(dialog):
    """Extractor that returns the cached facts of this dialog's own turns."""
    table = dict(zip(dialog["utterances"], dialog["facts"]))
    return lambda text: table[text]


def build_examples(dialogs, tok, variant_names, k=2, max_entities=(10,), rng=None):
    """One example per turn. With rng, each turn draws a variant and graph size; without, every combination is kept."""
    vs, out = variants(k), []
    combos = [(v, g) for v in variant_names for g in max_entities]
    for d in dialogs:
        ext = _lookup(d)
        states = {c: DialogueState(vs[c[0]], tok, ext, max_entities=c[1]) for c in combos}
        for i, text in enumerate(d["utterances"]):
            msg = tok.encode(message_text(text))
            for c in ([rng.choice(combos)] if rng is not None else combos):
                out.append({"variant": c[0], "graph_size": c[1], "prompt": states[c].prompt_ids(), "msg": msg,
                            "text": text, "dialog": d["id"], "turn": i})
            for st in states.values():
                st.append(text)
    return out


def batches(examples, max_tokens, max_batch=64, rng=None):
    """Length-sorted batches under a padded-token budget; shuffled batch order when rng is given."""
    order = sorted(range(len(examples)), key=lambda j: len(examples[j]["prompt"]) + len(examples[j]["msg"]))
    out, cur, longest = [], [], 0
    for j in order:
        n = len(examples[j]["prompt"]) + len(examples[j]["msg"])
        if cur and (max(longest, n) * (len(cur) + 1) > max_tokens or len(cur) >= max_batch):
            out.append(cur)
            cur, longest = [], 0
        cur.append(j)
        longest = max(longest, n)
    if cur:
        out.append(cur)
    if rng is not None:
        rng.shuffle(out)
    return out


def collate(examples, idx, pad_id, device):
    seqs = [examples[j]["prompt"] + examples[j]["msg"] for j in idx]
    T = max(map(len, seqs))
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), T), dtype=torch.long)
    target = torch.zeros((len(seqs), T), dtype=torch.bool)  # positions whose token is a message token
    for b, (j, s) in enumerate(zip(idx, seqs)):
        ids[b, :len(s)] = torch.tensor(s)
        attn[b, :len(s)] = 1
        target[b, len(examples[j]["prompt"]):len(s)] = True
    return ids.to(device), attn.to(device), target.to(device)


def message_nll(model, ids, attn, target):
    """Summed NLL (nats) of the message tokens per sequence. Projects only the needed positions to the vocabulary."""
    hidden = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
    pred = target[:, 1:]  # hidden at position t predicts token t+1
    logits = model.lm_head(hidden[:, :-1][pred]).float()
    nll = torch.nn.functional.cross_entropy(logits, ids[:, 1:][pred], reduction="none")
    full = torch.zeros(pred.shape, device=ids.device, dtype=nll.dtype)
    full[pred] = nll  # scatter without accumulation, so it also runs under torch.use_deterministic_algorithms
    return full.sum(1), int(pred.sum())


@torch.no_grad()
def message_bits(model, examples, pad_id, device, max_tokens=8192, autocast=True):
    """Bits of each example's message under teacher forcing (no masking or quantization), in example order."""
    model.eval()
    bits = [0.0] * len(examples)
    for idx in batches(examples, max_tokens):
        ids, attn, target = collate(examples, idx, pad_id, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast and device == "cuda"):
            per_seq, _ = message_nll(model, ids, attn, target)
        for j, nll in zip(idx, per_seq.tolist()):
            bits[j] = nll / math.log(2)
    return bits


def evaluate(model, examples, pad_id, device, max_tokens=8192, autocast=True):
    """Mean bits per message and per token, overall and per variant."""
    sums = {}
    for e, b in zip(examples, message_bits(model, examples, pad_id, device, max_tokens, autocast)):
        s = sums.setdefault(e["variant"], [0.0, 0, 0])
        s[0] += b
        s[1] += 1
        s[2] += len(e["msg"])
    res = {v: {"bits_per_msg": s[0] / s[1], "bits_per_token": s[0] / s[2], "messages": s[1]} for v, s in sorted(sums.items())}
    tot = [sum(s[i] for s in sums.values()) for i in range(3)]
    res["all"] = {"bits_per_msg": tot[0] / tot[1], "bits_per_token": tot[0] / tot[2], "messages": tot[1]}
    return res
