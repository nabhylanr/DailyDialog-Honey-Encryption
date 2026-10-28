"""FED (Mehri & Eskenazi, 2020) with DialoGPT-large on wrong-key decoys and on real test conversations.

Follows the reference implementation (github.com/Shikib/fed, fed.py): a conversation is "<|endoftext|> t1 <|endoftext|>
t2 ...", a follow-up m is appended as " <|endoftext|> m", and a quality's score is the mean loss of its negative
follow-ups minus the mean loss of its positive ones (an empty list counts 0), so higher is better.

Two losses are reported. "conditional" (main) is the mean NLL of the follow-up tokens given the conversation, the
quantity the FED paper describes. "reference" is what fed.py computes: the LM loss of the whole string, context
included. With an empty positive list (relevant, correct, coherent, depth, ...) the reference score is then mostly the
perplexity of the conversation itself, so text DialoGPT finds odd scores *higher*; it is kept only for comparison.
Turn-level qualities score each turn i >= 1 with turns <= i as the conversation and are averaged over turns;
dialog-level qualities score the whole conversation once.

Real conversations are test dialogs with at least --turns turns, cut to --turns, so they have the same length as the
decoys. Scores depend on length, so only compare sources with the same number of turns.

Deviations from the reference: the conversation is run once and its KV cache is shared by the follow-ups (same losses
up to float error), and a conversation that does not fit in 1024 tokens with the longest follow-up keeps its last
tokens; the share of cut contexts is reported per source.

    python scripts/eval_dte.py --decoys-only --model Qwen/Qwen2.5-0.5B --adapter outputs/runs/lora_base_r16_lr0.0001 --decoy-variants A1,A4 --n-decoy 300 --out outputs/fed/decoys_a
    python scripts/eval_dte.py --decoys-only --model gpt2-medium --saac-delta 0.01 --decoy-variants B2 --n-decoy 300 --out outputs/fed/decoys_b2
    python scripts/eval_fed.py --decoys outputs/fed/decoys_a/decoys.jsonl outputs/fed/decoys_b2/decoys.jsonl --out outputs/fed

Writes <out>/report.json, scores_conditional.csv and scores_reference.csv (one row per conversation) and summary.md.
Scores are checkpointed to <out>/progress.jsonl as they are computed; rerunning the same command resumes from it.
--reuse-real takes the real-conversation scores from another run's progress.jsonl (same model, split, n, turns, seed).
"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dailydialog import PROCESSED_DIR

TURN_LEVEL = {
    "interesting": {"positive": ["Wow that is really interesting.", "That's really interesting!",
                                 "Cool! That sounds super interesting."],
                    "negative": ["That's not very interesting.", "That's really boring.",
                                 "That was a really boring response."]},
    "engaging": {"positive": ["Wow! That's really cool!", "Tell me more!",
                              "I'm really interested in learning more about this."],
                 "negative": ["Let's change the topic.", "I don't really care. That's pretty boring.",
                              "I want to talk about something else."]},
    "specific": {"positive": ["That's good to know. Cool!", "I see, that's interesting.", "That's a good point."],
                 "negative": ["That's a very generic response.", "Not really relevant here.",
                              "That's not really relevant here."]},
    "relevant": {"positive": [],
                 "negative": ["That's not even related to what I said.", "Don't change the topic!",
                              "Why are you changing the topic?"]},
    "correct": {"positive": [],
                "negative": ["You're not understanding me!", "I am so confused right now!",
                             "I don't understand what you're saying."]},
    "semantically appropriate": {"positive": ["That makes sense!", "You have a good point."],
                                 "negative": ["That makes no sense!"]},
    "understandable": {"positive": ["That makes sense!", "You have a good point."],
                       "negative": ["I don't understand at all!", "I'm so confused!", "That makes no sense!",
                                    "What does that even mean?"]},
    "fluent": {"positive": ["That makes sense!", "You have a good point."],
               "negative": ["Is that real English?", "I'm so confused right now!", "That makes no sense!"]},
}

DIALOG_LEVEL = {
    "coherent": {"positive": [],
                 "negative": ["You're making no sense at all.", "You're changing the topic so much!",
                              "You are so confusing."]},
    "error recovery": {"positive": [],
                       "negative": ["I am so confused right now.", "You're really confusing.",
                                    "I don't understand what you're saying."]},
    "consistent": {"positive": [], "negative": ["That's not what you said earlier!", "Stop contradicting yourself!"]},
    "diverse": {"positive": [],
                "negative": ["Stop saying the same thing repeatedly.", "Why are you repeating yourself?",
                             "Stop repeating yourself!"]},
    "depth": {"positive": [], "negative": ["Stop changing the topic so much.", "Don't change the topic!"]},
    "likeable": {"positive": ["I like you!", "You're super polite and fun to talk to", "Great talking to you."],
                 "negative": ["You're not very nice.", "You're not very fun to talk to.", "I don't like you."]},
    "understand": {"positive": [],
                   "negative": ["You're not understanding me!", "What are you trying to say?",
                                "I don't understand what you're saying."]},
    "flexible": {"positive": ["You're very easy to talk to!", "Wow you can talk about a lot of things!"],
                 "negative": ["I don't want to talk about that!", "Do you know how to talk about something else?"]},
    "informative": {"positive": ["Thanks for all the information!", "Wow that's a lot of information.",
                                 "You know a lot of facts!"],
                    "negative": ["You're really boring.", "You don't really know much."]},
    "inquisitive": {"positive": ["You ask a lot of questions!", "That's a lot of questions!"],
                    "negative": ["You don't ask many questions.", "You don't seem interested."]},
}

# Qualities named in docs/experiment_design.md. FED has "coherent" at dialog level only.
DESIGN = ["turn/interesting", "turn/relevant", "turn/understandable", "dialog/coherent",
          "dialog/depth", "dialog/diverse", "dialog/flexible", "dialog/error recovery"]

EOT = "<|endoftext|>"


class FED:
    def __init__(self, name, device, dtype, token_budget):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.device, self.token_budget = device, token_budget
        self.max_len = self.model.config.n_positions
        self.n_contexts = self.n_truncated = 0

    @torch.no_grad()
    def losses(self, conversation, utts):
        """Per follow-up u: (reference loss of the whole string, mean NLL of the tokens of " <|endoftext|> u" only).

        The conversation is run once and its KV cache is shared by all follow-ups. A conversation that would not fit
        with the longest follow-up keeps its last tokens.
        """
        conv = self.tok.encode(conversation)
        sufs = []
        for u in utts:
            full = self.tok.encode(f"{conversation} {EOT} {u}")
            if full[:len(conv)] != conv:
                raise ValueError(f"tokenization of the follow-up changes the conversation tokens: {u!r}")
            sufs.append(full[len(conv):])
        keep = self.max_len - max(map(len, sufs))
        self.n_contexts += 1
        self.n_truncated += len(conv) > keep
        conv = conv[-keep:]

        ids = torch.tensor([conv], device=self.device)
        out = self.model(input_ids=ids, use_cache=True)
        conv_nll = F.cross_entropy(out.logits[0, :-1].float(), ids[0, 1:], reduction="sum").item()
        last, cache = out.logits[0, -1].float(), out.past_key_values

        res = []
        step = max(1, self.token_budget // len(conv))  # the cache is repeated once per follow-up in a batch
        for b in range(0, len(sufs), step):
            chunk = sufs[b:b + step]
            n = max(map(len, chunk))
            s = torch.tensor([x + [self.tok.eos_token_id] * (n - len(x)) for x in chunk], device=self.device)
            m = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x in chunk], device=self.device)
            c = copy.deepcopy(cache)
            c.batch_repeat_interleave(len(chunk))
            mask = torch.cat([torch.ones(len(chunk), len(conv), dtype=m.dtype, device=self.device), m], 1)
            logits = self.model(input_ids=s, attention_mask=mask, past_key_values=c, use_cache=True).logits.float()
            first = F.cross_entropy(last.expand(len(chunk), -1), s[:, 0], reduction="none")
            rest = F.cross_entropy(logits[:, :-1].transpose(1, 2), s[:, 1:], reduction="none") * m[:, 1:]
            suf_nll = (first + rest.sum(1)).tolist()
            for x, nll in zip(chunk, suf_nll):
                res.append(((conv_nll + nll) / (len(conv) + len(x) - 1), nll / len(x)))
        return res

    def qualities(self, conversation, table):
        """{quality: (reference score, conditional score)}."""
        utts = sorted({u for q in table.values() for u in q["positive"] + q["negative"]})
        loss = dict(zip(utts, self.losses(conversation, utts)))

        def mean(us, k):
            return sum(loss[u][k] for u in us) / max(len(us), 1)
        return {q: tuple(mean(v["negative"], k) - mean(v["positive"], k) for k in (0, 1)) for q, v in table.items()}

    def evaluate(self, utterances):
        """(reference, conditional) score dicts: turn-level averaged over turns 1..n-1, dialog-level once."""
        conv = lambda us: " ".join(f"{EOT} {u}" for u in us)
        turns = [self.qualities(conv(utterances[:i + 1]), TURN_LEVEL) for i in range(1, len(utterances))]
        dialog = self.qualities(conv(utterances), DIALOG_LEVEL)
        return tuple({**{f"turn/{q}": float(np.mean([t[q][k] for t in turns])) for q in TURN_LEVEL},
                      **{f"dialog/{q}": s[k] for q, s in dialog.items()}} for k in (0, 1))


def real_dialogs(split, n, turns, seed):
    with open(PROCESSED_DIR / f"dialogs_{split}.jsonl", encoding="utf-8") as f:
        ds = [json.loads(l) for l in f]
    ds = [d for d in ds if len(d["utterances"]) >= turns]
    ds = random.Random(seed).sample(ds, min(n, len(ds)))
    return [{"source": "real", "dialog": d["id"], "utterances": d["utterances"][:turns]} for d in ds]


def bootstrap_ci(x, rng, n=2000):
    x = np.asarray(x)
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decoys", nargs="+", required=True, help="decoys.jsonl files from scripts/eval_dte.py")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="microsoft/DialoGPT-large")
    p.add_argument("--split", default="test")
    p.add_argument("--n-real", type=int, default=300)
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="conversations per source (smoke tests)")
    p.add_argument("--reuse-real", default=None, help="progress.jsonl of an earlier run to take real-conversation scores from")
    p.add_argument("--token-budget", type=int, default=8192, help="cached context tokens per follow-up batch")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    convs = real_dialogs(a.split, a.n_real, a.turns, a.seed)
    for path in a.decoys:
        with open(path, encoding="utf-8") as f:
            for r in map(json.loads, f):
                if len(r["utterances"]) != a.turns:
                    sys.exit(f"{path}: decoy with {len(r['utterances'])} turns, expected --turns {a.turns}")
                convs.append({"source": r["variant"], "dialog": r["dialog"], "utterances": r["utterances"]})
    if a.limit is not None:
        seen = {}
        convs = [c for c in convs if seen.setdefault(c["source"], []).append(c) or len(seen[c["source"]]) <= a.limit]
    sources = list(dict.fromkeys(c["source"] for c in convs))

    # Checkpoint: one line per scored conversation, so an interrupted run resumes where it stopped. The first line holds
    # the settings that change the scores; resuming with different ones is refused.
    progress = out / "progress.jsonl"
    key = {k: getattr(a, k) for k in ("model", "split", "n_real", "turns", "seed", "limit")} | {
        "decoys": [str(Path(x).resolve()) for x in a.decoys]}
    done = {}
    if progress.exists():
        text = progress.read_text(encoding="utf-8")
        if not text.endswith("\n"):  # killed mid-write: drop the partial line
            text = text[:text.rfind("\n") + 1]
            progress.write_text(text, encoding="utf-8")
        lines = [json.loads(l) for l in text.splitlines() if l.strip()]
        if lines and lines[0] != {"settings": key}:
            sys.exit(f"{progress} was written with other settings; delete it or use another --out")
        done = {(r["source"], str(r["dialog"])): r for r in lines[1:]}
        print(f"resuming: {len(done)} of {len(convs)} conversations already scored", flush=True)
    else:
        progress.write_text(json.dumps({"settings": key}) + "\n", encoding="utf-8")

    # Real conversations do not depend on the decoys, so their scores can come from another run's checkpoint as long as
    # everything that selects and scores them matches.
    if a.reuse_real:
        with open(a.reuse_real, encoding="utf-8") as f:
            old = [json.loads(l) for l in f.read().splitlines() if l.strip()]
        same = [k for k in key if k != "decoys"]
        if any(old[0]["settings"].get(k) != key[k] for k in same):
            sys.exit(f"{a.reuse_real}: settings differ from this run in {same}")
        new = [r for r in old[1:] if r["source"] == "real" and ("real", str(r["dialog"])) not in done]
        with open(progress, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)
        done.update({("real", str(r["dialog"])): r for r in new})
        print(f"reused {len(new)} real conversations from {a.reuse_real}", flush=True)

    fed = FED(a.model, a.device, torch.float32, a.token_budget)
    with open(progress, "a", encoding="utf-8") as f:
        for i, c in enumerate(convs):
            if (c["source"], str(c["dialog"])) in done:
                continue
            before = (fed.n_contexts, fed.n_truncated)
            ref, cond = fed.evaluate(c["utterances"])
            r = {"source": c["source"], "dialog": c["dialog"], "contexts": fed.n_contexts - before[0],
                 "truncated": fed.n_truncated - before[1], "reference": ref, "conditional": cond}
            f.write(json.dumps(r) + "\n")
            f.flush()
            done[(c["source"], str(c["dialog"]))] = r
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(convs)} ({(time.perf_counter() - t_all) / 60:.1f} min)", flush=True)

    rows, truncated = {"conditional": [], "reference": []}, {}
    for s in sources:
        rs = [done[(c["source"], str(c["dialog"]))] for c in convs if c["source"] == s]
        for k in rows:
            rows[k] += [{"source": s, "dialog": r["dialog"], **r[k]} for r in rs]
        truncated[s] = 100 * sum(r["truncated"] for r in rs) / max(sum(r["contexts"] for r in rs), 1)
    rng = np.random.default_rng(a.seed)
    dfs = {k: pd.DataFrame(v) for k, v in rows.items()}
    summary = {k: summarize(df, sources, rng) for k, df in dfs.items()}

    report = {"config": {**vars(a), "torch": torch.__version__,
                         "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None},
              "design_metrics": DESIGN, "truncated_contexts_pct": truncated, "scores": summary,
              "minutes": (time.perf_counter() - t_all) / 60}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for k, df in dfs.items():
        df.to_csv(out / f"scores_{k}.csv", index=False)

    L = [f"# FED ({a.model}), {a.turns}-turn conversations", "",
         "Higher is better. Decoy cells: mean, then difference to real with 95% bootstrap CI.", "",
         "## Conditional (main): NLL of the follow-up tokens only", "", *table(summary["conditional"], sources), "",
         "## Reference implementation: loss of the whole string, context included", "",
         "With an empty positive list the score is the loss of the whole string, so a conversation the LM finds",
         "surprising scores higher on those qualities. Reported for comparison with the original code only.", "",
         *table(summary["reference"], sources), "",
         "Contexts cut to fit 1024 tokens: " + ", ".join(f"{s} {truncated[s]:.1f}%" for s in sources), ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print(f"done in {report['minutes']:.1f} min", flush=True)


def summarize(df, sources, rng):
    """Mean per source with a bootstrap CI, and the difference to real conversations (unpaired bootstrap)."""
    metrics = [c for c in df.columns if c not in ("source", "dialog")]
    real = df[df["source"] == "real"]
    out = {}
    for s in sources:
        x = df[df["source"] == s]
        out[s] = {"n": len(x), "metrics": {}}
        for m in metrics:
            e = {"mean": float(x[m].mean()), "ci95": bootstrap_ci(x[m], rng)}
            if s != "real":
                v, r = x[m].to_numpy(), real[m].to_numpy()
                diffs = v[rng.integers(0, len(v), (2000, len(v)))].mean(1) - r[rng.integers(0, len(r), (2000, len(r)))].mean(1)
                e["minus_real"] = float(v.mean() - r.mean())
                e["minus_real_ci95"] = [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]
            out[s]["metrics"][m] = e
    return out


def table(summary, sources):
    metrics = list(summary[sources[0]]["metrics"])
    L = ["| Quality | " + " | ".join(f"{s} (n={summary[s]['n']})" for s in sources) + " |", "|---|" + "---|" * len(sources)]
    for m in DESIGN + [m for m in metrics if m not in DESIGN]:
        cells = []
        for s in sources:
            e = summary[s]["metrics"][m]
            cells.append(f"{e['mean']:.3f}" if s == "real" else
                         f"{e['mean']:.3f} ({e['minus_real']:+.3f} [{e['minus_real_ci95'][0]:+.3f}, {e['minus_real_ci95'][1]:+.3f}])")
        L.append(f"| {'**' + m + '**' if m in DESIGN else m} | " + " | ".join(cells) + " |")
    return L


if __name__ == "__main__":
    main()
