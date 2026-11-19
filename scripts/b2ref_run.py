"""B2-ref runs (scripts/b2ref_coder.py), into outputs/b2_ref/<lane>/ only.

    python scripts/b2ref_run.py check   --lane l1                          # N3 match on 200 seeds (exit 1 if < 100%)
    python scripts/b2ref_run.py decoys  --lane l1 --name dd8_main --seed 42 --n 300 --turns 8
    python scripts/b2ref_run.py merge   --lane l1                          # dd8_main + dd8_extra -> l1/decoys/dd8
    python scripts/b2ref_run.py genuine --lane l3                          # correct-key encryption + decryption

Model / tokenizer / grammar: eval_dte.setup with B2's arguments (gpt2-medium, SAAC delta 0.01, top-k 50, 1024-bit seed,
T = 1, bare prompt of DialogueState "B2"); the B2Ref coder wraps the same HFCausalLM and config.
check: the first 200 seeds of the B2 8-turn decoy stream (Random(42 + 1), 128 bytes each); n3_decode runs once on a
Recorder, then B2Ref.decode_ids in N3 mode (no grammar, no terminal stop, 256 steps) replays the same logits.
decoys: eval_dte.decoys() itself with the B2Ref dte and B2's seeding (Random(seed + 1)); eval_dte.decode_dialog is
wrapped by a per-dialogue cache (progress.jsonl, keyed by call index and seed digest) so an interrupted run resumes;
restored in a finally block. Writes decoys.jsonl, decoy.csv, decoy_examples.md, report.json as eval_dte --decoys-only.
genuine: the 478 DailyDialog test dialogues with >= 8 turns (first 10 turns of the 322 with >= 10), every message
on its own (B2 has no history); encode with the reference arithmetic, seed = bits + Random(42) fill, decrypt.
Causes: saac_out_of_support, over_256_tokens, capacity_over_1024_bits, message_ids_error, reference_arithmetic_error;
after decryption: exact, silent_text (text differs), silent_status (same text, status differs). Flags of the decrypted
messages through genuine_check_run.run_flags (eval_dte.decoys() on the stored decryptions).
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import eval_dte as ed  # noqa: E402  (dte.set_deterministic() on import)
from dte import CapacityError, Decoded, OutOfSupportError  # noqa: E402

import pandas as pd  # noqa: E402

import b2fix_merge  # noqa: E402
import genuine_check_run as gc  # noqa: E402
from b2ref_coder import B2Ref, ReferenceArithmeticError, ReplayLM  # noqa: E402
from b2val_coders import Coders, Recorder, n3_decode  # noqa: E402

OUT = ROOT / "outputs" / "b2_ref"
B2_ARGS = dict(model="gpt2-medium", adapter=None, saac_delta=0.01, temperature=1.0, seed_bits=1024, saac_topk=50,
               extractor="spacy", k=2, max_entities=10)


def setup(device):
    a = argparse.Namespace(**B2_ARGS, device=device)
    tok, model, dte, new_state = ed.setup(a)
    ref = B2Ref(dte.lm, tok, dte.cfg, device=device)
    assert new_state("B2").prompt_ids() == [tok.eos_token_id]
    return a, tok, ref, new_state


def check(a, out):
    tok, ref = a.tok, a.ref
    drng = random.Random(42 + 1)
    seeds = [drng.randbytes(128) for _ in range(a.n or 200)]
    rec = Recorder(ref.lm)
    c = Coders(rec, tok, a.device)
    rows = []
    for j, s in enumerate(seeds):
        n3 = n3_decode(c, s.hex())["ids"]
        replay = B2Ref(ReplayLM(list(rec.log), ref.lm.vocab_size), tok, ref.cfg, device=a.device)
        mine, _ = replay.decode_ids([tok.eos_token_id], s, grammar=False, stop_terminal=False, max_steps=256)
        first = next((i for i, (x, y) in enumerate(zip(n3, mine)) if x != y), None)
        rows.append({"seed": j, "n3_tokens": len(n3), "b2ref_tokens": len(mine), "identical": n3 == mine,
                     "first_divergence": first})
    df = pd.DataFrame(rows)
    df.to_csv(out / "n3_match.csv", index=False)
    rep = {"seeds": len(df), "identical": int(df["identical"].sum()), "match_pct": 100 * df["identical"].mean(),
           "tokens_compared": int(df["n3_tokens"].sum()), "seed_source": "Random(43), first 200 x 128 bytes (B2 dd8 stream)"}
    (out / "n3_match.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep), flush=True)
    if rep["identical"] < len(df):
        sys.exit("N3 MATCH BELOW 100%: stopping")


def decoys(a, out):
    ref, new_state = a.ref, a.new_state
    prog = out / "progress.jsonl"
    cache = {}
    if prog.exists():
        for r in map(json.loads, prog.read_text(encoding="utf-8").splitlines()):
            cache[r["call"]] = r
    calls = [0]
    orig = ed.decode_dialog

    def cached(d, state, seeds):
        assert d is ref
        j = calls[0]
        calls[0] += 1
        dig = hashlib.sha256(b"".join(seeds)).hexdigest()
        if j in cache:
            assert cache[j]["seeds"] == dig, "cached seeds differ"
            return [Decoded(t, ids, st) for t, ids, st in zip(cache[j]["text"], cache[j]["ids"], cache[j]["status"])]
        dec = orig(d, state, seeds)
        with open(prog, "a", encoding="utf-8") as f:
            f.write(json.dumps({"call": j, "seeds": dig, "text": [x.text for x in dec], "ids": [x.ids for x in dec],
                                "status": [x.status for x in dec]}, ensure_ascii=False) + "\n")
        if (j + 1) % 25 == 0:
            print(f"decoy {j + 1}/{a.n} ({(time.perf_counter() - a.t0) / 60:.1f} min)", flush=True)
        return dec

    da = argparse.Namespace(**B2_ARGS, device=a.device, split="test", n_dialogs=None, seed=a.seed, n_decoy=a.n,
                            decoy_turns=a.turns, decoy_variants="B2")
    ed.decode_dialog = cached
    try:
        _, summary = ed.decoys(da, ref, new_state, out)
    finally:
        ed.decode_dialog = orig
    cfg = ed.config(da, ref) | {"coder": "B2Ref (scripts/b2ref_coder.py)"}
    report = {"config": cfg, "decoy": ed.records(summary), "minutes": (time.perf_counter() - a.t0) / 60}
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(report["decoy"]), flush=True)


def genuine(a, out):
    ref, new_state = a.ref, a.new_state
    dialogs, _ = gc.load_genuine("dd")
    dialogs = dialogs[:a.limit] if a.limit else dialogs
    prog = out / "progress.jsonl"
    done = {}
    if prog.exists():
        for r in map(json.loads, prog.read_text(encoding="utf-8").splitlines()):
            done[r["id"]] = r
    rng = random.Random(42)
    prompt = new_state("B2").prompt_ids()
    with open(prog, "a", encoding="utf-8") as f:
        for n, (did, utts) in enumerate(dialogs):
            if did in done:
                continue
            recs = []
            for i, text in enumerate(utts[:10]):
                bits = None
                try:
                    msg, n_tok = ref.encode_bits(prompt, text)
                    bits = len(msg)
                    if bits > ref.cfg.seed_bits:
                        recs.append(gc.failed(i, "capacity_over_1024_bits") | {"bits": bits})
                        continue
                    e = ref.seed_from_bits(msg, n_tok, rng)
                except ReferenceArithmeticError:
                    recs.append(gc.failed(i, "reference_arithmetic_error"))
                    continue
                except OutOfSupportError:
                    recs.append(gc.failed(i, "saac_out_of_support"))
                    continue
                except CapacityError as err:
                    recs.append(gc.failed(i, gc.cause_of(ref, err, text)))
                    continue
                except ValueError:
                    recs.append(gc.failed(i, "message_ids_error"))
                    continue
                x = ref.decode(prompt, e.seed)
                r = gc.turn_record(ref, i, text, x) | {"bits": bits}
                r["corruption"] = None if r["exact"] else ("silent_text" if x.text != text else "silent_status")
                recs.append(r)
            row = {"part": "dialog", "id": did, "n_turns": len(utts[:10]), "turns": recs}
            done[did] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if (n + 1) % 25 == 0:
                print(f"genuine {n + 1}/{len(dialogs)} ({(time.perf_counter() - a.t0) / 60:.1f} min)", flush=True)
    seq = [done[i] for i, _ in dialogs]
    rows = []
    for name, turns, recs in (("dd8", 8, seq), ("dd10", 10, [r for r in seq if r["n_turns"] >= 10])):
        flags = gc.run_flags(ref, new_state, "B2", gc.items_for(recs, turns), out / f"flags_{name}")
        for row, r_t in zip(gc.message_rows("dd", "B2REF", name, turns, recs, flags),
                            [t for r in recs for t in r["turns"][:turns]]):
            rows.append(row | {"bits": r_t.get("bits"), "corruption": r_t.get("corruption")})
    pd.DataFrame(rows).to_csv(out / "messages.csv", index=False)
    rep = {"messages": len(rows), "minutes": (time.perf_counter() - a.t0) / 60}
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["check", "decoys", "merge", "genuine"])
    p.add_argument("--lane", default=None)
    p.add_argument("--name", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--turns", type=int, default=8)
    p.add_argument("--limit", type=int, default=None, help="genuine: first N dialogs (smoke test)")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.t0 = time.perf_counter()
    if a.mode == "merge":
        b2fix_merge.D = OUT / a.lane / "decoys"
        return b2fix_merge.merge()
    _, a.tok, a.ref, a.new_state = setup(a.device)
    if a.mode == "check":
        out = OUT / a.lane / "check"
    elif a.mode == "decoys":
        out = OUT / a.lane / "decoys" / a.name
    else:
        out = OUT / a.lane / "genuine"
    out.mkdir(parents=True, exist_ok=True)
    {"check": check, "decoys": decoys, "genuine": genuine}[a.mode](a, out)


if __name__ == "__main__":
    main()
