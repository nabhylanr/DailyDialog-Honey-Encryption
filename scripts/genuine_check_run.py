"""Model-free check on genuine conversations: correct-key decryption of the test set, then the decoy flags of
scripts/eval_dte.py decoys() (called itself, not copied), for one dataset x scheme.

    python scripts/genuine_check_run.py --dataset dd --scheme A4 --lane dd
    python scripts/genuine_check_run.py --dataset cord19 --scheme B2 --lane c19b

Genuine = encrypt with the correct key, then decrypt (same calls as the exact-recovery tests):
- V schemes (A1-A4): eval_dte.encode_prefix (a dialog stops at its first turn that cannot be encrypted; later turns are
  "not_reached") and dte.decode_dialog with the decoded history. DailyDialog: the 322 dialogs with >= 10 turns are
  encrypted at 10 turns and their first 8 turns serve the 8-turn setting; the other 156 of the 478 at 8 turns
  (shortcut checked on 5 dialogs per scheme against a direct 8-turn encryption).
- B2: every message on its own with the bare prompt (as scripts/cord19_dte.py), so a rejected message does not stop
  the later ones.
- CORD-19 single-message setting (A1, B2): each sentence of single_test.jsonl as turn 0 of its own sequence.
Causes of a message that cannot be encrypted: saac_out_of_support, over_256_tokens, capacity_seed_exhausted,
capacity_empty_interval (CapacityError at 1024-bit seeds), message_ids_error (tokenization round trip / grammar), and
not_reached (V schemes, after the first failure).

Flags: eval_dte.decoys() runs with eval_dte.decode_dialog temporarily replaced by a function that returns the stored
correct-key Decoded objects, one dialog per call in the order of the mapping j -> real id (restored in a finally block).
The dte passed to decoys() is the one that encrypted (asserted). decoys() writes its files into flags_<setting>/.

Sanity: the first 20 saved decoys of each matching decoy run are re-decoded from their seeds (Random(seed + 1), as in
decoys()) and passed through the same path; the flags and texts must equal the saved decoy.csv / decoys.jsonl.

Writes outputs/genuine_check/<lane>/<dataset>_<scheme>/: progress.jsonl (resume cache, one line per dialog),
messages.csv, flags_<setting>/, sanity/, shortcut/, report.json (runtime, recovery, sanity, shortcut).
Exits with an error if any correct-key decryption differs from the plaintext or a sanity / shortcut check fails.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import eval_dte as ed  # noqa: E402  (calls dte.set_deterministic() on import, as every pipeline script does)
import dte as dte_mod  # noqa: E402
from dte import CapacityError, Decoded, OutOfSupportError  # noqa: E402

import pandas as pd  # noqa: E402

import cord19  # noqa: E402
import dailydialog  # noqa: E402

OUT = ROOT / "outputs" / "genuine_check"
SEED = 42
DD_TSTAR = {"A1": 0.966, "A2": 0.925, "A3": 0.941, "A4": 0.922}
FLAG_COLS = ["truncated", "non_canonical", "non_normalized", "empty", "rejectable"]


def cord_tstar():
    sb = json.loads((cord19.OUT_DIR / "seed_bits.json").read_text(encoding="utf-8"))
    return {k: float(v) for k, v in (x.split("=") for x in sb["tstar"].split(","))}


def scheme_args(dataset, scheme, device):
    if scheme == "B2":
        cfg = dict(model="gpt2-medium", adapter=None, saac_delta=0.01, temperature=1.0)
    else:
        adapter = "outputs/runs/lora_base_r16_lr0.0001" if dataset == "dd" else "outputs/cord19/runs/lora_r16_lr0.0001"
        t = DD_TSTAR[scheme] if dataset == "dd" else cord_tstar()[scheme]
        cfg = dict(model="Qwen/Qwen2.5-0.5B", adapter=adapter, saac_delta=None, temperature=t)
    return argparse.Namespace(**cfg, device=device, seed_bits=1024, saac_topk=50, extractor="spacy", k=2, max_entities=10)


def decoy_runs(dataset, scheme):
    """(setting, decoy dir, report whose config/seed generated the first 20 dialogs of that dir)."""
    if dataset == "dd":
        if scheme == "B2":
            return [("dd8", "outputs/b2_fix/decoys/dd8", "outputs/b2_fix/decoys/dd8_main/report.json"),
                    ("dd10", "outputs/b2_fix/decoys/dd10", "outputs/b2_fix/decoys/dd10/report.json")]
        return [("dd8", f"outputs/temperature/decoys_a/{scheme}", None),
                ("dd10", f"outputs/temperature/t10/decoys_a/{scheme}", None)]
    seq = "outputs/b2_fix/decoys/cord19_seq/B2" if scheme == "B2" else f"outputs/cord19/decoys/{scheme}"
    runs = [("seq8", seq, None)]
    if scheme in ("A1", "B2"):
        runs.append(("single", "outputs/b2_fix/decoys/cord19_single/B2" if scheme == "B2"
                     else "outputs/cord19/decoys_single/A1", None))
    return runs


def load_genuine(dataset):
    """(dialog items [(id, utterances)], single items or None)."""
    if dataset == "dd":
        ids = pd.read_csv(ROOT / "outputs/fed_478/scores_conditional.csv", dtype={"dialog": str})
        ids = ids.loc[ids["source"] == "real", "dialog"].tolist()
        with open(dailydialog.PROCESSED_DIR / "dialogs_test.jsonl", encoding="utf-8") as f:
            real = {d["id"]: d["utterances"] for d in map(json.loads, f)}
        return [(i, real[i]) for i in ids], None
    with open(cord19.DATA_DIR / "dialogs_test.jsonl", encoding="utf-8") as f:
        dialogs = [(d["id"], d["utterances"]) for d in map(json.loads, f)]
    with open(cord19.DATA_DIR / "single_test.jsonl", encoding="utf-8") as f:
        single = [(r["id"], [r["text"]]) for r in map(json.loads, f)]
    return dialogs, single


def cause_of(dte, err, text, state_texts=None, new_state=None, name=None):
    if isinstance(err, OutOfSupportError):
        return "saac_out_of_support"
    if isinstance(err, CapacityError):
        if len(dte.message_ids(text)) > dte.cfg.max_tokens:
            return "over_256_tokens"
        return "capacity_empty_interval" if "empty interval" in str(err) else "capacity_seed_exhausted"
    return "message_ids_error"


def turn_record(dte, i, text, x):
    try:
        mids, mid_err = dte.message_ids(x.text), None
    except ValueError as e:
        mids, mid_err = None, str(e)[:200]
    return {"turn": i, "encrypted": True, "cause": None, "text": x.text, "ids": x.ids, "status": x.status,
            "exact": x.text == text and x.status == "eom", "message_ids": mids, "message_ids_error": mid_err}


def failed(i, cause):
    return {"turn": i, "encrypted": False, "cause": cause}


def encrypt_v(dte, new_state, name, texts, rng):
    """encode_prefix + decode_dialog; per-turn records for all len(texts) turns."""
    try:
        enc, overflow = ed.encode_prefix(dte, new_state(name), texts, rng)
    except ValueError as e:  # dte.message_ids failed inside encode_prefix (not a CapacityError): find the turn
        if isinstance(e, CapacityError):
            raise
        bad = next(i for i, t in enumerate(texts) if not _ids_ok(dte, t))
        enc, overflow = ed.encode_prefix(dte, new_state(name), texts[:bad], rng)
        assert overflow is None or overflow[0] < bad
        if overflow is None:
            overflow = (bad, "message_ids_error")
    dec = dte_mod.decode_dialog(dte, new_state(name), [e.seed for e in enc])
    recs = [turn_record(dte, i, texts[i], x) for i, x in enumerate(dec)]
    if overflow is not None:
        i, reason = overflow
        if reason == "out_of_support":
            cause = "saac_out_of_support"
        elif reason == "capacity":  # re-encode that one turn with the true history to read the CapacityError
            st = new_state(name)
            for t in texts[:i]:
                st.append(t)
            try:
                dte.encode(st.prompt_ids(), texts[i], random.Random(0))
                cause = "capacity_unknown"
            except CapacityError as e:
                cause = cause_of(dte, e, texts[i])
        else:
            cause = reason
        recs.append(failed(i, cause))
        recs += [failed(j, "not_reached") for j in range(i + 1, len(texts))]
    return recs


def _ids_ok(dte, text):
    try:
        dte.message_ids(text)
        return True
    except ValueError:
        return False


def encrypt_per_message(dte, new_state, name, texts, rng):
    """B2 (bare prompt) and the single-message setting: each message as turn 0 of its own state."""
    recs = []
    for i, text in enumerate(texts):
        try:
            e = dte.encode(new_state(name).prompt_ids(), text, rng)
        except ValueError as err:  # CapacityError is a ValueError
            recs.append(failed(i, cause_of(dte, err, text)))
            continue
        x = dte.decode(new_state(name).prompt_ids(), e.seed)
        recs.append(turn_record(dte, i, text, x))
    return recs


def run_flags(dte, new_state, name, items, out):
    """eval_dte.decoys() on [(real id, [(orig turn, Decoded)])]; returns its decoy.csv rows with real id / turn."""
    out.mkdir(parents=True, exist_ok=True)
    a = argparse.Namespace(seed=SEED, decoy_variants=name, n_decoy=len(items), decoy_turns=0, seed_bits=dte.cfg.seed_bits)
    it = iter(items)

    def stored(d, state, seeds):
        assert d is dte, "decoys() must use the dte that encrypted"
        return [x for _, x in next(it)[1]]

    orig = ed.decode_dialog
    ed.decode_dialog = stored
    try:
        decoy, summary = ed.decoys(a, dte, new_state, out)
    finally:
        ed.decode_dialog = orig
    assert next(it, None) is None
    if len(decoy) == 0:
        return decoy
    decoy["dialogue"] = [items[j][0] for j in decoy["dialog"]]
    decoy["orig_turn"] = [items[j][1][i][0] for j, i in zip(decoy["dialog"], decoy["turn"])]
    return decoy


def items_for(records, turns):
    """[(id, [(turn, Decoded)])] of the encrypted turns among the first `turns` turns."""
    return [(r["id"], [(t["turn"], Decoded(t["text"], t["ids"], t["status"])) for t in r["turns"][:turns] if t["encrypted"]])
            for r in records]


def message_rows(dataset, scheme, setting, turns, records, flags):
    fl = {(r.dialogue, r.orig_turn): r for r in flags.itertuples()} if len(flags) else {}
    rows = []
    for r in records:
        for t in r["turns"][:turns]:
            f = fl.get((r["id"], t["turn"]))
            assert t["encrypted"] == (f is not None)
            row = {"scheme": scheme, "dataset": dataset, "setting": setting, "turns": turns, "dialogue": r["id"],
                   "turn": t["turn"], "encrypted_ok": t["encrypted"], "cause": t["cause"],
                   "exact_recovery": t.get("exact")}
            for c in FLAG_COLS:
                row[c] = bool(getattr(f, c)) if f is not None else None
            row |= {"status": t.get("status"), "n_tokens": len(t["ids"]) if t["encrypted"] else None,
                    "text": t.get("text"), "ids": json.dumps(t.get("ids")) if t["encrypted"] else None,
                    "message_ids": json.dumps(t.get("message_ids")) if t["encrypted"] else None,
                    "message_ids_error": t.get("message_ids_error")}
            rows.append(row)
    return rows


def sanity(sa, dte, new_state, name, setting, ddir, gen_report, out, n=20):
    ddir = ROOT / ddir
    cfg = json.loads((ROOT / (gen_report or ddir / "report.json")).read_text(encoding="utf-8"))["config"]
    d = cfg["dte"]
    mine = {"model": sa.model, "adapter": sa.adapter, "temperature": dte.cfg.temperature, "seed_bits": dte.cfg.seed_bits,
            "saac_delta": dte.cfg.saac_delta, "saac_topk": dte.cfg.saac_topk}
    theirs = {"model": cfg["model"], "adapter": cfg["adapter"], "temperature": d["temperature"], "seed_bits": d["seed_bits"],
              "saac_delta": d["saac_delta"], "saac_topk": d["saac_topk"]}
    assert mine == theirs, (mine, theirs)
    drng = random.Random(cfg["seed"] + 1)
    items = []
    for j in range(n):
        dec = dte_mod.decode_dialog(dte, new_state(name), [drng.randbytes(d["seed_bits"] // 8) for _ in range(cfg["decoy_turns"])])
        items.append((j, list(enumerate(dec))))
    got = run_flags(dte, new_state, name, items, out / setting)
    saved = pd.read_csv(ddir / "decoy.csv")
    saved = saved[saved["dialog"] < n].reset_index(drop=True)
    cols = ["dialog", "turn", "status", "n_tokens"] + FLAG_COLS
    g = got[cols].reset_index(drop=True)
    flags_equal = len(g) == len(saved) and bool((g.astype(str).values == saved[cols].astype(str).values).all())
    msg_match = int((g.astype(str).values == saved[cols].astype(str).values).all(axis=1).sum()) if len(g) == len(saved) else 0
    with open(ddir / "decoys.jsonl", encoding="utf-8") as f:
        texts = [json.loads(next(f))["utterances"] for _ in range(n)]
    text_equal = sum([x.text for _, x in it] == texts[j] for j, it in items)
    return {"setting": setting, "decoy_dir": str(ddir.relative_to(ROOT)), "seed": cfg["seed"], "dialogs": n,
            "messages": len(saved), "messages_flags_identical": msg_match, "all_flags_identical": flags_equal,
            "dialogs_text_identical": text_equal}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["dd", "cord19"])
    p.add_argument("--scheme", required=True, choices=["A1", "A2", "A3", "A4", "B2"])
    p.add_argument("--lane", required=True)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N dialogs / messages only")
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    t0 = time.perf_counter()
    if a.dataset == "cord19":
        cord19.use_cord19()
    sa = scheme_args(a.dataset, a.scheme, a.device)
    tok, model, dte, new_state = ed.setup(sa)
    out = OUT / a.lane / f"{a.dataset}_{a.scheme}"
    out.mkdir(parents=True, exist_ok=True)
    per_message = a.scheme == "B2"
    dialogs, single = load_genuine(a.dataset)
    if a.limit:
        dialogs, single = dialogs[:a.limit], (single[:a.limit] if single else None)
    seq_turns = 10 if a.dataset == "dd" else cord19.TURNS

    # correct-key encryption and decryption (resumable)
    prog = out / "progress.jsonl"
    done = {}
    if prog.exists():
        with open(prog, encoding="utf-8") as f:
            for r in map(json.loads, f):
                done[r["part"], r["id"]] = r
    work = [("dialog", i, u[:seq_turns]) for i, u in dialogs]
    if single is not None and a.scheme in ("A1", "B2"):
        work += [("single", i, u) for i, u in single]
    rng = random.Random(SEED)
    with open(prog, "a", encoding="utf-8") as f:
        for n, (part, did, texts) in enumerate(work):
            if (part, did) in done:
                continue
            if per_message or part == "single":
                recs = encrypt_per_message(dte, new_state, a.scheme, texts, rng)
            else:
                recs = encrypt_v(dte, new_state, a.scheme, texts, rng)
            r = {"part": part, "id": did, "n_turns": len(texts), "turns": recs}
            done[part, did] = r
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            if (n + 1) % 25 == 0:
                print(f"{part} {n + 1}/{len(work)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    t_enc = (time.perf_counter() - t0) / 60
    print(f"encryption/decryption done ({t_enc:.1f} min)", flush=True)

    # flags per setting through eval_dte.decoys()
    seq = [done["dialog", i] for i, _ in dialogs]
    settings = [("dd8", 8, [r for r in seq]), ("dd10", 10, [r for r in seq if r["n_turns"] >= 10])] if a.dataset == "dd" \
        else [("seq8", cord19.TURNS, seq)]
    if single is not None and a.scheme in ("A1", "B2"):
        settings.append(("single", 1, [done["single", i] for i, _ in single]))
    rows = []
    for name, turns, recs in settings:
        flags = run_flags(dte, new_state, a.scheme, items_for(recs, turns), out / f"flags_{name}")
        rows += message_rows(a.dataset, a.scheme, name, turns, recs, flags)
    msgs = pd.DataFrame(rows)
    msgs.to_csv(out / "messages.csv", index=False)

    # shortcut check (DailyDialog V schemes): 5 of the 10-turn dialogs encrypted directly at 8 turns
    shortcut = None
    if a.dataset == "dd" and not per_message:
        five = [(i, u) for i, u in dialogs if len(u) >= 10][:5]
        srng = random.Random(SEED)
        direct = [{"id": i, "n_turns": 8, "turns": encrypt_v(dte, new_state, a.scheme, u[:8], srng)} for i, u in five]
        sflags = run_flags(dte, new_state, a.scheme, items_for(direct, 8), out / "shortcut")
        srows = pd.DataFrame(message_rows(a.dataset, a.scheme, "dd8", 8, direct, sflags))
        ref = msgs[(msgs["setting"] == "dd8") & msgs["dialogue"].isin([i for i, _ in five])]
        cols = ["dialogue", "turn", "encrypted_ok", "cause", "exact_recovery", "status", "text", "ids"] + FLAG_COLS
        same = srows[cols].astype(str).reset_index(drop=True).equals(ref[cols].astype(str).reset_index(drop=True))
        shortcut = {"dialogs": [i for i, _ in five], "messages": len(srows), "identical": bool(same)}

    # sanity: 20 saved decoys per matching decoy run, through the same flag path
    san = [sanity(sa, dte, new_state, a.scheme, s, ddir, rep, out / "sanity", n=3 if a.limit else 20)
           for s, ddir, rep in decoy_runs(a.dataset, a.scheme)]

    enc = msgs[msgs["encrypted_ok"]]
    report = {"dataset": a.dataset, "scheme": a.scheme, "lane": a.lane, "config": ed.config(
        argparse.Namespace(model=sa.model, adapter=sa.adapter, split="test", n_dialogs=len(dialogs), k=sa.k,
                           max_entities=sa.max_entities, extractor=sa.extractor, seed=SEED, n_decoy=None,
                           decoy_turns=None, device=a.device), dte),
              "per_message": per_message, "limit": a.limit,
              "recovery": {s: {"encrypted": int(g["encrypted_ok"].sum()),
                               "exact": int(g.loc[g["encrypted_ok"], "exact_recovery"].astype(bool).sum())}
                           for s, g in msgs.groupby("setting")},
              "recovery_mismatches": enc.loc[~enc["exact_recovery"].astype(bool), ["setting", "dialogue", "turn"]].to_dict("records"),
              "shortcut": shortcut, "sanity": san, "minutes_encrypt_decrypt": t_enc,
              "minutes": (time.perf_counter() - t0) / 60}
    (out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("recovery", "shortcut", "sanity", "minutes")}, default=float), flush=True)
    bad = report["recovery_mismatches"] or (shortcut and not shortcut["identical"]) or \
        any(not (s["all_flags_identical"] and s["dialogs_text_identical"] == s["dialogs"]) for s in san)
    if bad:
        sys.exit("GENUINE CHECK FAILED (recovery, shortcut or sanity); see report.json")


if __name__ == "__main__":
    main()
