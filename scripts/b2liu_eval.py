"""B2-Liu evaluation (project .venv), after scripts/b2liu_lanes.sh; into <root>/eval/ (default outputs/b2_liu).

    python scripts/b2liu_eval.py flags      # item 6: model-free flags (genuine correct-key decryptions, decoys)
    python scripts/b2liu_eval.py features   # S1/S2/S4 of the B2-Liu decoys and correct-key decryptions (GPU)
    python scripts/b2liu_eval.py security   # item 3: eval_security.main(), B2-Liu in B2's slot, two genuine rows
    python scripts/b2liu_eval.py kg         # item 4: per-ciphertext key guessing on the 100-dialogue subset (GPU)
    python scripts/b2liu_eval.py fed        # item 5: FED summary on the kept genuine dialogues (D3)
    python scripts/b2liu_eval.py liu        # item 8: Liu et al.'s PPL (gpt2-medium) and unigram D_KL (GPU)
    python scripts/b2liu_eval.py lengths    # items 1, 7, 9 (CPU)

flags: genuine_check_run.run_flags -> eval_dte.decoys() unchanged. Main row (D7): an adapter object in place of the
  dte whose message_ids(text) is Liu's own tokenization of that text (canon, computed with the official tokenizer in
  b2liu_official.py), Decoded status "eom" when encode_saac consumed all bits, "max_tokens" at its 256-step stop.
  Literal row: B2's own dte (eval_dte.setup with b2ref_run.B2_ARGS) and the official stop names as status, i.e. the
  flags exactly as they are (status != "eom" and B2's message grammar).
features / security: as scripts/b2ref_eval.py (imported: patch, run_main): the B2-fix feature cache with only B2 rows
  replaced, so n, CV folds and bootstrap streams equal the B2 runs. raw = B2-Liu decoys vs the raw genuine text (stored
  B2 real rows); ck = B2-Liu decoys vs the correct-key decryptions (B2 real rows replaced, and eval_security's real
  set replaced by the decryptions for S3). S4 = B2's S4 function (gpt2-medium, B2 grammar, no SAAC truncation).
kg: candidates of each subset ciphertext: 0 = genuine (ck or raw row), 1 = item-2 decoy, 2..99 = wrong keys of
  b2liu_official.py kg (8 turns = first 8 of the 10-turn decryptions). Fit and folds: eval_b1.grouped_oof (5-fold
  StratifiedGroupKFold, seed 42) on all genuine/decoy pairs of the setting (478 or 322); its fold model scores every
  candidate of the subset dialogues; eval_b1.kg_ranks / kg_summary; 95% CIs: eval_security.boot_ci over dialogues.
liu: b2val_ours.Env + forward_logits + step_stats["nll"] (full gpt2-medium softmax given <|endoftext|>), ppl_block,
  unigram / kl_uni of scripts/b2val_report.py against all messages of dialogs_train.jsonl + dialogs_attack_train.jsonl.
"""
import argparse
import json
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TURNS = {"dd8": 8, "dd10": 10}
SET_OF = {8: "dd8", 10: "dd10"}
B2_DECOYS = {8: "outputs/b2_fix/decoys/dd8", 10: "outputs/b2_fix/decoys/dd10"}
B2REF_DECOYS = {8: "outputs/b2_ref/l1/decoys/dd8", 10: "outputs/b2_ref/l2/decoys/dd10"}
FIX_FEATS = ROOT / "outputs/b2_fix/security/features.csv"
ATT = {"S1": "A_stat", "S2": "A_PPL", "S4": "A_DTE"}


def jl(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    return [json.loads(l) for l in text[:text.rfind("\n") + 1].splitlines() if l.strip()]


class Data:
    def __init__(self, root):
        self.root = ROOT / root
        self.E = self.root / "eval"
        self.E.mkdir(parents=True, exist_ok=True)
        self.order = json.loads((self.root / "inputs" / "order.json").read_text(encoding="utf-8"))
        self.genuine = {r["id"]: r["utterances"] for r in jl(self.root / "inputs" / "genuine.jsonl")}
        self.enc = {r["id"]: r["turns"] for r in jl(self.root / "encode" / "progress.jsonl")}
        self.dec = {r["id"]: r["turns"] for r in jl(self.root / "decrypt" / "progress.jsonl")}
        self.crashed = {i for i, ts in self.enc.items() if any(t["crash"] for t in ts)}
        self.decoys = {s: {r["id"]: r for r in jl(self.root / "decoys" / s / "progress.jsonl")} for s in TURNS
                       if (self.root / "decoys" / s / "progress.jsonl").exists()}

    def ids(self, setting):
        """Genuine ids of a setting in FED order, D3: without dialogues with a crashed turn among its first T turns."""
        T = TURNS[setting]
        return [i for i in self.order[setting] if not any(t["crash"] for t in self.enc[i][:T])]

    def ck(self, did, T):
        return [t["text"] for t in self.dec[did][:T]]

    def decoy_list(self, setting):
        T = TURNS[setting]
        return [(str(self.decoys[setting][i]["k"]), [t["text"] for t in self.decoys[setting][i]["turns"][:T]])
                for i in self.ids(setting)]


# ---------------------------------------------------------------- item 6

class LiuCanon:
    """Stands in for the dte in eval_dte.decoys(): canonical = Liu's own tokenization of the text (D7)."""

    def __init__(self, canon):
        self.canon = canon
        self.cfg = types.SimpleNamespace(seed_bits=0)

    def message_ids(self, text):
        return self.canon[text]


def flags(a):
    import genuine_check_run as gc
    import eval_dte as ed
    from dte import Decoded
    from b2ref_run import B2_ARGS
    d = Data(a.root)
    canon = {}
    sets = {}
    for s, T in TURNS.items():
        ids = d.ids(s)
        gen = [(i, [(t["turn"], t) for t in d.dec[i][:T]]) for i in ids]
        dec = [(i, [(t["turn"], t) for t in d.decoys[s][i]["turns"][:T]]) for i in ids]
        sets[f"genuine_{s}"], sets[f"decoys_{s}"] = gen, dec
        for _, ts in gen + dec:
            for _, t in ts:
                canon[t["text"]] = t["canon"]
    _, _, b2dte, b2state = ed.setup(argparse.Namespace(**B2_ARGS, device="cuda"))
    variants = {"liu": (LiuCanon(canon), lambda v: None, {"bits_consumed": "eom", "max_steps": "max_tokens"}),
                "literal": (b2dte, b2state, {"bits_consumed": "bits_consumed", "max_steps": "max_steps"})}
    res = {}
    for name, items in sets.items():
        for v, (dte, ns, st) in variants.items():
            it = [(i, [(k, Decoded(t["text"], t["ids"], st[t["status"]])) for k, t in ts]) for i, ts in items]
            f = gc.run_flags(dte, ns, "B2", it, d.E / "flags" / f"{name}_{v}")
            f.to_csv(d.E / "flags" / f"{name}_{v}" / "flags.csv", index=False)
            r = {"messages": len(f), "dialogues": int(f["dialogue"].nunique()),
                 **{c + "_pct": float(f[c].mean() * 100) for c in gc.FLAG_COLS},
                 "dialog_rejectable_pct": float(f.groupby("dialogue")["rejectable"].any().mean() * 100)}
            res[f"{name}|{v}"] = r
            print(name, v, json.dumps(r), flush=True)
            if name.startswith("decoys") and v == "liu":  # eval_security.level0 reads this report for the B2 slot
                s = name.split("_")[1]
                (d.root / "decoys" / s / "report.json").write_text(json.dumps(
                    {"decoy": [{"variant": "B2", "dialog_rejectable_pct": r["dialog_rejectable_pct"]}]}), encoding="utf-8")
    (d.E / "flags.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- items 3 and 4

def features(a):
    import eval_security as es
    d = Data(a.root)
    sets = {T: {"real": [(i, d.ck(i, T)) for i in d.ids(s)], "B2": d.decoy_list(s)} for s, T in TURNS.items()}
    new = es.compute_features(argparse.Namespace(sources=["B2"], temperature={"B2": 1.0}), sets, "cuda")
    new.to_csv(d.E / "b2liu_features.csv", index=False)
    old = pd.read_csv(FIX_FEATS, dtype={"dialog": str})
    if a.limit:  # smoke test: B2 real rows of the smoke dialogues only, no size check
        old = old[(old["scheme"] == "B2") & (old["kind"] == "real") & old["dialog"].isin(set(d.genuine))]
    for row, kinds in (("raw", ["decoy"]), ("ck", ["decoy", "real"])):
        parts = []
        for t in dict.fromkeys(old["turns"].tolist()):
            for sc in dict.fromkeys(old.loc[old["turns"] == t, "scheme"]):
                g = old[(old["turns"] == t) & (old["scheme"] == sc)]
                if sc == "B2":
                    keep = g[~g["kind"].isin(kinds)]
                    keep = keep[(keep["kind"] != "real") | keep["dialog"].isin(set(d.ids(SET_OF[t])))]  # D3
                    g = pd.concat([keep, new[(new["turns"] == t) & new["kind"].isin(kinds)]])
                    g = pd.concat([g[g["kind"] == "real"], g[g["kind"] == "decoy"]])
                parts.append(g)
        feats = pd.concat(parts, ignore_index=True)[old.columns]
        b2 = feats[feats["scheme"] == "B2"]
        for s, T in TURNS.items():  # D3: same genuine dialogues on both sides, in FED order
            gg = b2[b2["turns"] == T]
            assert a.limit or gg.loc[gg["kind"] == "real", "dialog"].tolist() == d.ids(s)
            assert a.limit or (gg["kind"] == "decoy").sum() == len(d.ids(s))
        feats.to_csv(d.E / f"features_{row}.csv", index=False)


def security(a):
    import b2ref_eval as be
    import eval_security as es
    d = Data(a.root)
    rel = {T: str((d.root / "decoys" / s / "decoys.jsonl").relative_to(ROOT)).replace("\\", "/") for s, T in TURNS.items()}
    be.DECOYS["B2LIU"] = rel
    for row in ("raw", "ck"):
        feats = pd.read_csv(d.E / f"features_{row}.csv", dtype={"dialog": str})
        saved = es.load_sets

        def load_sets(turns, sources, limit, decoys=None, _orig=saved, _row=row):
            """D3: eval_security's real set (used by S3) = the kept genuine dialogues; ck: their decryptions."""
            s = _orig(turns, sources, limit, decoys)
            keep = set(d.ids(SET_OF[turns]))
            s["real"] = [(i, u) for i, u in s["real"] if i in keep]
            assert [i for i, _ in s["real"]] == d.ids(SET_OF[turns]) and len(s["B2"]) == len(keep)
            if _row == "ck":
                s["real"] = [(i, d.ck(i, turns)) for i, _ in s["real"]]
            return s
        es.load_sets = load_sets
        try:
            be.run_main("B2LIU", feats, d.E / f"security_{row}")
        finally:
            es.load_sets = saved
    # reproduction check: the A1-A4 rows of both runs against the stored B2-fix security run
    old = pd.read_csv(ROOT / "outputs/b2_fix/security/distinguish.csv")
    chk = {}
    for row in ("raw", "ck"):
        new = pd.read_csv(d.E / f"security_{row}" / "distinguish.csv")
        m = old[old["scheme"] != "B2"].merge(new[new["scheme"] != "B2"], on=["turns", "scheme", "attacker"])
        cols = [c for c in old.columns if c not in ("turns", "scheme", "attacker")]
        chk[row] = {"rows": len(m), "max_abs_diff": float(max((m[c + "_x"] - m[c + "_y"]).abs().max() for c in cols))}
    (d.E / "security_check.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    print(json.dumps(chk), flush=True)


def kg_decodes(d):
    out = {}
    for p in sorted((d.root / "kg").glob("shard*/progress.jsonl")):
        for r in jl(p):
            out[r["id"], r["key"]] = [t["text"] for t in r["turns"]]
    return out


def kg(a):
    import eval_security as es
    from eval_b1 import grouped_oof, kg_ranks, kg_summary
    d = Data(a.root)
    k = json.loads((d.root / "inputs" / "kg.json").read_text(encoding="utf-8"))
    sub = [i for i in k["ids"] if i not in d.crashed]
    dec = kg_decodes(d)
    keys = {i: sorted(map(int, k["keys"][i])) for i in sub}
    if a.limit:  # smoke test: the keys that were decoded
        keys = {i: sorted(j for ii, j in dec if ii == i) for i in sub}
    missing = [(i, j) for i in sub for j in keys[i] if (i, j) not in dec]

    def subs(s):  # the subset dialogues of a setting (all of them in a full run: subset of dd10 of dd8)
        x = [i for i in sub if i in d.decoys[s]]
        assert a.limit or x == sub
        return x
    assert not missing, f"{len(missing)} key-guessing decryptions missing"
    path = d.E / "kg_features.csv"
    if not path.exists():
        sets = {}
        for s, T in TURNS.items():
            dk = d.decoys[s]
            cands = []
            for i in subs(s):
                cands.append((f"{i}|0", d.ck(i, T)))
                cands.append((f"{i}|1", [t["text"] for t in dk[i]["turns"][:T]]))
                cands += [(f"{i}|{j}", dec[i, j][:T]) for j in keys[i]]
            sets[T] = {"real": [(i, d.genuine[i][:T]) for i in subs(s)], "B2": cands}
        es.compute_features(argparse.Namespace(sources=["B2"], temperature={"B2": 1.0}), sets, "cuda").to_csv(path, index=False)
    kf = pd.read_csv(path, dtype={"dialog": str})
    cols_all = [c for x in ("S1", "S2", "S4") for c in es.FEATURES[x]]
    res, check = {}, {}
    for row in ("ck", "raw"):
        sec = pd.read_csv(d.E / f"features_{row}.csv", dtype={"dialog": str})
        for s, T in TURNS.items():
            if not subs(s):  # smoke test only
                continue
            g = sec[(sec["turns"] == T) & (sec["scheme"] == "B2")]
            k2id = {str(d.decoys[s][i]["k"]): i for i in d.ids(s)}
            real = g[g["kind"] == "real"].assign(cand=0)
            dco = g[g["kind"] == "decoy"].assign(cand=1)
            dco["dialog"] = dco["dialog"].map(k2id)
            x = kf[(kf["turns"] == T) & (kf["kind"] == "decoy")].copy()
            x[["dialog", "cand"]] = x["dialog"].str.split("|", expand=True).to_numpy()
            x["cand"] = x["cand"].astype(int)
            # candidates 0 and 1 of the subset: same texts in both feature runs (logged difference)
            c01 = x[x["cand"] <= (0 if row == "raw" else 1)].merge(pd.concat([real, dco]), on=["dialog", "cand"])
            if row == "raw":  # raw: cand 0 is the raw genuine text, scored as the "real" kind of kg_features
                rr = kf[(kf["turns"] == T) & (kf["kind"] == "real")].merge(real, on="dialog")
                check[f"{row}|{s}"] = float(max((rr[c + "_x"] - rr[c + "_y"]).abs().max() for c in cols_all))
            else:
                check[f"{row}|{s}"] = float(max((c01[c + "_x"] - c01[c + "_y"]).abs().max() for c in cols_all))
            df = pd.concat([real, dco, x[x["cand"] >= 2]], ignore_index=True)[["dialog", "cand"] + cols_all]
            for j, (att, cols) in enumerate(es.FEATURES.items()):
                _, _, _, pc = grouped_oof(df, cols, 42)
                sel = df["dialog"].isin(set(subs(s)))
                ranks = kg_ranks(df[sel], pc[sel])
                r = np.array([ranks[i] for i in subs(s)])
                summ = kg_summary(ranks)
                rng = np.random.default_rng([42, T, j, 0 if row == "ck" else 1])
                summ["s1_ci"] = es.boot_ci(lambda ix: float(np.mean(r[ix] == 1)), len(r), rng)
                summ["s10_ci"] = es.boot_ci(lambda ix: float(np.mean(r[ix] <= 10)), len(r), rng)
                summ["mrr_ci"] = es.boot_ci(lambda ix: float(np.mean(1 / r[ix])), len(r), rng)
                summ["candidates"] = int(df[sel].groupby("dialog").size().min())
                summ["fit_pairs"] = int((df["cand"] == 0).sum())
                res[f"{row}|{s}|{att}"] = summ
                print(row, s, att, json.dumps(summ), flush=True)
    (d.E / "kg.json").write_text(json.dumps({"results": res, "check_max_abs_diff_cand01": check}, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- item 5

def fed(a):
    """eval_fed.summarize on the kept genuine dialogues (D3) + all B2-Liu decoys, as scripts/b2ref_eval.fed."""
    from eval_fed import summarize
    d = Data(a.root)
    res = {}
    for s, T in TURNS.items():
        run = d.root / f"fed{T}"
        df = pd.read_csv(run / "scores_conditional.csv", dtype={"dialog": str})
        rep = json.loads((run / "report.json").read_text(encoding="utf-8"))
        sources = list(rep["scores"]["conditional"])
        real, dec = df[df["source"] == "real"], df[df["source"] == "B2"]
        assert real["dialog"].tolist() == d.order[s] and len(dec) == len(d.ids(s))
        sub = pd.concat([real[real["dialog"].isin(set(d.ids(s)))], dec])
        sm = summarize(sub, sources, np.random.default_rng(42))
        res[T] = {"n_genuine": int((sub["source"] == "real").sum()), "n_decoy": len(dec), "metrics": sm["B2"]["metrics"],
                  "all_478_or_322_genuine": rep["scores"]["conditional"]["B2"]["metrics"]}
    (d.E / "fed.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- item 8

def canon_hf(tok, text):
    """Liu's tokenization (decode_saac's preprocessing) with the .venv GPT-2 tokenizer, for texts of other schemes."""
    inp, out = tok.encode(text), []
    for t in inp:
        out += [198, 198] if t == 628 else [t]
    return out


def liu(a):
    import b2val_ours as bo
    from b2val_report import kl_uni, ppl_block, unigram
    from dailydialog import PROCESSED_DIR
    d = Data(a.root)
    env = bo.Env()
    msgs = []  # (set, setting, key, ids, text)
    for s, T in TURNS.items():
        for i in d.ids(s):
            for t in d.decoys[s][i]["turns"][:T]:
                msgs.append(("B2-Liu decoys", s, f"{i}|{t['turn']}", t["ids"], t["text"]))
            for t in d.dec[i][:T]:
                msgs.append(("B2-Liu correct-key decryptions", s, f"{i}|{t['turn']}", t["ids"], t["text"]))
            for t in d.enc[i][:T]:
                msgs.append(("DailyDialog test (raw genuine)", s, f"{i}|{t['turn']}", t["canon"], t["text"]))
        for name, base in (("B2 decoys", B2_DECOYS), ("B2-ref decoys", B2REF_DECOYS)):
            for r in jl(ROOT / base[T] / "decoys.jsonl")[:a.limit]:
                for j, text in enumerate(r["utterances"]):
                    msgs.append((name, s, f"{r['dialog']}|{j}", canon_hf(env.tok, text), text))
    path = d.E / "liu_scored.jsonl"
    done = {(r["set"], r["setting"], r["key"]) for r in jl(path)} if path.exists() else set()
    cache = {}
    t0 = time.perf_counter()
    with open(path, "a", encoding="utf-8") as f:
        for n, (name, s, key, ids, text) in enumerate(msgs):
            if (name, s, key) in done:
                continue
            ck = tuple(ids)
            if ck not in cache:
                lgs = bo.forward_logits(env, list(ids)) if ids else []
                cache[ck] = [float(bo.step_stats(lgs[p], t, [t])["nll"]) for p, t in enumerate(ids)]
            f.write(json.dumps({"set": name, "setting": s, "key": key, "n_ids": len(ids), "nll": cache[ck],
                                "text": text}, ensure_ascii=False) + "\n")
            if (n + 1) % 2000 == 0:
                f.flush()
                print(f"liu {n + 1}/{len(msgs)} ({(time.perf_counter() - t0) / 60:.1f} min)", flush=True)
    train = [u for sp in ("train", "attack_train") for r in jl(PROCESSED_DIR / f"dialogs_{sp}.jsonl") for u in r["utterances"]]
    ref = unigram(train)
    rows = []
    sc = pd.DataFrame(jl(path))
    for (name, s), g in sc.groupby(["set", "setting"], sort=False):
        m, md, c = ppl_block(list(g["nll"]))
        u = unigram(g["text"])
        x, y = kl_uni(u, ref), kl_uni(ref, u)
        rows.append({"set": name, "setting": s, "n": len(g), "excluded (0 tokens)": int((g["n_ids"] == 0).sum()),
                     "PPL mean": m, "PPL median": md, "PPL corpus": c, "D(set‖train) nats": x, "D(set‖train) bits": x / np.log(2),
                     "D(train‖set) nats": y, "D(train‖set) bits": y / np.log(2)})
    pd.DataFrame(rows).to_csv(d.E / "liu_metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(), flush=True)
    (d.E / "liu_info.json").write_text(json.dumps({"train_messages": len(train)}), encoding="utf-8")


# ---------------------------------------------------------------- items 1, 7, 9

def lengths(a):
    from b2val_b3_report import n_sent
    from lexical_longrange import tokens
    d = Data(a.root)
    aes = {r["id"]: r["turns"] for r in jl(d.root / "aes" / "aes.jsonl")}
    g1, g7, g9 = [], [], []
    for s, T in TURNS.items():
        for i in d.order[s]:
            for e, x, c in zip(d.enc[i][:T], d.dec[i][:T], aes[i][:T]):
                g1.append({"setting": s, "dialogue": i, "turn": e["turn"], "unable": e["unable"], "crash": bool(e["crash"]),
                           "events": e["events"], "L": e["L"], "wire_bytes": c["wire_bytes"], "genuine_tokens": len(e["canon"]),
                           "genuine_words": len(tokens(e["text"])), "decrypted": x["decrypted"],
                           **{k: x.get(k) for k in ("exact", "prefix", "tail_chars", "tail_tokens", "tail_newline",
                                                     "max_step_warning")},
                           "decrypted_tokens": len(x["ids"]) if x["decrypted"] else None, "enc_sec": e["sec"],
                           "dec_sec": x.get("sec")})
        for i in d.ids(s):
            for t in d.decoys[s][i]["turns"][:T]:
                g9.append({"setting": s, "scheme": "B2-Liu", "tokens": len(t["ids"]), "sentences": n_sent(t["text"]),
                           "newline": "\n" in t["text"], "max_steps": t["max_step_warning"], "sec": t["sec"]})
        for name, base in (("B2", B2_DECOYS), ("B2-ref", B2REF_DECOYS)):
            csv = pd.read_csv(ROOT / base[T] / "decoy.csv")
            texts = [u for r in jl(ROOT / base[T] / "decoys.jsonl") for u in r["utterances"]]
            assert len(texts) == len(csv)
            for n_tok, text in zip(csv["n_tokens"], texts):
                g9.append({"setting": s, "scheme": name, "tokens": int(n_tok), "sentences": n_sent(text),
                           "newline": "\n" in text, "max_steps": None, "sec": None})
    m = pd.DataFrame(g1)
    m.to_csv(d.E / "genuine_messages.csv", index=False)
    pd.DataFrame(g9).to_csv(d.E / "decoy_lengths.csv", index=False)
    for s in TURNS:
        x = m[(m["setting"] == s) & ~m["crash"]]
        g7.append({"setting": s, "messages": len(x),
                   "spearman(wire bytes, genuine GPT-2 tokens)": float(x["wire_bytes"].corr(x["genuine_tokens"], method="spearman")),
                   "spearman(L bits, genuine GPT-2 tokens)": float(x["L"].corr(x["genuine_tokens"], method="spearman")),
                   "spearman(wire bytes, genuine words)": float(x["wire_bytes"].corr(x["genuine_words"], method="spearman"))})
    pd.DataFrame(g7).to_csv(d.E / "length_leak.csv", index=False)
    print(pd.DataFrame(g7).to_string(), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["flags", "features", "security", "kg", "fed", "liu", "lengths"])
    p.add_argument("--root", default="outputs/b2_liu")
    p.add_argument("--limit", type=int, default=None, help="smoke test only (see features, kg, liu)")
    a = p.parse_args()
    t0 = time.perf_counter()
    globals()[a.mode](a)
    print(f"{a.mode} done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
