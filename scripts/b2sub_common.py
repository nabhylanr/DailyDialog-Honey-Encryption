"""Shared helpers of the B2 encryptable-subset re-evaluation (scripts/b2sub_*.py, outputs/b2_subset/).

Encryptable subset of a setting = the dialogues / sequences / sentences whose every B2 message is encrypted_ok in
outputs/genuine_check/genuine_flags.csv. Position k of a genuine item = its index in the stored real order (the order
of the B2 real rows of the stored features.csv, = the order of load_sets); B2 decoy k = decoy with dialog id k.
Primary: subset genuine + the decoys at the same positions. Sensitivity: subset genuine + all saved B2 decoys.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "b2_subset"
FLAGS = ROOT / "outputs" / "genuine_check" / "genuine_flags.csv"
SEED = 42


def subset_ids(setting):
    """Fully B2-encrypted genuine ids of a genuine_check setting (dd8, dd10, seq8, single)."""
    g = pd.read_csv(FLAGS, dtype={"dialogue": str}, usecols=["scheme", "setting", "dialogue", "encrypted_ok"])
    g = g[(g["scheme"] == "B2") & (g["setting"] == setting)]
    ok = g["encrypted_ok"].astype(str).eq("True").groupby(g["dialogue"]).all()
    return set(ok[ok].index)


def select(feats, turns, ids, mode):
    """B2 rows of `feats` at `turns` restricted to the subset (row order kept); (rows, positions K)."""
    g = feats[(feats["turns"] == turns) & (feats["scheme"] == "B2")]
    real = g[g["kind"] == "real"]
    K = [k for k, d in enumerate(real["dialog"]) if d in ids]
    keep_real = real["dialog"].isin(ids)
    dec = g[g["kind"] == "decoy"]
    assert all(int(d) == k for k, d in enumerate(dec["dialog"])), "decoy id must equal its position"
    keep_dec = dec["dialog"].astype(int).isin(K) if mode == "primary" else pd.Series(True, index=dec.index)
    return pd.concat([real[keep_real], dec[keep_dec]]), K


def replace_b2(feats, turns_list, ids_by_turns, mode):
    """features with the B2 rows of every setting replaced by the subset selection (all other rows untouched)."""
    parts, K = [], {}
    for t in dict.fromkeys(feats["turns"].tolist()):
        other = feats[(feats["turns"] == t) & (feats["scheme"] != "B2")]
        if t in turns_list:
            sel, K[t] = select(feats, t, ids_by_turns[t], mode)
        else:
            sel = feats[(feats["turns"] == t) & (feats["scheme"] == "B2")]
        # keep the stored block order: sources in their cached order, B2 where it was
        order = list(dict.fromkeys(feats.loc[feats["turns"] == t, "scheme"]))
        for s in order:
            parts.append(sel if s == "B2" else other[other["scheme"] == s])
    return pd.concat(parts, ignore_index=True), K


class DivergenceFilter:
    """Wraps eval_security.divergence: for the registered B2 decoy lists, the genuine side is the subset and, in the
    primary mode, the decoy side is the decoys at the kept positions. Every other call is passed through unchanged."""

    def __init__(self, es, mode):
        self.es, self.mode, self.reg, self.orig = es, mode, {}, es.divergence

    def register(self, decoy_list, ids, K):
        self.reg[id(decoy_list)] = (decoy_list, ids, K)

    def __call__(self, real, decoy, rng, B=1000):
        if id(decoy) in self.reg:
            _, ids, K = self.reg[id(decoy)]
            real = [x for x in real if x[0] in ids]
            if self.mode == "primary":
                assert all(int(decoy[k][0]) == k for k in K)
                decoy = [decoy[k] for k in K]
        return self.orig(real, decoy, rng, B)


def kg_subset(es, scores, turns, scheme_rows, K, seed=SEED, with_ranks=False):
    """Key guessing of the subset genuine dialogues against the 99-decoy pool of the original run.

    scores: sensitivity-fit scores (subset genuine + all decoys), one column per attacker, P(decoy).
    The pool of the genuine dialogue at original position k is drawn with seed + k, as in the original
    eval_security.key_guessing over all genuine dialogues.
    """
    g = scores[(scores["turns"] == turns) & (scores["scheme"] == scheme_rows)]
    real, dec = g[g["kind"] == "real"], g[g["kind"] == "decoy"]
    assert len(real) == len(K)
    out = {}
    for att in es.FEATURES:
        rp, dp = 1 - real[att].to_numpy(), 1 - dec[att].to_numpy()
        ranks = np.array([es.key_guessing(np.array([r]), dp, seed + k)[0] for r, k in zip(rp, K)])
        out[att] = {"n": len(ranks), "s1": float(np.mean(ranks == 1)), "s10": float(np.mean(ranks <= 10)),
                    "mrr": float(np.mean(1 / ranks)), "pool": len(dp), **({"ranks": ranks} if with_ranks else {})}
    return out

