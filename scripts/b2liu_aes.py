"""B2-Liu AES step (project .venv): AES-256-CTR of each genuine turn's L-bit string, correct-key decryption.

    python scripts/b2liu_aes.py [--root outputs/b2_liu]

Per dialogue the Argon2id key of src/cipher.py (default KDFParams) from the password and salt of inputs/passwords.json.
Per turn (decision D4): the L bits of decode_saac, zero-padded to ceil(L/8) bytes (MSB first); ciphertext =
cipher.encrypt_seed(key, padded bytes, nonce) = nonce (16 B) || AES-256-CTR, followed by one byte holding the number of
pad bits, so the receiver recovers exactly L bits. Wire length = 17 + ceil(L/8) bytes. Nonces from
random.Random(nonce_seed).randbytes(16), one per turn in order. The correct key decrypts with cipher.decrypt_seed; the
recovered bits must equal the encrypted bits (asserted). Turns where decode_saac crashed have no ciphertext.
Writes <root>/aes/aes.jsonl (one line per dialogue) and report.json.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from cipher import NONCE_BYTES, decrypt_seed, derive_key, encrypt_seed  # noqa: E402


def jl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def pack(bits):
    pad = (-len(bits)) % 8
    b = bits + "0" * pad
    return int(b, 2).to_bytes(len(b) // 8, "big"), pad


def unpack(data, pad, n):
    s = format(int.from_bytes(data, "big"), "0%db" % (8 * len(data)))
    return s[:len(s) - pad] if pad else s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="outputs/b2_liu")
    a = p.parse_args()
    root = ROOT / a.root
    out = root / "aes"
    out.mkdir(parents=True, exist_ok=True)
    pw = json.loads((root / "inputs" / "passwords.json").read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    n_turns = n_ok = 0
    with open(out / "aes.jsonl", "w", encoding="utf-8") as f:
        for r in jl(root / "encode" / "progress.jsonl"):
            p_ = pw[r["id"]]
            key = derive_key(p_["password"], bytes.fromhex(p_["salt"]))
            nrng = random.Random(p_["nonce_seed"])
            turns = []
            for t in r["turns"]:
                nonce = nrng.randbytes(NONCE_BYTES)  # drawn for every turn, so nonces do not depend on crashes
                if t["bits"] is None:
                    turns.append({"turn": t["turn"], "L": None, "ct": None, "wire_bytes": None, "dec_bits": None})
                    continue
                data, pad = pack(t["bits"])
                ct = encrypt_seed(key, data, nonce) + bytes([pad])
                dec = unpack(decrypt_seed(key, ct[:-1], len(ct) - 1 - NONCE_BYTES), ct[-1], t["L"])
                assert dec == t["bits"] and len(dec) == t["L"], (r["id"], t["turn"])
                n_turns += 1
                n_ok += dec == t["bits"]
                turns.append({"turn": t["turn"], "L": t["L"], "ct": ct.hex(), "wire_bytes": len(ct), "dec_bits": dec})
            f.write(json.dumps({"id": r["id"], "salt": p_["salt"], "turns": turns}) + "\n")
    rep = {"turns_encrypted": n_turns, "correct_key_bits_identical": n_ok, "minutes": (time.perf_counter() - t0) / 60}
    (out / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep), flush=True)


if __name__ == "__main__":
    main()
