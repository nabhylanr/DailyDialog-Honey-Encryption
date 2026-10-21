"""AES-256-CTR over DTE seeds, with the key derived from a password by Argon2id.

Per turn, the ciphertext is nonce (16 bytes, random) || AES-256-CTR(key, nonce, seed). There is no authentication tag,
padding or length field: decrypting under any key returns a seed of the right length, and the DTE decodes every seed,
so a wrong key yields a decoy instead of an error. A tag or MAC would let an attacker reject a key without looking at
the decoy, which defeats honey encryption. The ciphertext length depends only on the seed length.

The salt is per conversation and is stored in the clear next to the ciphertexts. The Argon2id parameters are fixed
constants of the scheme, not stored per conversation, so they reveal nothing about the password.
"""
import secrets
from dataclasses import dataclass

from argon2.low_level import Type, hash_secret_raw
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

KEY_BYTES = 32
SALT_BYTES = 16
NONCE_BYTES = 16  # full CTR counter block


@dataclass(frozen=True)
class KDFParams:
    time_cost: int = 3
    memory_cost: int = 64 * 1024  # KiB
    parallelism: int = 4


def new_salt():
    return secrets.token_bytes(SALT_BYTES)


def derive_key(password, salt, params=KDFParams()):
    if len(salt) != SALT_BYTES:
        raise ValueError(f"salt must be {SALT_BYTES} bytes")
    if isinstance(password, str):
        password = password.encode("utf-8")
    return hash_secret_raw(password, salt, time_cost=params.time_cost, memory_cost=params.memory_cost,
                           parallelism=params.parallelism, hash_len=KEY_BYTES, type=Type.ID)


def _ctr(key, nonce, data):
    if len(key) != KEY_BYTES:
        raise ValueError(f"key must be {KEY_BYTES} bytes")
    c = Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor()
    return c.update(data) + c.finalize()


def encrypt_seed(key, seed, nonce=None):
    nonce = secrets.token_bytes(NONCE_BYTES) if nonce is None else nonce
    if len(nonce) != NONCE_BYTES:
        raise ValueError(f"nonce must be {NONCE_BYTES} bytes")
    return nonce + _ctr(key, nonce, seed)


def decrypt_seed(key, ciphertext, seed_bytes):
    """Seed under `key`; any key gives a seed. Only a wrong ciphertext length is an error (it is not key-dependent)."""
    if len(ciphertext) != NONCE_BYTES + seed_bytes:
        raise ValueError(f"ciphertext must be {NONCE_BYTES + seed_bytes} bytes")
    return _ctr(key, ciphertext[:NONCE_BYTES], ciphertext[NONCE_BYTES:])


@dataclass
class Conversation:
    """What is transmitted for one conversation: the salt and one fixed-length ciphertext per turn."""
    salt: bytes
    turns: list


def encrypt_conversation(password, seeds, salt=None, params=KDFParams()):
    salt = new_salt() if salt is None else salt
    key = derive_key(password, salt, params)
    return Conversation(salt, [encrypt_seed(key, s) for s in seeds])


def decrypt_conversation(password, conv, seed_bytes, params=KDFParams()):
    key = derive_key(password, conv.salt, params)
    return [decrypt_seed(key, c, seed_bytes) for c in conv.turns]
