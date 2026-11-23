"""Shared helpers: Aristocrat (monoalphabetic) cipher + text normalisation."""
import re
import string

ALPHA = string.ascii_uppercase


def make_key(rng):
    """Random substitution alphabet with no fixed points (Aristocrat convention).
    Plaintext letter ALPHA[i] is replaced by key[i]."""
    while True:
        perm = list(ALPHA)
        rng.shuffle(perm)
        if all(a != b for a, b in zip(ALPHA, perm)):
            return "".join(perm)


def encrypt(text, key):
    table = dict(zip(ALPHA, key))
    return "".join(table.get(ch, ch) for ch in text.upper())


def decrypt(ct, key):
    inv = {c: p for p, c in zip(ALPHA, key)}
    return "".join(inv.get(ch, ch) for ch in ct.upper())


def norm(s):
    """Uppercase, every run of non-letters -> one space. Used for all scoring."""
    return re.sub(r"[^A-Z]+", " ", str(s).upper()).strip()
