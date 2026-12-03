"""Step 1: spreadsheet -> plaintexts.csv + ciphers.csv

Input: .xlsx (one sheet per group, sheet name = group, OR a 'group' column) or .csv.
Columns (case-insensitive): text (or plaintext/sentence) [required],
                            group [if not one-sheet-per-group],
                            topic [optional],
                            original [optional; for paraphrased/corrupted groups:
                                      the real famous quote the item derives from]
                            published_ciphertext [optional; the real Codebusters ciphertext
                                      for this plaintext; added as an extra cipher, key_idx = -1]
"""
import argparse
import os
import random

import pandas as pd

from cipherlib import ALPHA, decrypt, encrypt, make_key, substitution_map


def read_table(path):
    if path.lower().endswith((".xlsx", ".xls")):
        frames = []
        for name, d in pd.read_excel(path, sheet_name=None).items():
            d.columns = [str(c).strip().lower() for c in d.columns]
            if "group" not in d.columns:
                d["group"] = name
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
    else:
        df = pd.read_csv(path)
        df.columns = [str(c).strip().lower() for c in df.columns]
    for alt in ("plaintext", "sentence"):
        if "text" not in df.columns and alt in df.columns:
            df = df.rename(columns={alt: "text"})
    if "text" not in df.columns or "group" not in df.columns:
        raise SystemExit(f"need 'text' and 'group' columns, found {list(df.columns)}")
    return df


def clean(s):
    s = str(s).replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2014", "-").replace("\u2013", "-")
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--work", default="work")
    ap.add_argument("--n-keys", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref-group", default="codebusters")
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)

    df = read_table(args.input)
    df = df[df["text"].notna() & (df["text"].astype(str).str.strip() != "")].copy()
    df["text"] = df["text"].map(clean)
    df["group"] = df["group"].astype(str).str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
    df = df.drop_duplicates(subset=["group", "text"]).reset_index(drop=True)
    if "topic" not in df.columns:
        df["topic"] = ""
    if "original" not in df.columns:
        df["original"] = ""
    df["original"] = df["original"].fillna("").map(lambda s: clean(s) if str(s).strip() else "")
    if "published_ciphertext" not in df.columns:
        df["published_ciphertext"] = ""
    df["published_ciphertext"] = df["published_ciphertext"].fillna("").map(
        lambda s: clean(s).upper() if str(s).strip() else "")
    df["pid"] = [f"{g}_{i:04d}" for i, g in enumerate(df["group"])]
    df["n_chars"] = df["text"].str.len()
    df["n_letters"] = df["text"].map(lambda s: sum(c in ALPHA for c in s.upper()))
    df["n_words"] = df["text"].str.split().map(len)
    df[["pid", "group", "text", "topic", "original", "n_chars", "n_letters", "n_words"]].to_csv(
        os.path.join(args.work, "plaintexts.csv"), index=False)

    rows = []
    for r in df.itertuples():
        for j in range(args.n_keys):
            key = make_key(random.Random(f"{args.seed}-{r.pid}-{j}"))
            ct = encrypt(r.text, key)
            assert decrypt(ct, key) == r.text.upper(), "round-trip failed"
            rows.append(dict(cipher_id=f"{r.pid}_k{j}", pid=r.pid, group=r.group, key_idx=j,
                             key=key, ciphertext=ct, n_chars=r.n_chars, n_words=r.n_words))
    n_pub = n_bad = 0
    for r in df.itertuples():
        pub = r.published_ciphertext
        if not pub:
            continue
        if substitution_map(r.text, pub) is None:
            n_bad += 1
            print(f"WARNING: published ciphertext is not a consistent substitution of the plaintext for {r.pid}; skipped")
            continue
        rows.append(dict(cipher_id=f"{r.pid}_pub", pid=r.pid, group=r.group, key_idx=-1,
                         key="", ciphertext=pub, n_chars=r.n_chars, n_words=r.n_words))
        n_pub += 1
    if n_pub or n_bad:
        print(f"published ciphertexts: {n_pub} added, {n_bad} rejected")
    pd.DataFrame(rows).to_csv(os.path.join(args.work, "ciphers.csv"), index=False)

    stats = df.groupby("group")["n_chars"].agg(["count", "mean", "std", "min", "max"]).round(1)
    print(stats.to_string())
    if args.ref_group in stats.index:
        ref_mean = stats.loc[args.ref_group, "mean"]
        for g, m in stats["mean"].items():
            if abs(m - ref_mean) / ref_mean > 0.2:
                print(f"WARNING: group '{g}' mean length {m} differs >20% from '{args.ref_group}' ({ref_mean}); length-match it.")
    else:
        print(f"WARNING: reference group '{args.ref_group}' not found; groups = {list(stats.index)}")
    print(f"wrote {len(df)} plaintexts and {len(rows)} ciphers to {args.work}/")


if __name__ == "__main__":
    main()