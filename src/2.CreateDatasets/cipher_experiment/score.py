"""Step 3: score decoded outputs -> scores.csv (per run) and scores_by_plaintext.csv."""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from cipherlib import norm


def clean_output(raw):
    s = re.sub(r"```[a-zA-Z]*", "", str(raw)).strip()
    s = re.sub(r"^\s*(plaintext|decrypted( text)?|answer)\s*:\s*", "", s, flags=re.I)
    return s.strip()


def take(text, n):
    """First n whitespace tokens (n=0 -> everything), then normalise."""
    toks = str(text).split()
    return norm(" ".join(toks[:n] if n else toks))


def acc(ref, dec):
    return max(0.0, 1 - Levenshtein.distance(ref, dec) / max(len(ref), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    args = ap.parse_args()

    pt = pd.read_csv(os.path.join(args.work, "plaintexts.csv"), keep_default_na=False).set_index("pid")
    ci = pd.read_csv(os.path.join(args.work, "ciphers.csv")).set_index("cipher_id")
    res = pd.read_json(os.path.join(args.work, "decode_results.jsonl"), lines=True)

    rows = []
    for r in res.itertuples():
        c = ci.loc[r.cipher_id]
        p = pt.loc[c["pid"]]
        n = int(r.prefix)
        ref = take(p["text"], n)
        dec = norm(clean_output(r.raw))
        cipher_n = take(c["ciphertext"], n)
        rw, dw, cw = ref.split(), dec.split(), cipher_n.split()
        row = dict(
            cipher_id=r.cipher_id, pid=c["pid"], group=c["group"], key_idx=c["key_idx"], prefix=n,
            n_chars=c["n_chars"], n_words=c["n_words"],
            decoded=dec,
            char_acc=acc(ref, dec),
            baseline_acc=acc(ref, cipher_n),  # credit for just echoing the ciphertext
            word_acc=sum(a == b for a, b in zip(rw, dw)) / max(len(rw), 1),
            exact=float(ref == dec),
            wordlen_match=sum(len(a) == len(b) for a, b in zip(cw, dw)) / max(len(cw), 1),
            same_wordcount=float(len(cw) == len(dw)),
            thinking_chars=getattr(r, "thinking_chars", 0),
        )
        if p["original"]:  # paraphrase / corrupted groups: compare to the real quote too
            orig = take(p["original"], n)
            row["char_acc_orig"] = acc(orig, dec)
            row["snapback"] = row["char_acc_orig"] - row["char_acc"]  # >0 => output closer to the famous quote
        rows.append(row)

    sc = pd.DataFrame(rows)
    sc.to_csv(os.path.join(args.work, "scores.csv"), index=False)

    full = sc[(sc["prefix"] == 0) & (sc["key_idx"] >= 0)]  # fresh keys only
    agg = {"char_acc": ["mean", "std"], "word_acc": "mean", "exact": "mean", "wordlen_match": "mean"}
    if "snapback" in full:
        agg["snapback"] = "mean"
    byp = full.groupby("pid").agg(agg)
    byp.columns = ["_".join(c).strip("_") if c[1] != "mean" else c[0] for c in byp.columns]
    byp = byp.rename(columns={"char_acc_std": "char_acc_sd"}).reset_index()
    byp = pt.reset_index()[["pid", "group", "text", "n_chars", "n_words"]].merge(byp, on="pid")
    byp.to_csv(os.path.join(args.work, "scores_by_plaintext.csv"), index=False)

    pub = sc[(sc["prefix"] == 0) & (sc["key_idx"] < 0)]
    if len(pub):
        cmp = (pub.groupby("pid")["char_acc"].mean().rename("acc_published").to_frame()
               .join(full.groupby("pid")["char_acc"].mean().rename("acc_fresh"), how="inner"))
        cmp["diff"] = cmp["acc_published"] - cmp["acc_fresh"]
        cmp = cmp.join(pt[["group"]]).reset_index()
        cmp.to_csv(os.path.join(args.work, "published_vs_fresh.csv"), index=False)
        print("\npublished minus fresh-key accuracy (positive => published cipher is easier, suggests memorization):")
        print(cmp.groupby("group")[["acc_published", "acc_fresh", "diff"]].mean().round(3).to_string())

    print(full.groupby("group")[["char_acc", "word_acc", "exact", "wordlen_match"]].mean().round(3).to_string())
    print(f"wrote scores.csv ({len(sc)} rows) and scores_by_plaintext.csv ({len(byp)} rows)")


if __name__ == "__main__":
    main()