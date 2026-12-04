"""Step 3: score every condition found in work/decode_<condition>.jsonl.

For each condition it writes work/results_<condition>/ containing everything analyze.py needs
(scores.csv = finished attempts only, scores_by_plaintext.csv, plaintexts.csv, ciphers.csv)
plus scores_all_attempts.csv (incl. unfinished). Unfinished attempts get NO accuracy (NaN, not 0):
they are reported as completion rate, tokens spent, and a "strict" accuracy where they count as wrong.
"""
import argparse
import glob
import json
import os
import re
import shutil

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


def load_condition(path):
    recs = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if not d.get("status"):
                ok = bool(str(d.get("raw") or "").strip()) and d.get("done_reason") != "length"
                d["status"] = "ok" if ok else "incomplete"
            recs[(d["cipher_id"], int(d["prefix"]))] = d  # last record per job wins
    return list(recs.values())


def score_condition(recs, pt, ci):
    rows = []
    for d in recs:
        c = ci.loc[d["cipher_id"]]
        p = pt.loc[c["pid"]]
        n = int(d["prefix"])
        fin = d["status"] == "ok"
        row = dict(cipher_id=d["cipher_id"], pid=c["pid"], group=c["group"], key_idx=c["key_idx"], prefix=n,
                   n_chars=c["n_chars"], n_words=c["n_words"], finished=int(fin),
                   tokens=pd.to_numeric(d.get("eval_count"), errors="coerce"),
                   thinking_chars=d.get("thinking_chars", 0), done_reason=d.get("done_reason"),
                   num_predict=d.get("num_predict"), num_ctx=d.get("num_ctx"))
        row["tokens_per_char"] = row["tokens"] / c["n_chars"]
        if fin:
            ref = take(p["text"], n)
            dec = norm(clean_output(d["raw"]))
            cipher_n = take(c["ciphertext"], n)
            rw, dw, cw = ref.split(), dec.split(), cipher_n.split()
            row.update(decoded=dec, char_acc=acc(ref, dec), baseline_acc=acc(ref, cipher_n),
                       word_acc=sum(a == b for a, b in zip(rw, dw)) / max(len(rw), 1),
                       exact=float(ref == dec),
                       wordlen_match=sum(len(a) == len(b) for a, b in zip(cw, dw)) / max(len(cw), 1),
                       same_wordcount=float(len(cw) == len(dw)))
            if p["original"]:  # paraphrase / corrupted groups: compare to the real quote too
                row["char_acc_orig"] = acc(take(p["original"], n), dec)
                row["snapback"] = row["char_acc_orig"] - row["char_acc"]  # >0 => closer to the famous quote
        else:
            row["decoded"] = ""
        rows.append(row)
    sc = pd.DataFrame(rows)
    sc["char_acc_strict"] = sc["char_acc"].fillna(0.0)  # unfinished counted as wrong
    return sc


def group_table(full):
    return full.groupby("group").agg(
        attempts=("finished", "size"), completion=("finished", "mean"),
        acc_if_finished=("char_acc", "mean"), acc_strict=("char_acc_strict", "mean"),
        tokens_per_char=("tokens_per_char", "mean")).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    args = ap.parse_args()

    pt = pd.read_csv(os.path.join(args.work, "plaintexts.csv"), keep_default_na=False).set_index("pid")
    ci = pd.read_csv(os.path.join(args.work, "ciphers.csv")).set_index("cipher_id")

    files = sorted(glob.glob(os.path.join(args.work, "decode_*.jsonl")))
    conds = {}
    for f in files:
        name = os.path.basename(f)[len("decode_"):-len(".jsonl")]
        if name in ("results", "failures"):
            print(f"NOTE: skipping legacy file {os.path.basename(f)} (see the migration step; rename into decode_<condition>.jsonl)")
            continue
        conds[name] = f
    if not conds:
        raise SystemExit(f"no decode_<condition>.jsonl files in {args.work}")

    compare = []
    for cond, path in conds.items():
        print(f"\n================ condition: {cond}")
        sc = score_condition(load_condition(path), pt, ci)
        out = os.path.join(args.work, f"results_{cond}")
        os.makedirs(out, exist_ok=True)
        for fn in ("plaintexts.csv", "ciphers.csv"):
            shutil.copy(os.path.join(args.work, fn), os.path.join(out, fn))
        sc.to_csv(os.path.join(out, "scores_all_attempts.csv"), index=False)
        sc[sc["finished"] == 1].to_csv(os.path.join(out, "scores.csv"), index=False)  # what analyze.py reads

        settings = sc[["num_predict", "num_ctx"]].drop_duplicates().values.tolist()
        print(f"{len(sc)} attempts, {int(sc['finished'].sum())} finished; (num_predict, num_ctx) used: {settings}")

        full = sc[(sc["prefix"] == 0) & (sc["key_idx"] >= 0)]  # fresh keys only
        g = full.groupby("pid")
        byp = g.agg(n_attempts=("finished", "size"), completion=("finished", "mean"),
                    char_acc=("char_acc", "mean"), char_acc_sd=("char_acc", "std"),
                    char_acc_strict=("char_acc_strict", "mean"),
                    word_acc=("word_acc", "mean"), exact=("exact", "mean"),
                    wordlen_match=("wordlen_match", "mean"),
                    tokens_mean=("tokens", "mean"), tokens_per_char=("tokens_per_char", "mean"))
        if "snapback" in full:
            byp["snapback"] = g["snapback"].mean()
        byp = byp.reset_index()
        byp = pt.reset_index()[["pid", "group", "text", "n_chars", "n_words"]].merge(byp, on="pid")
        byp.to_csv(os.path.join(out, "scores_by_plaintext.csv"), index=False)  # char_acc is NaN if no key finished

        tab = group_table(full)
        tab.to_csv(os.path.join(out, "group_scores.csv"))
        print(tab.to_string())
        print("(acc_if_finished covers only attempts that produced an answer; acc_strict counts the others as wrong)")
        compare.append(tab.reset_index().assign(condition=cond))

        pub = sc[(sc["prefix"] == 0) & (sc["key_idx"] < 0)]
        if len(pub):
            cmp = (pub.groupby("pid")["char_acc"].mean().rename("acc_published").to_frame()
                   .join(full.groupby("pid")["char_acc"].mean().rename("acc_fresh"), how="inner"))
            cmp["diff"] = cmp["acc_published"] - cmp["acc_fresh"]
            cmp = cmp.join(pt[["group"]]).reset_index()
            cmp.to_csv(os.path.join(out, "published_vs_fresh.csv"), index=False)
            print("\npublished minus fresh-key accuracy (positive => published cipher is easier, suggests memorization):")
            print(cmp.groupby("group")[["acc_published", "acc_fresh", "diff"]].mean().round(3).to_string())
        print(f"wrote {out}/")

    comp = pd.concat(compare)
    comp.to_csv(os.path.join(args.work, "compare_conditions.csv"), index=False)
    if len(conds) > 1:
        print("\n================ conditions side by side")
        print(comp.pivot(index="group", columns="condition",
                         values=["completion", "acc_if_finished", "acc_strict", "tokens_per_char"]).round(3).to_string())


if __name__ == "__main__":
    main()