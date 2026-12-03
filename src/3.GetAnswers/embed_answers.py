"""Step 2: embed Gemma's answers (and optionally the questions) with EmbeddingGemma 2,
then the same recipe as embed_corpus_gemma.py: L2 -> PCA(50) -> PaCMAP 2D -> scatter
coloured by category, plus per-label silhouette / intra-cosine and Davies-Bouldin.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from embed_corpus_gemma import (OKABE_ITO, TAB25, compute_metrics, embed_texts,  # noqa: E402
                                plot_by_labels, run_pacmap)


def embed_cached(texts, path, args):
    h = hashlib.md5("\x1f".join(texts).encode()).hexdigest()
    if os.path.exists(path) and not args.force_embed:
        z = np.load(path)
        if str(z["hash"]) == h:
            print(f"loaded cached embeddings from {path}")
            return z["emb"]
    emb = embed_texts(texts, args.model, args.prompt_name, args.batch_size,
                      args.max_seq_length, args.truncate_dim)
    np.savez(path, emb=emb, hash=np.array(h))
    return emb


def labels_for_plot(labels, max_labels):
    """Keep the max_labels-1 most common labels, lump the rest into 'Other' (plot only)."""
    s = pd.Series(labels)
    vc = s.value_counts()
    if len(vc) <= max_labels:
        return s.tolist()
    keep = set(vc.index[:max_labels - 1])
    return [l if l in keep else "Other" for l in s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--answers", required=True, help="answers JSONL from answer_questions_ollama.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-cols", default="broad_field,type",
                    help="comma list of CSV columns to colour / score by")
    ap.add_argument("--max-labels", type=int, default=25, help="plot at most this many colours")
    ap.add_argument("--also-questions", action="store_true", help="also embed + plot the questions")
    ap.add_argument("--drop-truncated", action="store_true",
                    help="drop answers that hit the token limit (done_reason == 'length')")
    ap.add_argument("--model", default="google/embeddinggemma-2")
    ap.add_argument("--prompt-name", default="Clustering")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-seq-length", type=int, default=2048)
    ap.add_argument("--truncate-dim", type=int, default=768, choices=[128, 256, 512, 768])
    ap.add_argument("--force-embed", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    df["qid"] = range(len(df))
    ans = pd.read_json(args.answers, lines=True)[["qid", "answer", "done_reason", "eval_count"]]
    df = df.merge(ans, on="qid", how="inner")
    n0 = len(df)
    df["answer"] = df["answer"].fillna("").astype(str)
    df = df[df["answer"].str.strip() != ""]
    if args.drop_truncated and "done_reason" in df:
        df = df[df["done_reason"] != "length"]
    n_trunc = int((df["done_reason"] == "length").sum()) if "done_reason" in df else 0
    print(f"{n0} answered rows -> {len(df)} used; {n_trunc} answers hit the token limit")
    df = df.reset_index(drop=True)
    df.to_csv(os.path.join(args.out_dir, "merged.csv"), index=False)

    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    for c in label_cols:
        if c not in df.columns:
            raise SystemExit(f"label column {c!r} not in CSV; columns: {list(df.columns)}")
        df[c] = df[c].fillna("Unknown").astype(str)

    views = [("answers", "answer")] + ([("questions", "question")] if args.also_questions else [])
    for tag, col in views:
        out = os.path.join(args.out_dir, tag)
        os.makedirs(out, exist_ok=True)
        print(f"\n################  embedding {tag}  ################")
        texts = df[col].astype(str).tolist()
        emb = embed_cached(texts, os.path.join(out, "embeddings.npz"), args)
        X, coords = run_pacmap(emb)
        np.save(os.path.join(out, "pacmap_2d.npy"), coords)

        summary = []
        for lc in label_cols:
            labels = df[lc].tolist()
            plabels = labels_for_plot(labels, args.max_labels)
            n_lab = len(set(plabels))
            palette = OKABE_ITO if n_lab <= len(OKABE_ITO) else TAB25
            plot_by_labels(coords, plabels, palette,
                           f"PaCMAP of Gemma {tag} coloured by {lc}",
                           14 if n_lab <= len(OKABE_ITO) else 9, lc,
                           os.path.join(out, f"pacmap_{lc}"))
            mdf, db = compute_metrics(X, labels, f"{tag}/{lc}")
            mdf.to_csv(os.path.join(out, f"metrics_{lc}.csv"), index=False)
            summary.append(f"{lc}: Davies-Bouldin = {db:.4f} ({len(set(labels))} labels)")
        with open(os.path.join(out, "davies_bouldin.txt"), "w") as f:
            f.write("\n".join(summary) + "\n")
    print("\ndone:", args.out_dir)


if __name__ == "__main__":
    main()