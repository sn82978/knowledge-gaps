import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="CSV with labels (original questions CSV or merged.csv)")
    ap.add_argument("--coords", required=True, help="path to pacmap_2d.npy")
    ap.add_argument("--label-col", default="type", help="column to color by (default: type)")
    ap.add_argument("--out", default="pacmap_subtopic.png", help="output image path")
    ap.add_argument("--title", default=None, help="optional custom title")
    args = ap.parse_args()

    # load data
    df = pd.read_csv(args.csv)
    coords = np.load(args.coords)

    # basic checks
    if args.label_col not in df.columns:
        raise SystemExit(
            f"Column {args.label_col!r} not found.\n"
            f"Available columns: {list(df.columns)}"
        )

    if len(df) != len(coords):
        raise SystemExit(
            f"Row mismatch: CSV has {len(df)} rows but PaCMAP coords have {len(coords)} points.\n"
            f"If you filtered or dropped rows when generating embeddings, use merged.csv instead of the original CSV."
        )

    labels = df[args.label_col].fillna("Unknown").astype(str)
    unique_labels = sorted(labels.unique())

    # make plot
    plt.figure(figsize=(10, 8))

    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % 20) for i in range(len(unique_labels))]

    for i, lab in enumerate(unique_labels):
        mask = labels == lab
        plt.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=20,
            alpha=0.8,
            color=colors[i],
            label=f"{lab} (n={mask.sum()})",
        )

    plt.xlabel("PaCMAP 1")
    plt.ylabel("PaCMAP 2")
    plt.title(args.title or f"PaCMAP colored by {args.label_col}")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    plt.tight_layout()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    plt.savefig(args.out, dpi=300, bbox_inches="tight")
    print(f"saved plot to {args.out}")


if __name__ == "__main__":
    main()