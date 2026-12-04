"""Step 4: embeddings, PaCMAP maps, cluster metrics, distance-to-Codebusters vs accuracy.

Uses the same recipe as your embed_corpus_gemma.py (EmbeddingGemma -> L2 -> PCA(50) -> PaCMAP).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

np.random.seed(42)
PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00",
           "#CC79A7", "#000000", "#999999", "#8c564b", "#17becf", "#bcbd22"]


# ---------------------------------------------------------------- embedding
def embed_cached(texts, path, args):
    if os.path.exists(path) and not args.force_embed:
        e = np.load(path)
        if len(e) == len(texts):
            print(f"loaded {path}")
            return e
    import torch
    from sentence_transformers import SentenceTransformer
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32  # never float16 (NaNs)
    model = SentenceTransformer(args.embed_model, model_kwargs={"torch_dtype": dtype},
                                config_kwargs={"vision_config": None, "audio_config": None})
    model.max_seq_length = args.max_seq_length
    e = model.encode([t if t.strip() else "." for t in texts], prompt_name=args.prompt_name,
                     batch_size=args.batch_size, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=True).astype(np.float32)
    if not np.isfinite(e).all():
        raise SystemExit("NaN/Inf in embeddings")
    np.save(path, e)
    return e


def run_pacmap(E):
    import pacmap
    X = E / np.linalg.norm(E, axis=1, keepdims=True)
    Xr = PCA(n_components=min(50, len(X) - 1), random_state=42).fit_transform(X).astype(np.float32)
    k = 10
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(Xr)
    _, idx = nn.kneighbors(Xr)
    pairs = np.column_stack([np.repeat(np.arange(len(Xr)), k), idx[:, 1:].ravel()]).astype(np.int32)
    red = pacmap.PaCMAP(n_components=2, n_neighbors=k, MN_ratio=0.5, FP_ratio=2.0,
                        apply_pca=False, random_state=42)
    red.pair_neighbors = pairs
    return red.fit_transform(Xr, init="pca")


# ---------------------------------------------------------------- plots
def scatter_cat(coords, labels, title, path):
    uniq = list(dict.fromkeys(labels))
    cmap = {u: PALETTE[i % len(PALETTE)] for i, u in enumerate(uniq)}
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(coords[:, 0], coords[:, 1], c=[cmap[l] for l in labels], s=14, alpha=0.75)
    ax.legend(handles=[plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap[u],
                                  markersize=9, label=u) for u in uniq],
              bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.set_title(title, fontsize=16)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def scatter_cont(coords, values, title, label, path):
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=values, cmap="viridis", s=14, alpha=0.85)
    fig.colorbar(sc, label=label)
    ax.set_title(title, fontsize=16)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- metrics
def mean_pairwise_cos(E):
    n = len(E)
    if n < 2:
        return float("nan")
    E = E.astype(np.float64)
    s = E.sum(0)
    return float((s @ s - (E ** 2).sum()) / (n * (n - 1)))


def separation(E, labels):
    labels = np.asarray(labels)
    if len(set(labels)) < 2:
        return float("nan"), float("nan")
    return (float(silhouette_score(E, labels, metric="cosine")),
            float(davies_bouldin_score(E, labels)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="work")
    ap.add_argument("--ref-group", default="codebusters")
    ap.add_argument("--k", type=int, default=10, help="neighbours for distance-to-reference")
    ap.add_argument("--embed-model", default="google/embeddinggemma-2")
    ap.add_argument("--prompt-name", default="Clustering")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--force-embed", action="store_true")
    args = ap.parse_args()
    W = args.work
    fig_dir = os.path.join(W, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    pt = pd.read_csv(os.path.join(W, "scores_by_plaintext.csv"))
    sc = pd.read_csv(os.path.join(W, "scores.csv"), keep_default_na=False)
    ci = pd.read_csv(os.path.join(W, "ciphers.csv"))
    sc["char_acc"] = sc["char_acc"].astype(float)
    sc["key_idx"] = pd.to_numeric(sc["key_idx"])
    full = sc[(sc["prefix"] == 0) & (sc["key_idx"] >= 0)].merge(ci[["cipher_id", "ciphertext"]], on="cipher_id")

    # ---- 1. plaintext embeddings and map -------------------------------------------------
    E = embed_cached(pt["text"].tolist(), os.path.join(W, "emb_plain.npy"), args)
    coords = run_pacmap(E)
    scatter_cat(coords, pt["group"].tolist(), "PaCMAP of plaintexts by group", f"{fig_dir}/map_plain_group.png")
    scatter_cont(coords, pt["char_acc"].values, "Plaintext map coloured by Gemma decode accuracy",
                 "mean char accuracy", f"{fig_dir}/map_plain_accuracy.png")

    # ---- 2. distance to reference (Codebusters) region, leave-one-out ----------------------
    is_ref = (pt["group"] == args.ref_group).values
    if is_ref.sum() < 2:
        raise SystemExit(f"reference group '{args.ref_group}' needs >= 2 items")
    ref_pos = np.where(is_ref)[0]
    S = E @ E[ref_pos].T
    for j, gi in enumerate(ref_pos):
        S[gi, j] = -np.inf  # exclude self
    k = min(args.k, len(ref_pos) - 1)
    pt["dist_ref"] = 1 - np.sort(S, axis=1)[:, -k:].mean(1)
    scatter_cont(coords, pt["dist_ref"].values, f"Distance to nearest {k} {args.ref_group} plaintexts",
                 "cosine distance", f"{fig_dir}/map_plain_distance.png")

    # ---- 3. per-group table --------------------------------------------------------------
    tab = pt.groupby("group").agg(n=("pid", "count"), char_acc=("char_acc", "mean"),
                                  char_acc_sd=("char_acc", "std"), word_acc=("word_acc", "mean"),
                                  exact=("exact", "mean"), dist_ref=("dist_ref", "mean"),
                                  n_chars=("n_chars", "mean")).round(3)
    if "snapback" in pt:
        tab["snapback"] = pt.groupby("group")["snapback"].mean().round(3)
    for extra in ("completion", "char_acc_strict", "tokens_per_char"):
        if extra in pt.columns:
            tab[extra] = pt.groupby("group")[extra].mean().round(3)
    intra = {g: mean_pairwise_cos(E[(pt["group"] == g).values]) for g in tab.index}
    tab["intra_cosine"] = pd.Series(intra).round(4)
    tab.to_csv(f"{W}/group_summary.csv")
    print(tab.to_string())

    fig, ax = plt.subplots(figsize=(10, 6))
    groups = list(tab.index)
    ax.boxplot([pt.loc[pt["group"] == g, "char_acc"].dropna() for g in groups])
    ax.set_xticklabels(groups)
    ax.set_ylabel("char accuracy (mean over keys)")
    ax.set_title("Decode accuracy by group")
    plt.xticks(rotation=30, ha="right")
    fig.savefig(f"{fig_dir}/accuracy_by_group.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- 4. accuracy vs distance -----------------------------------------------------------
    lines = []
    for outcome in [c for c in ("char_acc", "completion", "tokens_per_char") if c in pt.columns]:
        for name, mask in [("all items", np.ones(len(pt), bool)), ("excluding reference group", ~is_ref)]:
            mask = mask & pt[outcome].notna().values
            if mask.sum() < 3:
                lines.append(f"(skipped {outcome}, {name}: fewer than 3 items)")
                continue
            rho, p = spearmanr(pt.loc[mask, "dist_ref"], pt.loc[mask, outcome])
            lines.append(f"Spearman(dist_ref, {outcome}), {name}: rho={rho:.3f}, p={p:.3g}, n={mask.sum()}")
    try:
        import statsmodels.formula.api as smf
        d = full.merge(pt[["pid", "dist_ref"]], on="pid")
        d["len_z"] = (d["n_chars"] - d["n_chars"].mean()) / d["n_chars"].std()
        for name, dd in [("all items", d), ("excluding reference", d[d["group"] != args.ref_group])]:
            m = smf.mixedlm("char_acc ~ dist_ref + len_z", dd, groups=dd["pid"]).fit()
            lines.append(f"\nMixed model ({name}), random intercept per plaintext:\n{m.summary().tables[1]}")
    except Exception as e:  # noqa
        lines.append(f"(mixed model skipped: {e})")
    open(f"{W}/stats.txt", "w").write("\n".join(lines))
    print("\n".join(lines))

    # ---- 5. ciphertext and decoded embeddings (surface-feature check + gap score) -------------
    Ec = embed_cached(full["ciphertext"].tolist(), os.path.join(W, "emb_cipher.npy"), args)
    Ed = embed_cached(full["decoded"].tolist(), os.path.join(W, "emb_decoded.npy"), args)
    pid_to_row = {p: i for i, p in enumerate(pt["pid"])}
    Ep = E[[pid_to_row[p] for p in full["pid"]]]
    full["gap"] = 1 - (Ed * Ep).sum(1)
    full["len_bin"] = pd.qcut(full["n_chars"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop").astype(str)
    full["acc_bin"] = pd.cut(full["char_acc"], [-0.01, 0.25, 0.75, 1.0], labels=["fail", "partial", "solved"]).astype(str)
    full.drop(columns=["ciphertext"]).to_csv(f"{W}/full_runs_with_gap.csv", index=False)

    rows = []
    for view, Ev in [("plaintext", Ep), ("ciphertext", Ec), ("decoded", Ed)]:
        for lab in ["group", "len_bin", "acc_bin"]:
            s, db = separation(Ev, full[lab].values)
            rows.append(dict(view=view, label=lab, silhouette=round(s, 4), davies_bouldin=round(db, 4)))
    sep = pd.DataFrame(rows)
    sep.to_csv(f"{W}/label_separation.csv", index=False)
    print("\n" + sep.to_string(index=False))

    cc = run_pacmap(Ec)
    scatter_cat(cc, full["len_bin"].tolist(), "Ciphertext embeddings by length quartile", f"{fig_dir}/map_cipher_length.png")
    scatter_cat(cc, full["group"].tolist(), "Ciphertext embeddings by group", f"{fig_dir}/map_cipher_group.png")
    dc = run_pacmap(Ed)
    scatter_cat(dc, full["acc_bin"].tolist(), "Decoded-output embeddings by accuracy bin", f"{fig_dir}/map_decoded_accbin.png")

    # ---- 6. prefix curve ----------------------------------------------------------------------
    pre = sc[sc["prefix"] > 0].copy()
    if len(pre):
        pre["prefix"] = pre["prefix"].astype(int)
        curve = pre.groupby(["group", "prefix"])["char_acc"].mean().unstack(0).sort_index()
        full_mean = full.groupby("group")["char_acc"].mean()
        fig, ax = plt.subplots(figsize=(9, 6))
        for i, g in enumerate(curve.columns):
            ax.plot(curve.index, curve[g], marker="o", color=PALETTE[i % len(PALETTE)], label=g)
        ax.set_xlabel("ciphertext words shown")
        ax.set_ylabel("char accuracy on those words")
        ax.set_title("Accuracy vs. amount of ciphertext revealed")
        ax.legend()
        fig.savefig(f"{fig_dir}/prefix_curve.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        curve.to_csv(f"{W}/prefix_curve.csv")
        print("\nprefix curve (full-text mean per group for reference):")
        print(curve.round(3).to_string())
        print(full_mean.round(3).to_string())
    print(f"\nfigures in {fig_dir}/")


if __name__ == "__main__":
    main()