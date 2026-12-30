"""Dimensionality Reduction Academic Project: PCA, TruncatedSVD, LDA, and t-SNE."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sns.set_theme(style="whitegrid", palette="deep")


def run_pipeline(project_dir: Path | None = None) -> dict[str, Any]:
    root = project_dir or Path(__file__).resolve().parent.parent
    df = pd.read_csv(root / "data" / "digits_high_dimensional.csv")
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    X = df.drop(columns=["digit"]).to_numpy()
    y = df["digit"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    # 1. PCA Variance Spectrum & Reconstruction Error Curve
    pca_full = PCA(random_state=42).fit(X_tr_s)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    recon_rows = []
    for k in [2, 5, 10, 15, 20, 30, n_comp_95, 50]:
        p = PCA(n_components=k, random_state=42).fit(X_tr_s)
        X_proj = p.transform(X_te_s)
        X_rec = p.inverse_transform(X_proj)
        recon_rows.append(
            {
                "n_components": int(k),
                "explained_variance_pct": round(float(p.explained_variance_ratio_.sum() * 100), 2),
                "test_reconstruction_mse": round(float(mean_squared_error(X_te_s, X_rec)), 4),
            }
        )
    recon_df = pd.DataFrame(recon_rows).drop_duplicates(subset=["n_components"]).sort_values("n_components")
    recon_df.to_csv(out_dir / "pca_reconstruction_curve.csv", index=False)

    # 2. Downstream Classifier Benchmark Across Projections
    projections = {
        "Original (64D)": (X_tr_s, X_te_s, 64),
        f"PCA 95% Var ({n_comp_95}D)": (
            PCA(n_components=n_comp_95, random_state=42).fit(X_tr_s).transform(X_tr_s),
            PCA(n_components=n_comp_95, random_state=42).fit(X_tr_s).transform(X_te_s),
            n_comp_95,
        ),
        "PCA (20D)": (
            PCA(n_components=20, random_state=42).fit(X_tr_s).transform(X_tr_s),
            PCA(n_components=20, random_state=42).fit(X_tr_s).transform(X_te_s),
            20,
        ),
        "TruncatedSVD (20D)": (
            TruncatedSVD(n_components=20, random_state=42).fit(X_tr_s).transform(X_tr_s),
            TruncatedSVD(n_components=20, random_state=42).fit(X_tr_s).transform(X_te_s),
            20,
        ),
    }
    lda = LinearDiscriminantAnalysis(n_components=9).fit(X_tr_s, y_train)
    projections["LDA Supervised (9D)"] = (lda.transform(X_tr_s), lda.transform(X_te_s), 9)

    bench_rows = []
    for proj_name, (Z_tr, Z_te, dims) in projections.items():
        for clf_name, clf in [
            ("LogisticRegression", LogisticRegression(max_iter=1000, random_state=42)),
            ("SVC_RBF", SVC(C=2.0, random_state=42)),
        ]:
            t0 = time.perf_counter()
            clf.fit(Z_tr, y_train)
            fit_ms = (time.perf_counter() - t0) * 1000.0
            pred = clf.predict(Z_te)
            bench_rows.append(
                {
                    "representation": proj_name,
                    "dimensions": int(dims),
                    "classifier": clf_name,
                    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
                    "macro_f1": round(float(f1_score(y_test, pred, average="macro")), 4),
                    "fit_time_ms": round(float(fit_ms), 2),
                }
            )
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(out_dir / "downstream_benchmark.csv", index=False)

    # 3. 2D Visualizations: PCA vs LDA vs t-SNE
    pca_2d = PCA(n_components=2, random_state=42).fit_transform(X_tr_s)
    lda_2d = LinearDiscriminantAnalysis(n_components=2).fit_transform(X_tr_s, y_train)
    tsne_2d = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42).fit_transform(X_tr_s)

    # Plot 1: Explained Variance & Reconstruction MSE
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(np.arange(1, len(cum_var) + 1), cum_var * 100, linewidth=2.2, color="#1f77b4")
    axes[0].axhline(95.0, color="red", linestyle="--", label="95% Variance Threshold")
    axes[0].axvline(n_comp_95, color="#2ca02c", linestyle="--", label=f"k = {n_comp_95} components")
    axes[0].set_title("PCA Cumulative Explained Variance Spectrum")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Explained Variance (%)")
    axes[0].legend()

    axes[1].plot(recon_df["n_components"], recon_df["test_reconstruction_mse"], marker="o", linewidth=2, color="#ff7f0e")
    axes[1].set_title("Test Reconstruction MSE vs. PCA Components")
    axes[1].set_xlabel("Number of PCA Components")
    axes[1].set_ylabel("Mean Squared Reconstruction Error")
    fig.tight_layout()
    fig.savefig(out_dir / "pca_explained_variance_reconstruction.png", dpi=150)
    plt.close(fig)

    # Plot 2: 2D Projections (PCA, LDA, t-SNE)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, emb, title in [
        (axes[0], pca_2d, "PCA (2D Linear Unsupervised)"),
        (axes[1], lda_2d, "LDA (2D Linear Supervised)"),
        (axes[2], tsne_2d, "t-SNE (2D Nonlinear Manifold)"),
    ]:
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=y_train, cmap="tab10", s=14, alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
    fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.8, label="Digit Class (0–9)")
    fig.savefig(out_dir / "pca_lda_tsne_2d_projections.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Downstream Classification Accuracy
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=bench_df, x="representation", y="accuracy", hue="classifier", palette="Set2", ax=ax)
    ax.set_title("Downstream Digit Classification Accuracy Across Dimensionality Reduction Methods")
    ax.set_ylim(0.82, 1.0)
    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(out_dir / "downstream_classifier_benchmark.png", dpi=150)
    plt.close(fig)

    results = {
        "dataset_shape": list(df.shape),
        "original_dimensions": int(X.shape[1]),
        "components_for_95pct_variance": n_comp_95,
        "compression_ratio_95pct": round(float(n_comp_95 / X.shape[1]), 3),
        "benchmark": bench_df.to_dict(orient="records"),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Pipeline complete. Benchmark:")
    print(bench_df.to_string(index=False))
    return results


if __name__ == "__main__":
    run_pipeline()
