from pathlib import Path
from src.train import run_pipeline


def test_dimensionality_reduction_pipeline():
    project_root = Path(__file__).resolve().parent.parent
    results = run_pipeline(project_root)

    assert results["components_for_95pct_variance"] < results["original_dimensions"]
    svc_pca95 = [
        b for b in results["benchmark"]
        if b["classifier"] == "SVC_RBF" and "PCA 95%" in b["representation"]
    ][0]
    assert svc_pca95["accuracy"] >= 0.95

    for fname in [
        "metrics.json",
        "pca_reconstruction_curve.csv",
        "downstream_benchmark.csv",
        "pca_explained_variance_reconstruction.png",
        "pca_lda_tsne_2d_projections.png",
        "downstream_classifier_benchmark.png",
    ]:
        assert (project_root / "outputs" / fname).exists()
