# Dimensionality Reduction Academic Project

> **Data Science Masterclass — Project 14**

Systematic academic evaluation of linear and nonlinear dimensionality reduction methods — **PCA** (explained variance & reconstruction MSE), **TruncatedSVD**, **Linear Discriminant Analysis (LDA)**, and **t-SNE** — benchmarked on the 64-dimensional Handwritten Digits dataset with downstream classification accuracy & fit-time comparisons.

## Dataset Overview
- **File:** `data/digits_high_dimensional.csv` (1,797 samples × 64 pixel features + `digit` label 0–9)
- **95% Variance PCA Threshold:** **40 components** (`62.5%` of original 64 dimensions)

## Verified Downstream Classifier Benchmark

| Representation | Dimensions | Classifier | Test Accuracy | Macro F1 | Fit Time (ms) |
|---|---:|---|---:|---:|---:|
| Original (64D) | 64 | LogisticRegression | 0.9778 | 0.9776 | 78.44 |
| Original (64D) | 64 | SVC (RBF) | 0.9800 | 0.9799 | 94.82 |
| **PCA 95% Var (40D)** | **40** | **SVC (RBF)** | **0.9822** | **0.9821** | 152.16 |
| PCA 95% Var (40D) | 40 | LogisticRegression | 0.9600 | 0.9599 | 83.32 |
| PCA (20D) | 20 | SVC (RBF) | 0.9778 | 0.9777 | 99.27 |
| TruncatedSVD (20D) | 20 | SVC (RBF) | 0.9778 | 0.9777 | 56.15 |
| **LDA Supervised (9D)** | **9** | **SVC (RBF)** | **0.9667** | **0.9663** | **36.97** |

PCA at 95% retained variance improved RBF-SVM accuracy (`0.9822` vs `0.9800`) while removing 24 noisy pixel dimensions, and supervised 9D LDA achieved `96.67%` accuracy in just `36.97 ms`.

## Visualizations

![PCA Explained Variance and Reconstruction Error](outputs/pca_explained_variance_reconstruction.png)
![PCA, LDA, and t-SNE 2D Projections](outputs/pca_lda_tsne_2d_projections.png)
![Downstream Classifier Benchmark](outputs/downstream_classifier_benchmark.png)

## Project Structure

```text
├── data/digits_high_dimensional.csv
├── notebooks/dimensionality_reduction_academic_project.ipynb
├── outputs/
│   ├── metrics.json
│   ├── pca_reconstruction_curve.csv
│   ├── downstream_benchmark.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
