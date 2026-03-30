# 🔵 DSA 3020 — Assignment 3: Clustering

> **Course:** DSA 3020 · Principles of Machine Learning · Spring 2026  
> **Topic:** K-Means Clustering & Hierarchical Clustering on Synthetic Data

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Key Results](#key-results)
- [Methods](#methods)
- [Bonus Additions](#bonus-additions)
- [Setup & Usage](#setup--usage)
- [Written Summary](#written-summary)

---

## Overview

This project applies two fundamental **unsupervised learning** algorithms to a synthetic dataset generated with `sklearn.datasets.make_blobs` (300 samples, 4 true cluster centres).

| Algorithm | Library | Key Hyperparameter |
|-----------|---------|-------------------|
| **K-Means** | `sklearn.cluster.KMeans` | `k = 4` (chosen via Elbow + Silhouette) |
| **Agglomerative (Hierarchical)** | `sklearn.cluster.AgglomerativeClustering` | `linkage = 'ward'` |

Both methods achieve a **Silhouette Score of 0.8283** — indicating very well-separated, compact clusters.

---

## Project Structure

```
dsa3020-clustering/
│
├── notebooks/
│   └── DSA_Assignment3_Clustering.ipynb   # Full analysis with markdown explanations
│
├── scripts/
│   └── clustering_analysis.py             # Standalone Python script (reproduces all plots)
│
├── assets/
│   ├── elbow_silhouette.png               # Elbow curve + Silhouette Score plot
│   ├── dendrogram.png                     # Hierarchical dendrogram with cut-line
│   └── comparison.png                     # Side-by-side K-Means vs Hierarchical
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Key Results

### 1 · Elbow Method & Silhouette Score
Both metrics independently confirm **k = 4** as the optimal number of clusters.

![Elbow & Silhouette](assets/elbow_silhouette.png)

> The elbow appears at k = 4 where inertia's rate of decrease sharply levels off.  
> The Silhouette Score peaks at k = 4, providing independent confirmation.

---

### 2 · Dendrogram (Ward Linkage)
The red dashed cut-line is placed automatically at the largest gap between merge distances, yielding exactly 4 clusters.

![Dendrogram](assets/dendrogram.png)

---

### 3 · K-Means vs Hierarchical — Side-by-Side
Both algorithms produce identical cluster assignments on this dataset (Silhouette = **0.8283** each).

![Comparison](assets/comparison.png)

| Metric | K-Means | Hierarchical |
|--------|---------|--------------|
| Silhouette Score | **0.8283** | **0.8283** |
| Requires k upfront? | ✅ Yes | ❌ No |
| Can re-cut without retraining? | ❌ No | ✅ Yes |
| Scalability (large n) | ✅ Fast | ⚠️ Slower |

---

## Methods

### K-Means
1. Initialise `k` centroids randomly (`n_init=10` for stability)
2. Assign each point to its nearest centroid
3. Recompute centroids as the mean of assigned points
4. Repeat until convergence (minimising **inertia** = within-cluster SSE)

### Agglomerative Hierarchical Clustering
1. Start: each point is its own cluster
2. Iteratively merge the two closest clusters (**Ward linkage** — minimises within-cluster variance)
3. Record every merge in a **dendrogram**
4. Cut the tree at the desired level to obtain `k` clusters

---

## Bonus Additions

Beyond the base assignment requirements, this notebook includes:

- 📈 **Silhouette Score** alongside the Elbow plot — a more rigorous metric that balances cohesion and separation, avoiding the subjectivity of reading an elbow
- 🔪 **Automatic cut-line** on the dendrogram, computed from actual merge distances (not hardcoded)
- 📊 **Cluster statistics table** — size, percentage of data, and average distance from centroid per cluster
- 🎨 **Consistent, publication-quality style** — shared colour palette and formatting across all plots

---

## Setup & Usage

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/dsa3020-clustering.git
cd dsa3020-clustering
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4a. Run the Jupyter Notebook
```bash
jupyter notebook notebooks/DSA_Assignment3_Clustering.ipynb
```

### 4b. Or run the standalone script
```bash
python scripts/clustering_analysis.py
# → Saves all plots to assets/
```

---

## Written Summary

### Why is the Elbow Method Necessary?

K-Means requires the number of clusters *k* to be specified before training — a parameter the algorithm cannot infer on its own. The **Elbow Method** addresses this by training K-Means for a range of *k* values and recording the **inertia** (within-cluster sum of squared distances) at each step. Inertia always decreases as *k* increases, but the rate of decrease sharply slows at the "true" number of clusters, forming an elbow shape on the plot. The *k* at that inflection point is the most parsimonious choice — adding more clusters beyond it yields diminishing returns. However, relying solely on inertia can be ambiguous, so pairing it with the **Silhouette Score** — which measures how well-separated clusters are — provides a more robust, data-driven decision. In this experiment, both metrics independently confirmed **k = 4** as optimal.

### How Does the Dendrogram Help Choose Clusters for Hierarchical Clustering?

Unlike K-Means, Hierarchical Clustering does not require *k* upfront; it builds a **dendrogram** that records every merge step, with the height of each merge reflecting the distance between the two joined clusters. To choose *k*, a horizontal **cut line** is drawn across the dendrogram at the level where the vertical gaps between successive merges are largest — indicating that the next merge would combine genuinely dissimilar groups. The number of vertical lines the cut crosses equals the number of clusters. Because Hierarchical Clustering retains the full merge history, it can be re-cut at any level without retraining — a significant advantage over K-Means.

*~195 words*

---

## Dependencies

| Package | Version |
|---------|---------|
| `numpy` | ≥ 1.24 |
| `pandas` | ≥ 2.0 |
| `matplotlib` | ≥ 3.7 |
| `seaborn` | ≥ 0.12 |
| `scikit-learn` | ≥ 1.3 |
| `scipy` | ≥ 1.11 |
| `jupyter` | ≥ 1.0 |

---

*DSA 3020 · Spring 2026*
