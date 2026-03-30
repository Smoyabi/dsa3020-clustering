"""
DSA 3020 — Assignment 3: Clustering
=====================================
Standalone script version of the Jupyter notebook.
Run this to reproduce all plots and print the summary.

Usage:
    python scripts/clustering_analysis.py
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage
import os

# ── Config ────────────────────────────────────────────────────────────────────
RANDOM_STATE = 42
OPTIMAL_K    = 4
PALETTE      = ['#E63946', '#457B9D', '#2A9D8F', '#E9C46A']
BG_COLOR     = '#F8F9FA'
GRID_COL     = '#DEE2E6'
OUTPUT_DIR   = 'assets'
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    'figure.facecolor' : BG_COLOR,
    'axes.facecolor'   : BG_COLOR,
    'axes.grid'        : True,
    'grid.color'       : GRID_COL,
    'axes.spines.top'  : False,
    'axes.spines.right': False,
})


def generate_data():
    X, _ = make_blobs(n_samples=300, centers=4,
                      cluster_std=0.85, random_state=RANDOM_STATE)
    return StandardScaler().fit_transform(X)


def elbow_and_silhouette(X_scaled):
    K_RANGE = range(1, 11)
    inertias, sil_scores = [], []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, labels) if k > 1 else np.nan)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Finding the Optimal Number of Clusters', fontsize=15, fontweight='bold')

    ax1.plot(list(K_RANGE), inertias, marker='o', color='#457B9D', linewidth=2.2,
             markersize=7, markerfacecolor='white', markeredgewidth=2)
    ax1.axvline(x=OPTIMAL_K, color='#E63946', linestyle='--', linewidth=1.6, label=f'Elbow @ k={OPTIMAL_K}')
    ax1.set_title('Elbow Method — Inertia', fontweight='bold')
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Inertia')
    ax1.set_xticks(list(K_RANGE))
    ax1.legend()

    ks = [k for k in K_RANGE if k > 1]
    sils = [s for s in sil_scores if not np.isnan(s)]
    best_k = ks[np.argmax(sils)]
    ax2.plot(ks, sils, marker='s', color='#2A9D8F', linewidth=2.2,
             markersize=7, markerfacecolor='white', markeredgewidth=2)
    ax2.axvline(x=best_k, color='#E63946', linestyle='--', linewidth=1.6, label=f'Peak @ k={best_k}')
    ax2.set_title('Silhouette Score', fontweight='bold')
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Silhouette Score')
    ax2.set_xticks(ks)
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'elbow_silhouette.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f'Saved: {path}')


def run_kmeans(X_scaled):
    km = KMeans(n_clusters=OPTIMAL_K, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_scaled)
    return labels, km.cluster_centers_


def plot_dendrogram(X_scaled):
    Z = linkage(X_scaled, method='ward')
    merges = sorted(Z[:, 2], reverse=True)
    cut = (merges[OPTIMAL_K - 2] + merges[OPTIMAL_K - 1]) / 2

    fig, ax = plt.subplots(figsize=(14, 6))
    dendrogram(Z, ax=ax, truncate_mode='lastp', p=20,
               leaf_rotation=45, leaf_font_size=9,
               above_threshold_color='#457B9D', color_threshold=0)
    ax.axhline(y=cut, color='#E63946', linestyle='--', linewidth=1.8,
               label=f'Cut → {OPTIMAL_K} clusters')
    ax.set_title('Hierarchical Clustering Dendrogram (Ward, truncated)', fontweight='bold')
    ax.set_xlabel('Sample (cluster size in brackets)')
    ax.set_ylabel('Merge Distance (Ward)')
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'dendrogram.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f'Saved: {path}')
    return Z


def run_agglomerative(X_scaled):
    agg = AgglomerativeClustering(n_clusters=OPTIMAL_K, linkage='ward')
    return agg.fit_predict(X_scaled)


def plot_comparison(X_scaled, km_labels, centroids, agg_labels):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    fig.suptitle(f'K-Means vs Hierarchical Clustering (k={OPTIMAL_K})',
                 fontsize=15, fontweight='bold')

    for ax, (labels, centers, title) in zip(axes, [
        (km_labels,  centroids, 'K-Means Clustering'),
        (agg_labels, None,      'Agglomerative (Hierarchical)'),
    ]):
        for i in range(OPTIMAL_K):
            mask = labels == i
            ax.scatter(X_scaled[mask, 0], X_scaled[mask, 1],
                       color=PALETTE[i], s=45, alpha=0.75,
                       edgecolors='white', linewidths=0.4,
                       label=f'Cluster {i+1} (n={mask.sum()})')
        if centers is not None:
            ax.scatter(centers[:, 0], centers[:, 1], marker='*', s=280,
                       c='black', zorder=5, edgecolors='white', linewidths=0.8,
                       label='Centroids')
        sil = silhouette_score(X_scaled, labels)
        ax.set_title(f'{title}\nSilhouette = {sil:.4f}', fontweight='bold')
        ax.set_xlabel('Feature 1 (scaled)')
        ax.legend(fontsize=8.5, framealpha=0.9)

    axes[0].set_ylabel('Feature 2 (scaled)')
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f'Saved: {path}')


def print_stats(X_scaled, km_labels, centroids, agg_labels):
    rows = []
    for i in range(OPTIMAL_K):
        mask = km_labels == i
        pts  = X_scaled[mask]
        avg  = np.mean(np.linalg.norm(pts - centroids[i], axis=1))
        rows.append({'Cluster': i+1, 'Size': int(mask.sum()),
                     '% Data': f'{mask.sum()/len(X_scaled)*100:.1f}%',
                     'Avg Dist to Centroid': round(float(avg), 4)})
    print('\n=== Cluster Statistics ===')
    print(pd.DataFrame(rows).set_index('Cluster').to_string())
    print(f'\nSilhouette (K-Means)       : {silhouette_score(X_scaled, km_labels):.4f}')
    print(f'Silhouette (Hierarchical)  : {silhouette_score(X_scaled, agg_labels):.4f}')


if __name__ == '__main__':
    print('── DSA 3020 Assignment 3: Clustering ──')
    X_scaled                 = generate_data()
    elbow_and_silhouette(X_scaled)
    km_labels, centroids     = run_kmeans(X_scaled)
    plot_dendrogram(X_scaled)
    agg_labels               = run_agglomerative(X_scaled)
    plot_comparison(X_scaled, km_labels, centroids, agg_labels)
    print_stats(X_scaled, km_labels, centroids, agg_labels)
    print('\n✅ All done. Check the assets/ folder for saved plots.')
