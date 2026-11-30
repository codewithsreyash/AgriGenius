"""
AgriGenius - Clustering Module (modules/clustering.py)
======================================================
Implements unsupervised clustering techniques:
1. K-Means (Centroid-based) with Elbow Analysis & Silhouette Score
2. Hierarchical Agglomerative Clustering (Linkage-based)
3. DBSCAN (Density-based)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score


def run_kmeans(X: np.ndarray, n_clusters: int = 6, random_state: int = 42) -> Tuple[np.ndarray, float, float]:
    """Fits K-Means and returns (labels, inertia, silhouette_score)."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = km.fit_predict(X)
    inertia = float(km.inertia_)
    sil = float(silhouette_score(X, labels)) if n_clusters > 1 and len(set(labels)) > 1 else 0.0
    return labels, inertia, sil


def compute_elbow_curve(X: np.ndarray, k_range: range = range(2, 11), random_state: int = 42) -> Dict[int, float]:
    """Computes inertia across different k values for elbow curve."""
    inertias = {}
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=5)
        km.fit(X)
        inertias[k] = float(km.inertia_)
    return inertias


def run_hierarchical(X: np.ndarray, n_clusters: int = 5) -> np.ndarray:
    """Fits Agglomerative Hierarchical Clustering using Ward linkage."""
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
    return agg.fit_predict(X)


def run_dbscan(X: np.ndarray, eps: float = 2.5, min_samples: int = 5) -> Tuple[np.ndarray, int, int]:
    """Fits DBSCAN and returns (labels, num_clusters, num_noise_points)."""
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int(np.sum(labels == -1))
    return labels, n_clusters, n_noise
