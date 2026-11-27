"""Clustering algorithms from scratch.

K-means (with k-means++ seeding), mini-batch K-means, agglomerative clustering
(single / complete / average linkage via Lance-Williams updates), DBSCAN, a
simplified BIRCH, PCA, and the evaluation metrics used to compare them
(silhouette, purity, normalised mutual information, Rand index).

Only NumPy is used.
"""
from __future__ import annotations

from collections import deque

import numpy as np


def _pairwise_sq_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared Euclidean distance between every row of A and every row of B."""
    return ((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=-1)


# ---------------------------------------------------------------------------
# K-means building blocks
# ---------------------------------------------------------------------------
def calculate_squared_euclidean_distance(x_q: np.ndarray, x_r: np.ndarray) -> float:
    return float(np.sum((np.asarray(x_q, float) - np.asarray(x_r, float)) ** 2))


def build_assignment_indicator_matrix(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    """One-hot matrix R with R[i, k] = 1 when centroid k is nearest to point i."""
    nearest = _pairwise_sq_dist(X, C).argmin(axis=1)
    R = np.zeros((len(X), len(C)), dtype=int)
    R[np.arange(len(X)), nearest] = 1
    return R


def update_cluster_centroids(X: np.ndarray, assignments: np.ndarray, K: int) -> np.ndarray:
    """Mean of each cluster. Accepts labels or a one-hot matrix; an empty
    cluster falls back to the global mean."""
    assignments = np.asarray(assignments)
    labels = assignments.argmax(axis=1) if assignments.ndim == 2 else assignments.astype(int)
    global_mean = X.mean(axis=0)
    return np.array([X[labels == k].mean(axis=0) if np.any(labels == k) else global_mean
                     for k in range(K)])


def compute_kmeans_distortion(X: np.ndarray, C: np.ndarray, labels: np.ndarray) -> float:
    """Sum of squared distances from each point to its assigned centroid."""
    return float(np.sum((X - C[np.asarray(labels, int)]) ** 2))


def initialize_kmeans_plus_plus(X: np.ndarray, K: int, seed: int = 42) -> np.ndarray:
    """k-means++: each new centre is sampled with probability proportional
    to its squared distance from the nearest centre chosen so far."""
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(X)))]
    while len(chosen) < K:
        d2 = _pairwise_sq_dist(X, X[chosen]).min(axis=1)
        if d2.sum() <= 0:   # all remaining points coincide with a centre
            remaining = np.setdiff1d(np.arange(len(X)), chosen)
            chosen.append(int(rng.choice(remaining)))
        else:
            chosen.append(int(rng.choice(len(X), p=d2 / d2.sum())))
    return X[chosen].astype(float).copy()


def mini_batch_centroid_update(X: np.ndarray, C: np.ndarray, batch_indices: np.ndarray,
                               counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Online update: each batch point pulls its nearest centre towards it
    with step size 1 / (number of points that centre has absorbed)."""
    C = C.astype(float).copy()
    counts = counts.astype(int).copy()
    for i in np.asarray(batch_indices, int):
        k = int(np.argmin(np.sum((C - X[i]) ** 2, axis=1)))
        counts[k] += 1
        C[k] += (X[i] - C[k]) / counts[k]
    return C, counts


# ---------------------------------------------------------------------------
# Hierarchical clustering building blocks
# ---------------------------------------------------------------------------
def _cluster_distances(X, labels, a, b) -> np.ndarray:
    A, B = X[labels == a], X[labels == b]
    return np.sqrt(_pairwise_sq_dist(A, B))


def compute_single_linkage_distance(X, labels, a, b) -> float:
    return float(_cluster_distances(X, labels, a, b).min())


def compute_complete_linkage_distance(X, labels, a, b) -> float:
    return float(_cluster_distances(X, labels, a, b).max())


def compute_average_linkage_distance(X, labels, a, b) -> float:
    return float(_cluster_distances(X, labels, a, b).mean())


def lance_williams_update(d_ac: float, d_bc: float, d_ab: float,
                          n_a: int, n_b: int, n_c: int, linkage: str) -> float:
    """Distance from the merged cluster (A u B) to cluster C, computed only
    from the old distances. Ward uses squared dissimilarities."""
    if linkage == "single":
        return float(min(d_ac, d_bc))
    if linkage == "complete":
        return float(max(d_ac, d_bc))
    if linkage == "average":
        return float((n_a * d_ac + n_b * d_bc) / (n_a + n_b))
    if linkage == "ward":
        return float(((n_a + n_c) * d_ac + (n_b + n_c) * d_bc - n_c * d_ab) / (n_a + n_b + n_c))
    raise ValueError("linkage must be single, complete, average or ward")


def count_clusters_at_dendrogram_cut(merge_distances: np.ndarray, cut_height: float) -> int:
    """Clusters left after performing every merge at height <= cut."""
    merge_distances = np.asarray(merge_distances)
    return int(len(merge_distances) + 1 - np.sum(merge_distances <= cut_height))


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------
def compute_mean_silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette (b - a) / max(a, b). Singletons score 0; every label,
    including DBSCAN's -1, is treated as an ordinary cluster."""
    X = np.asarray(X, float)
    labels = np.asarray(labels)
    unique = np.unique(labels)
    if len(unique) < 2:
        return 0.0

    D = np.sqrt(_pairwise_sq_dist(X, X))
    scores = np.zeros(len(X))
    for i in range(len(X)):
        same = labels == labels[i]
        if same.sum() == 1:
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, labels == c].mean() for c in unique if c != labels[i])
        if max(a, b) > 0:
            scores[i] = (b - a) / max(a, b)
    return float(scores.mean())


def compute_cluster_purity(contingency: np.ndarray) -> float:
    """Rows = predicted clusters, columns = true classes."""
    c = np.asarray(contingency, float)
    return float(c.max(axis=1).sum() / c.sum()) if c.sum() else 0.0


def compute_normalized_mutual_information(contingency: np.ndarray) -> float:
    """NMI = I(U; V) / sqrt(H(U) H(V)) from a contingency table."""
    c = np.asarray(contingency, float)
    n = c.sum()
    if n == 0:
        return 0.0
    p = c / n
    row, col = p.sum(axis=1), p.sum(axis=0)

    def entropy(q):
        q = q[q > 0]
        return float(-np.sum(q * np.log(q)))

    h_row, h_col = entropy(row), entropy(col)
    if h_row == 0 and h_col == 0:
        return 1.0          # both partitions are a single cluster
    if h_row == 0 or h_col == 0:
        return 0.0
    nz = p > 0
    mutual_info = float(np.sum(p[nz] * np.log(p[nz] / np.outer(row, col)[nz])))
    return float(np.clip(mutual_info / np.sqrt(h_row * h_col), 0.0, 1.0))


def compute_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Fraction of point pairs on which the two labellings agree."""
    y = np.asarray(labels_true)
    z = np.asarray(labels_pred)
    if len(y) < 2:
        return 1.0
    upper = np.triu_indices(len(y), k=1)
    same_y = (y[:, None] == y[None, :])[upper]
    same_z = (z[:, None] == z[None, :])[upper]
    return float(np.mean(same_y == same_z))


def contingency_table(labels_true: np.ndarray, labels_pred: np.ndarray) -> np.ndarray:
    """Counts of (true class, predicted cluster) pairs."""
    classes, clusters = np.unique(labels_true), np.unique(labels_pred)
    return np.array([[np.sum((labels_true == a) & (labels_pred == b)) for b in clusters]
                     for a in classes])


# ---------------------------------------------------------------------------
# DBSCAN, PCA and BIRCH building blocks
# ---------------------------------------------------------------------------
def classify_dbscan_points(X: np.ndarray, eps: float, min_pts: int) -> np.ndarray:
    """2 = core, 1 = border, 0 = noise (a point counts as its own neighbour)."""
    neighbours = _pairwise_sq_dist(X, X) <= eps ** 2
    core = neighbours.sum(axis=1) >= min_pts
    border = ~core & neighbours[:, core].any(axis=1)
    return np.where(core, 2, np.where(border, 1, 0))


def compute_pca_projection(X: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Project centred data onto its top principal directions (via SVD)."""
    X = np.asarray(X, float)
    if not 1 <= n_components <= min(X.shape):
        raise ValueError("n_components must be between 1 and min(N, D)")
    centred = X - X.mean(axis=0)
    _, _, Vt = np.linalg.svd(centred, full_matrices=False)
    return centred @ Vt[:n_components].T


def compute_birch_cf_statistics(X: np.ndarray) -> tuple:
    """Clustering feature (N, LS, SS) plus the centroid and RMS radius."""
    X = np.asarray(X, float)
    N = len(X)
    LS = X.sum(axis=0)
    SS = float(np.sum(X ** 2))
    centroid = LS / N
    radius = float(np.sqrt(np.mean(np.sum((X - centroid) ** 2, axis=1))))
    return N, LS, SS, centroid, radius


def _cf_radius(N: int, LS: np.ndarray, SS: float) -> float:
    centroid = LS / N
    return float(np.sqrt(max(SS / N - centroid @ centroid, 0.0)))


# ---------------------------------------------------------------------------
# Complete algorithms
# ---------------------------------------------------------------------------
def custom_kmeans_clustering(X: np.ndarray, K: int, max_iters: int = 100,
                             seed: int = 42, init: str = "kmeans++", n_init: int = 1) -> tuple:
    """Lloyd's algorithm. Returns (labels, centroids, distortion per iteration).
    With n_init > 1 it restarts from different seeds and keeps the run with
    the lowest final distortion (K-means only finds a local minimum)."""
    if n_init > 1:
        runs = [custom_kmeans_clustering(X, K, max_iters, seed + r, init) for r in range(n_init)]
        return min(runs, key=lambda run: run[2][-1])

    if init == "kmeans++":
        C = initialize_kmeans_plus_plus(X, K, seed)
    elif init == "random":
        rng = np.random.default_rng(seed)
        C = X[rng.choice(len(X), K, replace=False)].astype(float)
    else:
        raise ValueError("init must be 'kmeans++' or 'random'")

    history = []
    labels = _pairwise_sq_dist(X, C).argmin(axis=1)
    for _ in range(max_iters):
        C = update_cluster_centroids(X, labels, K)
        new_labels = _pairwise_sq_dist(X, C).argmin(axis=1)
        history.append(compute_kmeans_distortion(X, C, new_labels))
        if np.array_equal(new_labels, labels) and len(history) > 1:
            break       # assignments stopped changing
        labels = new_labels
    return labels, C, np.asarray(history)


def custom_minibatch_kmeans(X: np.ndarray, K: int, batch_size: int,
                            max_iters: int = 200, seed: int = 42) -> tuple:
    """Mini-batch K-means. Returns (labels, centroids, distortion history, counts)."""
    rng = np.random.default_rng(seed)
    C = initialize_kmeans_plus_plus(X, K, seed)
    counts = np.zeros(K, dtype=int)
    history = []
    for _ in range(max_iters):
        batch = rng.choice(len(X), size=min(batch_size, len(X)), replace=False)
        C, counts = mini_batch_centroid_update(X, C, batch, counts)
        labels = _pairwise_sq_dist(X, C).argmin(axis=1)
        history.append(compute_kmeans_distortion(X, C, labels))
    labels = _pairwise_sq_dist(X, C).argmin(axis=1)
    return labels, C, np.asarray(history), counts


def custom_agglomerative_clustering(X: np.ndarray, K: int, linkage: str = "average") -> tuple:
    """Bottom-up merging until K clusters remain.

    Returns (labels, merge history) where each history row is
    (cluster a, cluster b, merge distance, size of the new cluster).
    New clusters get ids N, N+1, ... as in SciPy's linkage format.
    """
    if linkage not in {"single", "complete", "average"}:
        raise ValueError("linkage must be single, complete or average")
    n = len(X)
    if not 1 <= K <= n:
        raise ValueError("K must be between 1 and N")

    base = np.sqrt(_pairwise_sq_dist(X, X))
    dist = {(i, j): float(base[i, j]) for i in range(n) for j in range(i + 1, n)}
    members = {i: [i] for i in range(n)}
    history = []
    next_id = n

    def get(a, b):
        return dist[(a, b) if a < b else (b, a)]

    while len(members) > K:
        active = set(members)
        d_ab, a, b = min((d, i, j) for (i, j), d in dist.items() if i in active and j in active)
        n_a, n_b = len(members[a]), len(members[b])
        merged = members.pop(a) + members.pop(b)
        for c in members:
            dist[(c, next_id)] = lance_williams_update(get(a, c), get(b, c), d_ab,
                                                       n_a, n_b, len(members[c]), linkage)
        members[next_id] = merged
        history.append((a, b, d_ab, len(merged)))
        next_id += 1

    labels = np.empty(n, dtype=int)
    for label, points in enumerate(members.values()):
        labels[points] = label
    return labels, (np.asarray(history, float) if history else np.empty((0, 4)))


def custom_dbscan(X: np.ndarray, eps: float, min_pts: int) -> np.ndarray:
    """Density-based clustering by breadth-first expansion from core points.
    Noise points keep the label -1."""
    n = len(X)
    D = _pairwise_sq_dist(X, X)
    neighbours = [np.flatnonzero(D[i] <= eps ** 2) for i in range(n)]
    labels = np.full(n, -1)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        if len(neighbours[i]) < min_pts:
            continue                        # not a core point (may become border later)
        labels[i] = cluster_id
        queue = deque(neighbours[i].tolist())
        seen = set(queue)
        while queue:
            j = queue.popleft()
            if not visited[j]:
                visited[j] = True
                if len(neighbours[j]) >= min_pts:   # core point: keep expanding
                    for k in neighbours[j]:
                        if k not in seen:
                            seen.add(k)
                            queue.append(k)
            if labels[j] == -1:
                labels[j] = cluster_id
        cluster_id += 1
    return labels


def custom_birch_clustering(X: np.ndarray, K: int, threshold: float, seed: int = 42) -> tuple:
    """Simplified BIRCH: one pass absorbs each point into the nearest leaf
    clustering feature if its radius stays <= threshold, then K-means groups
    the leaf centroids into K clusters.

    Returns (labels, leaf counts, leaf centroids, leaf radii).
    """
    X = np.asarray(X, float)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2-D array")
    if K < 1 or threshold < 0:
        raise ValueError("K must be positive and threshold non-negative")

    leaves = [[1, X[0].copy(), float(X[0] @ X[0])]]       # [N, LS, SS]
    for x in X[1:]:
        centroids = np.array([LS / N for N, LS, _ in leaves])
        j = int(np.argmin(np.sum((centroids - x) ** 2, axis=1)))
        N, LS, SS = leaves[j]
        candidate = [N + 1, LS + x, SS + float(x @ x)]
        if _cf_radius(*candidate) <= threshold:
            leaves[j] = candidate
        else:
            leaves.append([1, x.copy(), float(x @ x)])

    counts = np.array([N for N, _, _ in leaves])
    centroids = np.array([LS / N for N, LS, _ in leaves])
    radii = np.array([_cf_radius(*leaf) for leaf in leaves])

    leaf_labels, _, _ = custom_kmeans_clustering(centroids, min(K, len(leaves)), seed=seed)
    nearest_leaf = _pairwise_sq_dist(X, centroids).argmin(axis=1)
    return leaf_labels[nearest_leaf], counts, centroids, radii


def run_clustering_laboratory(X: np.ndarray, labels_true: np.ndarray, K: int,
                              dbscan_eps: float, dbscan_min_pts: int,
                              birch_threshold: float = 0.75, seed: int = 42,
                              n_init: int = 10) -> dict:
    """Run all five algorithms on one dataset and score each one."""
    labels_true = np.asarray(labels_true)

    def scores(labels):
        return {
            "silhouette": compute_mean_silhouette_score(X, labels),
            "nmi": compute_normalized_mutual_information(contingency_table(labels_true, labels)),
            "rand_index": compute_rand_index(labels_true, labels),
        }

    results = {}

    labels, C, history = custom_kmeans_clustering(X, K, seed=seed, n_init=n_init)
    results["kmeans"] = {"labels": labels, **scores(labels),
                         "distortion": float(history[-1]), "centroids": C}

    labels, C, history, counts = custom_minibatch_kmeans(X, K, batch_size=min(40, len(X)),
                                                         seed=seed + 1)
    results["minibatch_kmeans"] = {"labels": labels, **scores(labels),
                                   "distortion": float(history[-1]), "centroids": C,
                                   "counts": counts}

    labels, merges = custom_agglomerative_clustering(X, K, linkage="average")
    results["agglomerative_average"] = {"labels": labels, **scores(labels),
                                        "merge_history": merges}

    labels = custom_dbscan(X, dbscan_eps, dbscan_min_pts)
    results["dbscan"] = {"labels": labels, **scores(labels),
                         "noise_count": int(np.sum(labels == -1))}

    labels, counts, centroids, radii = custom_birch_clustering(X, K, birch_threshold,
                                                               seed=seed + 2)
    results["birch"] = {"labels": labels, **scores(labels), "cf_counts": counts,
                        "cf_centroids": centroids, "cf_radii": radii,
                        "leaf_cf_count": int(len(counts))}
    return results
