# Clustering from Scratch

Five clustering algorithms and the metrics to compare them, implemented in
NumPy and tested against scikit-learn and SciPy.

```bash
python demo.py
```

![Clustering comparison](figures/clustering.png)

## What is implemented (`clustering.py`)

**Algorithms**
- **K-means** with k-means++ seeding, convergence check and multiple restarts (`n_init`)
- **Mini-batch K-means** with per-centre learning rates `1 / count`
- **Agglomerative clustering** (single, complete, average linkage) using
  **Lance-Williams** updates, so merged-cluster distances are never recomputed from points
- **DBSCAN** with core / border / noise classification and breadth-first cluster expansion
- **BIRCH** (simplified): one pass builds clustering features `(N, LS, SS)` under a
  radius threshold, then K-means groups the leaf centroids

**Evaluation and utilities:** silhouette score, purity, normalised mutual
information, Rand index, contingency tables, PCA via SVD, dendrogram cuts.

`run_clustering_laboratory` runs all five algorithms on a dataset and scores each.

## Demo results (NMI against the true labels)

| Dataset | K-means | Mini-batch | Agglomerative | DBSCAN | BIRCH |
|---|---|---|---|---|---|
| blobs | 0.90 | 0.90 | 0.89 | 0.75 | 0.91 |
| two moons | 0.18 | 0.17 | 0.47 | **1.00** | 0.10 |
| circles | 0.00 | 0.00 | 0.01 | **1.00** | 0.00 |
| Iris | 0.66 | 0.67 | **0.73** | 0.54 | 0.69 |
| Wine | 0.88 | **0.89** | 0.03 | 0.48 | 0.68 |

Centroid methods assume roughly round clusters, so they fail on moons and
circles, where density-based DBSCAN is perfect. On Wine, average linkage
merges almost everything into one cluster: a reminder that no single method
wins everywhere.
