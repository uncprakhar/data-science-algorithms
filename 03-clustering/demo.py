"""Compare the five clustering algorithms on datasets with different shapes
and on two real datasets (Iris, Wine), then plot the 2-D results."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_wine, make_blobs, make_circles, make_moons

from clustering import compute_pca_projection, run_clustering_laboratory


def zscore(X):
    return (X - X.mean(axis=0)) / X.std(axis=0)


datasets = {
    # name: (X, y, K, dbscan eps, dbscan min_pts, birch threshold)
    "blobs": (*make_blobs(300, centers=3, cluster_std=1.0, random_state=4), 3, 0.9, 5, 0.9),
    "moons": (*make_moons(300, noise=0.06, random_state=0), 2, 0.2, 5, 0.2),
    "circles": (*make_circles(300, noise=0.05, factor=0.45, random_state=0), 2, 0.2, 5, 0.15),
    "iris": (zscore(load_iris().data), load_iris().target, 3, 0.6, 5, 0.8),
    "wine": (zscore(load_wine().data), load_wine().target, 3, 2.3, 5, 2.0),
}
algorithms = ["kmeans", "minibatch_kmeans", "agglomerative_average", "dbscan", "birch"]

results = {}
for name, (X, y, K, eps, min_pts, threshold) in datasets.items():
    results[name] = run_clustering_laboratory(X, y, K, eps, min_pts, threshold, seed=0)

print(f"{'dataset':<9}{'algorithm':<23}{'NMI':>6}{'Rand':>7}{'silhouette':>12}")
for name in datasets:
    for alg in algorithms:
        r = results[name][alg]
        print(f"{name:<9}{alg:<23}{r['nmi']:>6.3f}{r['rand_index']:>7.3f}{r['silhouette']:>12.3f}")
    print()

titles = {"kmeans": "K-means", "minibatch_kmeans": "Mini-batch K-means",
          "agglomerative_average": "Agglomerative (average)", "dbscan": "DBSCAN", "birch": "BIRCH"}
shown = ["blobs", "moons", "circles", "iris"]
fig, axes = plt.subplots(len(shown), len(algorithms), figsize=(17, 13))
for i, name in enumerate(shown):
    X = datasets[name][0]
    P = X if X.shape[1] == 2 else compute_pca_projection(X, 2)
    for j, alg in enumerate(algorithms):
        r = results[name][alg]
        ax = axes[i, j]
        ax.scatter(P[:, 0], P[:, 1], c=r["labels"], cmap="tab10", s=8, vmin=-1, vmax=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{titles[alg]}\nNMI {r['nmi']:.2f}", fontsize=9)
        if j == 0:
            ax.set_ylabel(name + (" (PCA)" if X.shape[1] > 2 else ""), fontsize=11)
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/clustering.png", dpi=110)
print("Saved figures/clustering.png")
