# Clustering

`clustering.py` has:

- k-means with k-means++ init, stops when assignments stop changing, optional restarts (`n_init`)
- mini-batch k-means
- agglomerative clustering (single / complete / average) using Lance-Williams updates
- DBSCAN (core / border / noise, then BFS from core points)
- a simplified BIRCH: one pass to build (N, LS, SS) leaf entries, then k-means on the leaf centroids
- silhouette, purity, NMI, Rand index, PCA via SVD

`run_clustering_laboratory` runs all five on one dataset and scores them.

`python demo.py` output (NMI against the true labels):

```
dataset   kmeans  minibatch  agglom  dbscan  birch
blobs     0.90    0.90       0.89    0.75    0.91
moons     0.18    0.17       0.47    1.00    0.10
circles   0.00    0.00       0.01    1.00    0.00
iris      0.66    0.67       0.73    0.54    0.69
wine      0.88    0.89       0.03    0.48    0.68
```

k-means style methods expect roundish clusters, so they fail on moons and
circles, where DBSCAN gets them exactly. Average linkage does badly on Wine
because it puts almost everything in one cluster.

![clustering](figures/clustering.png)
