# data-science-algorithms

Code from the Data Science course (COL2010) at IIT Delhi, cleaned up so each
part runs on its own with public or generated data.

The ML parts (clustering, classification, regression) are written in NumPy
without using scikit-learn's models. The tests compare them against
scikit-learn and SciPy to check they give the same answers.

- `01-sql-logistics` - 34 SQL queries on a logistics database (joins,
  subqueries, window functions, recursive CTEs for paths, cycles and the org
  chart)
- `02-data-cleaning` - cleaning a messy 3-table customer dataset: profiling,
  standardising, finding duplicate customers, imputation, outliers, train/test
  feature matrices
- `03-clustering` - k-means (k-means++ init), mini-batch k-means,
  agglomerative clustering, DBSCAN, BIRCH, PCA, and silhouette / NMI / Rand index
- `04-classification` - k-NN, naive Bayes, logistic regression (gradient
  descent and Newton's method), softmax, decision tree, random forest with
  out-of-bag accuracy
- `05-regression` - least squares, ridge, choosing degree and lambda on a
  validation set, learning curves

![clustering comparison](03-clustering/figures/clustering.png)

## Running

```
pip install -r requirements.txt
cd 03-clustering
python demo.py
```

Every folder has a `demo.py`. To run the tests (20 of them), from the top folder:

```
python -m pytest tests
```

Some things the tests check: silhouette, NMI, Rand index, the RBF kernel,
Gaussian naive Bayes, ridge, k-means and agglomerative clustering all match
scikit-learn / SciPy, and the Newton's method logistic regression gets the same
weights as scikit-learn's `LogisticRegression` (to 1e-4). The SQL answers are
cross-checked with pandas.

Needs Python 3.10+, NumPy, pandas, SciPy, scikit-learn, rapidfuzz and matplotlib.
