# Data Science Algorithms

Core data-science methods implemented by hand in Python: SQL analytics, data
cleaning and entity resolution, clustering, classification and regression.
The machine-learning algorithms are written from scratch in NumPy (no
scikit-learn models), and each one is checked against scikit-learn or SciPy in
the test suite.

Developed from coursework in Data Science (COL2010) at IIT Delhi, then turned
into standalone modules that run end to end on public or generated data.

| Module | What it covers | Main techniques |
|---|---|---|
| [01-sql-logistics](01-sql-logistics) | 34 analytical queries on a logistics network database | joins, correlated subqueries, set operations, window functions, recursive CTEs for graph paths, cycles and org hierarchies |
| [02-data-cleaning](02-data-cleaning) | End-to-end cleaning of a messy 3-table customer database | profiling, standardisation, blocking, fuzzy matching (Jaro-Winkler, Levenshtein), union-find entity resolution, imputation (KNN, iterative), outliers (MAD, IQR, robust Mahalanobis, LOF), leakage-free feature matrices |
| [03-clustering](03-clustering) | Five clustering algorithms + evaluation | K-means++, mini-batch K-means, agglomerative (Lance-Williams), DBSCAN, BIRCH, PCA, silhouette, NMI, Rand index |
| [04-classification](04-classification) | Classifiers and their building blocks | k-NN, Gaussian/Bernoulli naive Bayes, logistic regression (gradient descent and Newton's method), softmax, SVM objective, RBF kernel, Gini decision tree, random forest with out-of-bag scoring |
| [05-regression](05-regression) | Polynomial regression and model selection | least squares, ridge, train/validation/test split, degree and lambda selection, learning curves |

![Clustering comparison](03-clustering/figures/clustering.png)

## Quick start

```bash
git clone https://github.com/uncprakhar/data-science-algorithms.git
cd data-science-algorithms
pip install -r requirements.txt

cd 03-clustering && python demo.py      # every module has a demo.py
cd .. && python -m pytest tests         # 20 tests against scikit-learn / SciPy / pandas
```

## Highlights

- **Correctness is tested, not assumed.** Silhouette, NMI, Rand index, the RBF
  kernel, Gaussian naive Bayes, ridge, K-means and agglomerative clustering
  are checked against scikit-learn and SciPy. Newton's method for logistic
  regression reaches the same weights as scikit-learn's solver to 1e-4.
- **Numerically careful.** Stable sigmoid and log-sum-exp softmax, `lstsq`
  instead of matrix inversion, variance floors in naive Bayes, and
  backtracking line search in Newton's method.
- **Recursive SQL.** Simple-path enumeration, shortest paths, cycle detection,
  reachability with a blocked node, and bill-of-materials explosion are all
  written as recursive common table expressions in plain SQLite.
- **No data leakage.** Imputation medians, scalers and one-hot vocabularies are
  learned on training rows only.

## Repository layout

```
data-science-algorithms/
├── 01-sql-logistics/     logistics_queries.py, seed_database.py, demo.py
├── 02-data-cleaning/     cleaning.py, messy_data.py, demo.py
├── 03-clustering/        clustering.py, demo.py
├── 04-classification/    classification.py, demo.py
├── 05-regression/        regression.py, demo.py
└── tests/                checks against scikit-learn, SciPy and pandas
```

Python 3.10+. Dependencies: NumPy, pandas, SciPy, scikit-learn (datasets,
tests and the data-cleaning toolbox), rapidfuzz and Matplotlib.
