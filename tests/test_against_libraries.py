"""Check the from-scratch implementations against scikit-learn / SciPy / NumPy."""
import numpy as np
import pytest
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.datasets import load_breast_cancer, load_iris, make_blobs
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (normalized_mutual_info_score, rand_score, silhouette_score)
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
from sklearn.naive_bayes import GaussianNB

import classification as cls
import clustering as clu
import regression as reg

rng = np.random.default_rng(0)
X_blobs, y_blobs = make_blobs(150, centers=3, random_state=2)


# ---------------------------------------------------------------- clustering
def test_silhouette_matches_sklearn():
    labels = rng.integers(0, 3, len(X_blobs))
    assert clu.compute_mean_silhouette_score(X_blobs, labels) == pytest.approx(
        silhouette_score(X_blobs, labels))


def test_nmi_and_rand_match_sklearn():
    pred = np.roll(y_blobs, 7)
    table = clu.contingency_table(y_blobs, pred)
    assert clu.compute_normalized_mutual_information(table) == pytest.approx(
        normalized_mutual_info_score(y_blobs, pred, average_method="geometric"))
    assert clu.compute_rand_index(y_blobs, pred) == pytest.approx(rand_score(y_blobs, pred))


@pytest.mark.parametrize("method", ["single", "complete", "average"])
def test_agglomerative_matches_scipy(method):
    X = X_blobs[:40]
    ours, _ = clu.custom_agglomerative_clustering(X, 3, method)
    theirs = fcluster(linkage(X, method), 3, criterion="maxclust")
    assert normalized_mutual_info_score(ours, theirs) == pytest.approx(1.0)


def test_kmeans_matches_sklearn():
    labels, _, history = clu.custom_kmeans_clustering(X_blobs, 3, seed=0, n_init=5)
    sk = KMeans(3, n_init=10, random_state=0).fit(X_blobs)
    assert history[-1] == pytest.approx(sk.inertia_)
    assert normalized_mutual_info_score(sk.labels_, labels) == pytest.approx(1.0)
    assert np.all(np.diff(history) <= 1e-9)          # distortion never increases


def test_pca_variance_ordering():
    Z = clu.compute_pca_projection(load_iris().data, 2)
    assert Z[:, 0].var() >= Z[:, 1].var()
    assert abs(np.corrcoef(Z.T)[0, 1]) < 1e-8        # components are uncorrelated


# ------------------------------------------------------------ classification
def test_rbf_kernel_matches_sklearn():
    A, B = rng.normal(size=(6, 4)), rng.normal(size=(5, 4))
    assert np.allclose(cls.rbf_kernel(A, B, 0.3), sk_rbf(A, B, gamma=0.3))


def test_gaussian_nb_matches_sklearn():
    X, y = load_iris(return_X_y=True)
    _, post, _ = cls.naive_bayes_predict(X, y, X)
    sk = GaussianNB(var_smoothing=0).fit(X, y)
    assert np.allclose(post, sk.predict_proba(X), atol=1e-6)


def test_newton_matches_sklearn_logistic_regression():
    X, y = load_breast_cancer(return_X_y=True)
    X = (X - X.mean(0)) / X.std(0)
    l2 = 0.05
    w, _ = cls.logistic_newton(np.c_[np.ones(len(X)), X], y, l2=l2)
    # sklearn minimises sum(loss) + ||w||^2 / (2C); ours is mean(loss) + l2 ||w||^2 / 2
    sk = LogisticRegression(C=1 / (l2 * len(y)), tol=1e-10, max_iter=10_000).fit(X, y)
    assert np.allclose(w[1:], sk.coef_[0], atol=1e-4)
    assert w[0] == pytest.approx(sk.intercept_[0], abs=1e-4)


def test_softmax_probabilities_sum_to_one():
    _, P = cls.softmax_loss_probabilities(rng.normal(size=(10, 3)) * 50,
                                          rng.normal(size=(3, 4)), rng.integers(0, 4, 10))
    assert np.allclose(P.sum(axis=1), 1)


def test_decision_tree_fits_training_data():
    X, y = load_iris(return_X_y=True)
    _, pred = cls.decision_tree_train_predict(X, y, X, max_depth=None)
    assert np.mean(pred == y) == 1.0


# ---------------------------------------------------------------- regression
def test_ridge_matches_sklearn():
    x = rng.uniform(-1, 1, 50)
    y = np.sin(3 * x) + rng.normal(0, 0.1, 50)
    Phi = reg.design_matrix(x, 6)
    w = reg.ridge(Phi, y, 0.5)
    sk = Ridge(alpha=0.5).fit(Phi[:, 1:], y)      # sklearn also leaves the intercept unpenalised
    assert np.allclose(w[1:], sk.coef_, atol=1e-8)
    assert w[0] == pytest.approx(sk.intercept_)


def test_ols_residual_is_orthogonal_to_features():
    Phi = reg.design_matrix(rng.uniform(-1, 1, 40), 3)
    _, _, violation = reg.projection_diagnostics(Phi, rng.normal(size=40))
    assert violation < 1e-9
