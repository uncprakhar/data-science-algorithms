"""Classification algorithms from scratch.

Evaluation metrics, k-nearest neighbours, Gaussian and Bernoulli naive Bayes,
logistic regression (gradient descent and Newton's method), softmax
regression, the SVM objective and RBF kernel, Gini decision trees, and a
random forest with out-of-bag scoring built on the same tree code.

Only NumPy is used.
"""
from __future__ import annotations

import numpy as np

VARIANCE_FLOOR = 1e-9
PROB_CLIP = 1e-12
GAIN_TOL = 1e-12


# ---------------------------------------------------------------------------
# Metrics and preprocessing
# ---------------------------------------------------------------------------
def confusion_matrix(y_true, y_pred, classes) -> np.ndarray:
    """Rows = actual class, columns = predicted class, in the order of `classes`."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.array([[np.sum((y_true == a) & (y_pred == p)) for p in classes]
                     for a in classes], dtype=int)


def _safe_ratio(num, den) -> float:
    return float(num / den) if den else 0.0


def binary_metrics(y_true, y_pred) -> dict[str, float]:
    """Accuracy, precision, recall and F1 with label 1 as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, [0, 1]).ravel()
    return {
        "accuracy": _safe_ratio(tp + tn, tp + tn + fp + fn),
        "precision": _safe_ratio(tp, tp + fp),
        "recall": _safe_ratio(tp, tp + fn),
        "f1": _safe_ratio(2 * tp, 2 * tp + fp + fn),
    }


def standardize_train_apply(X_train, X_other):
    """Fit mean and standard deviation on the training rows only, then apply
    them to both sets (prevents test-set leakage). Constant features get scale 1."""
    X_train = np.asarray(X_train, float)
    X_other = np.asarray(X_other, float)
    mean = X_train.mean(axis=0)
    scale = X_train.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    return (X_train - mean) / scale, (X_other - mean) / scale, mean, scale


# ---------------------------------------------------------------------------
# k-nearest neighbours
# ---------------------------------------------------------------------------
def knn_posterior(x, X_train, y_train, K, classes) -> np.ndarray:
    """Fraction of the K nearest training points in each class
    (ties in distance go to the lower training index)."""
    distances = np.sum((np.asarray(X_train, float) - np.asarray(x, float)) ** 2, axis=1)
    nearest = np.argsort(distances, kind="stable")[:K]
    neighbour_labels = np.asarray(y_train)[nearest]
    return np.array([np.mean(neighbour_labels == c) for c in classes])


def bayes_and_one_nn_error(p) -> tuple[np.ndarray, np.ndarray]:
    """Pointwise Bayes error min(p, 1 - p) and the asymptotic 1-NN error
    2p(1 - p), which is at most twice the Bayes error."""
    p = np.asarray(p, float)
    return np.minimum(p, 1 - p), 2 * p * (1 - p)


def knn_model_selection(X_train, y_train, X_validation, y_validation, k_values):
    """Validation accuracy for each K; returns the first K with the best accuracy."""
    y_train, y_validation = np.asarray(y_train), np.asarray(y_validation)
    classes = np.unique(y_train)
    accuracies = []
    for K in k_values:
        posteriors = np.array([knn_posterior(x, X_train, y_train, int(K), classes)
                               for x in X_validation])
        predictions = classes[posteriors.argmax(axis=1)]
        accuracies.append(float(np.mean(predictions == y_validation)))
    accuracies = np.asarray(accuracies)
    return int(k_values[int(np.argmax(accuracies))]), accuracies


# ---------------------------------------------------------------------------
# Naive Bayes
# ---------------------------------------------------------------------------
def gaussian_log_likelihood(x, mean, var) -> float:
    """Sum of independent per-feature Gaussian log densities."""
    x, mean = np.asarray(x, float), np.asarray(mean, float)
    var = np.maximum(np.asarray(var, float), VARIANCE_FLOOR)
    return float(np.sum(-0.5 * np.log(2 * np.pi * var) - 0.5 * (x - mean) ** 2 / var))


def gaussian_nb_parameters(X, y) -> dict[str, np.ndarray]:
    """Class priors, per-class feature means and (floored) variances."""
    X, y = np.asarray(X, float), np.asarray(y)
    classes = np.unique(y)
    return {
        "classes": classes,
        "prior": np.array([np.mean(y == c) for c in classes]),
        "mean": np.array([X[y == c].mean(axis=0) for c in classes]),
        "var": np.maximum(np.array([X[y == c].var(axis=0) for c in classes]), VARIANCE_FLOOR),
    }


def bernoulli_nb_parameters(X, y, alpha=1.0) -> dict[str, np.ndarray]:
    """Class priors and Laplace-smoothed P(feature = 1 | class)."""
    X, y = np.asarray(X), np.asarray(y)
    classes = np.unique(y)
    prob = np.array([(X[y == c].sum(axis=0) + alpha) / (np.sum(y == c) + 2 * alpha)
                     for c in classes])
    return {"classes": classes, "prior": np.array([np.mean(y == c) for c in classes]),
            "prob": prob}


def naive_bayes_predict(X_train, y_train, X_query, kind="gaussian", alpha=1.0):
    """Gaussian or Bernoulli naive Bayes. Returns (predictions, posteriors, classes).
    All scores are kept in log space and normalised with the log-sum-exp trick."""
    X_query = np.asarray(X_query, float)
    if kind == "gaussian":
        params = gaussian_nb_parameters(X_train, y_train)
        log_scores = np.array([
            [np.log(params["prior"][k]) + gaussian_log_likelihood(x, params["mean"][k],
                                                                  params["var"][k])
             for k in range(len(params["classes"]))]
            for x in X_query])
    elif kind == "bernoulli":
        params = bernoulli_nb_parameters(X_train, y_train, alpha)
        prob = np.clip(params["prob"], PROB_CLIP, 1 - PROB_CLIP)
        log_scores = (X_query @ np.log(prob).T + (1 - X_query) @ np.log(1 - prob).T
                      + np.log(params["prior"]))
    else:
        raise ValueError("kind must be 'gaussian' or 'bernoulli'")

    classes = params["classes"]
    shifted = np.exp(log_scores - log_scores.max(axis=1, keepdims=True))
    posteriors = shifted / shifted.sum(axis=1, keepdims=True)
    return classes[log_scores.argmax(axis=1)], posteriors, classes


# ---------------------------------------------------------------------------
# Logistic and softmax regression
# ---------------------------------------------------------------------------
def stable_sigmoid(z) -> np.ndarray:
    """Sigmoid that never exponentiates a large positive number."""
    z = np.asarray(z, float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + e), e / (1 + e))


def binary_cross_entropy(y, p) -> float:
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), PROB_CLIP, 1 - PROB_CLIP)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _penalty_matrix(d: int) -> np.ndarray:
    """Identity with a zero in the corner, so the intercept is not regularised."""
    D = np.eye(d)
    D[0, 0] = 0.0
    return D


def logistic_gradient(X, y, w, l2=0.0) -> np.ndarray:
    """Gradient of mean cross-entropy + (l2 / 2) ||w[1:]||^2."""
    X, y, w = np.asarray(X, float), np.asarray(y, float), np.asarray(w, float)
    p = stable_sigmoid(X @ w)
    return X.T @ (p - y) / len(y) + l2 * (_penalty_matrix(len(w)) @ w)


def logistic_hessian(X, w, l2=0.0) -> np.ndarray:
    """H = X^T diag(p(1 - p)) X / N + l2 D, without forming the N x N diagonal."""
    X, w = np.asarray(X, float), np.asarray(w, float)
    p = stable_sigmoid(X @ w)
    return (X * (p * (1 - p))[:, None]).T @ X / len(X) + l2 * _penalty_matrix(len(w))


def _logistic_objective(X, y, w, l2=0.0) -> float:
    z = X @ w
    return float(np.mean(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(w[1:] ** 2))


def logistic_gradient_descent(X, y, learning_rate=0.1, max_steps=500, tol=1e-6):
    """Batch gradient descent on mean binary cross-entropy.
    Returns (weights, loss after every step)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    w = np.zeros(X.shape[1])
    history = [_logistic_objective(X, y, w)]
    for _ in range(max_steps):
        gradient = logistic_gradient(X, y, w)
        if np.linalg.norm(gradient) <= tol:
            break
        w = w - learning_rate * gradient
        history.append(_logistic_objective(X, y, w))
    return w, np.asarray(history)


def logistic_newton(X, y, l2=0.1, max_steps=50, tol=1e-6):
    """L2-regularised logistic regression by Newton's method (IRLS) with a
    backtracking line search so every step decreases the objective."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    w = np.zeros(X.shape[1])
    history = [_logistic_objective(X, y, w, l2)]
    for _ in range(max_steps):
        gradient = logistic_gradient(X, y, w, l2)
        if np.linalg.norm(gradient) <= tol:
            break
        step = np.linalg.solve(logistic_hessian(X, w, l2), gradient)
        t = 1.0
        while (_logistic_objective(X, y, w - t * step, l2)
               > history[-1] - 1e-4 * t * gradient @ step) and t > 1e-8:
            t /= 2          # Armijo backtracking
        w = w - t * step
        history.append(_logistic_objective(X, y, w, l2))
    return w, np.asarray(history)


def softmax_loss_probabilities(X, W, t) -> tuple[float, np.ndarray]:
    """Mean multiclass cross-entropy and softmax probabilities.
    Scores are shifted by the row maximum before exponentiating."""
    scores = np.asarray(X, float) @ np.asarray(W, float)
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    row_sums = exp_scores.sum(axis=1)
    t = np.asarray(t)
    loss = np.mean(np.log(row_sums) - shifted[np.arange(len(t)), t])
    return float(loss), exp_scores / row_sums[:, None]


def select_f1_threshold(y_validation, p_validation, thresholds):
    """F1 for each decision threshold (predict 1 when p >= t); return the best."""
    p_validation = np.asarray(p_validation, float)
    f1 = np.array([binary_metrics(y_validation, (p_validation >= t).astype(int))["f1"]
                   for t in thresholds])
    return float(thresholds[int(np.argmax(f1))]), f1


# ---------------------------------------------------------------------------
# Support vector machines
# ---------------------------------------------------------------------------
def svm_primal_objective(X, y_pm1, w, b, C) -> tuple[float, float]:
    """Total hinge loss and the soft-margin objective ||w||^2 / 2 + C * hinge."""
    margins = np.asarray(y_pm1, float) * (np.asarray(X, float) @ w + b)
    hinge = float(np.sum(np.maximum(0.0, 1.0 - margins)))
    return hinge, float(0.5 * w @ w + C * hinge)


def rbf_kernel(X, Z, gamma) -> np.ndarray:
    """K[i, j] = exp(-gamma ||X[i] - Z[j]||^2), using ||x-z||^2 = ||x||^2 + ||z||^2 - 2 x.z."""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    sq = (X ** 2).sum(axis=1)[:, None] + (Z ** 2).sum(axis=1)[None, :] - 2 * X @ Z.T
    return np.exp(-gamma * np.maximum(sq, 0.0))


# ---------------------------------------------------------------------------
# Decision trees and random forests
# ---------------------------------------------------------------------------
def node_impurities(class_counts) -> tuple[float, float]:
    """(Gini impurity, base-2 entropy) of a node from its class counts."""
    counts = np.asarray(class_counts, float)
    if counts.sum() == 0:
        return 0.0, 0.0
    p = counts[counts > 0] / counts.sum()
    return float(1 - np.sum(p ** 2)), float(-np.sum(p * np.log2(p)))


def _gini(labels, classes) -> float:
    return node_impurities([np.sum(labels == c) for c in classes])[0]


def best_gini_split(X, y, features=None) -> tuple[int | None, float | None, float]:
    """Best split x_j <= threshold by Gini gain. Thresholds are midpoints of
    consecutive distinct values. `features` restricts the search (used by the
    random forest). Returns (feature, threshold, gain) or (None, None, 0.0)."""
    X, y = np.asarray(X, float), np.asarray(y)
    classes = np.unique(y)
    parent = _gini(y, classes)
    best, best_gain = (None, None, 0.0), 0.0
    if parent == 0:
        return best

    for j in (range(X.shape[1]) if features is None else features):
        values = np.unique(X[:, j])
        for low, high in zip(values[:-1], values[1:]):
            threshold = float(low + (high - low) / 2)
            left = X[:, j] <= threshold
            weighted = (left.sum() * _gini(y[left], classes)
                        + (~left).sum() * _gini(y[~left], classes)) / len(y)
            gain = parent - weighted
            if gain > best_gain + GAIN_TOL:
                best_gain = float(gain)
                best = (int(j), threshold, best_gain)
    return best


def _grow_tree(X, y, depth, max_depth, min_samples_split, max_features=None, rng=None):
    labels, counts = np.unique(y, return_counts=True)
    node = {"prediction": labels[np.argmax(counts)].item()}
    if ((max_depth is not None and depth >= max_depth)
            or len(y) < min_samples_split or len(labels) == 1):
        return node

    features = None
    if max_features is not None and max_features < X.shape[1]:
        features = rng.choice(X.shape[1], size=max_features, replace=False)
    feature, threshold, _ = best_gini_split(X, y, features)
    if feature is None:
        return node

    left = X[:, feature] <= threshold
    node.update(feature=feature, threshold=threshold,
                left=_grow_tree(X[left], y[left], depth + 1, max_depth,
                                min_samples_split, max_features, rng),
                right=_grow_tree(X[~left], y[~left], depth + 1, max_depth,
                                 min_samples_split, max_features, rng))
    return node


def _tree_predict(tree, X) -> np.ndarray:
    out = []
    for x in X:
        node = tree
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        out.append(node["prediction"])
    return np.asarray(out)


def decision_tree_train_predict(X_train, y_train, X_query, max_depth=4, min_samples_split=2):
    """Greedy Gini tree stored as nested dicts. Returns (tree, predictions)."""
    tree = _grow_tree(np.asarray(X_train, float), np.asarray(y_train), 0,
                      max_depth, min_samples_split)
    return tree, _tree_predict(tree, np.asarray(X_query, float))


def bootstrap_oob(n_samples, seed=42) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap sample (with replacement) and the sorted out-of-bag indices."""
    sample = np.random.default_rng(seed).integers(0, n_samples, n_samples)
    return sample, np.setdiff1d(np.arange(n_samples), sample)


def majority_vote(predictions, classes) -> np.ndarray:
    """Most common label in each column; ties go to the smallest label."""
    predictions = np.asarray(predictions)
    classes = np.sort(np.asarray(classes))
    votes = np.array([(predictions == c).sum(axis=0) for c in classes])
    return classes[votes.argmax(axis=0)]


def forest_oob(X, y, X_query, n_estimators=30, max_depth=None, max_features=None,
               seed=42) -> dict[str, object]:
    """Random forest: bootstrap samples + random feature subsets at every split,
    majority voting, and an out-of-bag accuracy estimate (each training row is
    scored only by the trees that did not see it)."""
    X, y = np.asarray(X, float), np.asarray(y)
    X_query = np.asarray(X_query, float)
    n, d = X.shape
    classes = np.unique(y)
    if max_features is None:
        max_features = max(1, int(np.sqrt(d)))

    rng = np.random.default_rng(seed)
    query_votes = []
    oob_votes = np.zeros((n, len(classes)), dtype=int)

    for _ in range(n_estimators):
        sample, oob = bootstrap_oob(n, int(rng.integers(2 ** 31 - 1)))
        tree_rng = np.random.default_rng(int(rng.integers(2 ** 31 - 1)))
        tree = _grow_tree(X[sample], y[sample], 0, max_depth, 2, max_features, tree_rng)
        query_votes.append(_tree_predict(tree, X_query))
        if len(oob):
            oob_pred = _tree_predict(tree, X[oob])
            for k, c in enumerate(classes):
                oob_votes[oob, k] += oob_pred == c

    oob_counts = oob_votes.sum(axis=1)
    covered = oob_counts > 0
    oob_predictions = np.full(n, -1)
    oob_predictions[covered] = classes[oob_votes[covered].argmax(axis=1)]
    oob_accuracy = (float(np.mean(oob_predictions[covered] == y[covered]))
                    if covered.any() else float("nan"))

    return {
        "predictions": majority_vote(np.array(query_votes), classes),
        "oob_predictions": oob_predictions,
        "oob_counts": oob_counts,
        "oob_accuracy": oob_accuracy,
        "oob_coverage": float(covered.mean()),
    }
