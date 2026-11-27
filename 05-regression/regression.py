"""Polynomial regression from scratch.

Ordinary least squares, ridge regression, the geometry of the least-squares
residual, train/validation/test splitting, feature standardisation, and model
selection (polynomial degree, ridge strength, learning curves).

Only NumPy is used.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def design_matrix(x: np.ndarray, degree: int) -> np.ndarray:
    """Polynomial features [1, x, x^2, ..., x^degree] for a 1-D input."""
    x = np.asarray(x, dtype=float).reshape(-1)
    Phi = np.ones((len(x), degree + 1))
    for j in range(1, degree + 1):
        Phi[:, j] = Phi[:, j - 1] * x          # build each power from the previous one
    return Phi


def predict(Phi: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.asarray(Phi) @ np.asarray(w)


def mse(y: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((np.asarray(y) - np.asarray(y_pred)) ** 2))


def ols(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least-squares weights. lstsq is used instead of inverting Phi^T Phi,
    which is badly conditioned for high-degree polynomials."""
    return np.linalg.lstsq(np.asarray(Phi, float), np.asarray(y, float), rcond=None)[0]


def projection_diagnostics(Phi: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Fitted values, residuals, and how far the residual is from being
    orthogonal to every feature column (max |Phi^T e|, ideally ~0)."""
    w = ols(Phi, y)
    y_hat = predict(Phi, w)
    residual = np.asarray(y) - y_hat
    violation = float(np.max(np.abs(np.asarray(Phi).T @ residual)))
    return y_hat, residual, violation


def ridge(Phi: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Ridge weights (Phi^T Phi + lam R) w = Phi^T y, with the intercept left
    unpenalised (R = identity with R[0, 0] = 0)."""
    Phi = np.asarray(Phi, float)
    y = np.asarray(y, float)
    R = np.eye(Phi.shape[1])
    R[0, 0] = 0.0
    return np.linalg.lstsq(Phi.T @ Phi + lam * R, Phi.T @ y, rcond=None)[0]


def split_indices(n: int, train_fraction: float, val_fraction: float,
                  seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random train / validation / test index split."""
    order = np.random.default_rng(seed).permutation(n)
    n_train = int(n * train_fraction)
    n_val = int(n * val_fraction)
    return order[:n_train], order[n_train:n_train + n_val], order[n_train + n_val:]


def standardize(Phi: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score every feature column except the leading intercept column."""
    out = np.array(Phi, dtype=float)
    mean = out[:, 1:].mean(axis=0)
    std = out[:, 1:].std(axis=0)
    out[:, 1:] = (out[:, 1:] - mean) / (std + eps)
    return out


# ---------------------------------------------------------------------------
# Model selection
# ---------------------------------------------------------------------------
def select_degree(x_train, y_train, x_val, y_val, degrees) -> tuple[int, np.ndarray]:
    """Fit OLS for each degree; return the degree with the lowest validation MSE."""
    scores = []
    for d in degrees:
        w = ols(design_matrix(x_train, d), y_train)
        scores.append(mse(y_val, predict(design_matrix(x_val, d), w)))
    scores = np.asarray(scores)
    return int(degrees[int(np.argmin(scores))]), scores


def select_ridge(x_train, y_train, x_val, y_val, degree, lambdas) -> tuple[float, np.ndarray]:
    """Fit ridge for each lambda at a fixed degree; return the best lambda."""
    Phi_train = design_matrix(x_train, degree)
    Phi_val = design_matrix(x_val, degree)
    scores = np.array([mse(y_val, predict(Phi_val, ridge(Phi_train, y_train, lam)))
                       for lam in lambdas])
    return float(lambdas[int(np.argmin(scores))]), scores


def learning_curve(x_train, y_train, x_val, y_val, degree, sizes,
                   seed) -> tuple[np.ndarray, np.ndarray]:
    """Training and validation MSE as the training set grows (nested random subsets)."""
    x_train = np.asarray(x_train)
    y_train = np.asarray(y_train)
    order = np.random.default_rng(seed).permutation(len(x_train))
    Phi_val = design_matrix(x_val, degree)

    train_err, val_err = [], []
    for size in sizes:
        subset = order[:int(size)]
        Phi = design_matrix(x_train[subset], degree)
        w = ols(Phi, y_train[subset])
        train_err.append(mse(y_train[subset], predict(Phi, w)))
        val_err.append(mse(y_val, predict(Phi_val, w)))
    return np.asarray(train_err), np.asarray(val_err)
