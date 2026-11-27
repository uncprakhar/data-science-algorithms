"""Fit noisy samples of sin(2 pi x): choose the polynomial degree and the ridge
strength on a validation set, then plot the fits and a learning curve."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from regression import (design_matrix, learning_curve, mse, ols, predict,
                        projection_diagnostics, ridge, select_degree, select_ridge,
                        split_indices)

rng = np.random.default_rng(0)
n = 150
x = rng.uniform(0, 1, n)
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)
train, val, test = split_indices(n, 0.5, 0.25, seed=1)

degrees = tuple(range(1, 13))
best_degree, degree_scores = select_degree(x[train], y[train], x[val], y[val], degrees)
lambdas = (0.0, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
best_lam, lam_scores = select_ridge(x[train], y[train], x[val], y[val], 12, lambdas)

w_best = ols(design_matrix(x[train], best_degree), y[train])
w_ridge = ridge(design_matrix(x[train], 12), y[train], best_lam)
_, _, violation = projection_diagnostics(design_matrix(x[train], best_degree), y[train])

print("Validation MSE by degree:")
for d, s in zip(degrees, degree_scores):
    print(f"  degree {d:2d}: {s:.4f}")
print(f"Best degree: {best_degree}")
print(f"Best ridge lambda at degree 12: {best_lam:g}")
print(f"Test MSE, OLS degree {best_degree}: {mse(y[test], predict(design_matrix(x[test], best_degree), w_best)):.4f}")
print(f"Test MSE, ridge degree 12:  {mse(y[test], predict(design_matrix(x[test], 12), w_ridge)):.4f}")
print(f"Residual orthogonality check max|Phi^T e| = {violation:.2e}")

sizes = (8, 12, 16, 25, 40, 60, 80, 100)
pool = np.concatenate([train, test])
train_err, val_err = learning_curve(x[pool], y[pool], x[val], y[val], 4, sizes, seed=2)

grid = np.linspace(0, 1, 300)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

ax = axes[0]
ax.scatter(x[train], y[train], s=14, color="0.4", label="training data")
ax.plot(grid, np.sin(2 * np.pi * grid), "k--", lw=1, label="true function")
for d, colour in [(1, "#d62728"), (best_degree, "#2ca02c"), (12, "#1f77b4")]:
    w = ols(design_matrix(x[train], d), y[train])
    ax.plot(grid, predict(design_matrix(grid, d), w), color=colour, label=f"OLS degree {d}")
ax.plot(grid, predict(design_matrix(grid, 12), w_ridge), color="#9467bd", lw=2,
        label=f"ridge degree 12, lambda={best_lam:g}")
ax.set_ylim(-2, 2)
ax.set_title("Underfitting, good fit, overfitting")
ax.legend(fontsize=7)

ax = axes[1]
ax.semilogy(degrees, degree_scores, "o-")
ax.axvline(best_degree, color="0.6", ls=":")
ax.set_xlabel("polynomial degree")
ax.set_ylabel("validation MSE")
ax.set_title("Degree selection")

ax = axes[2]
ax.plot(sizes, train_err, "o-", label="training MSE")
ax.plot(sizes, val_err, "o-", label="validation MSE")
ax.set_xlabel("training set size")
ax.set_title("Learning curve (degree 4)")
ax.legend()

fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/regression.png", dpi=130)
print("Saved figures/regression.png")
