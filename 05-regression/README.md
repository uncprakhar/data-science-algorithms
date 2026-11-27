# Polynomial Regression and Model Selection

Least-squares and ridge regression from scratch in NumPy, with the model-selection
tools needed to choose model complexity honestly.

```bash
python demo.py
```

![Regression demo](figures/regression.png)

## What is implemented (`regression.py`)

| Function | Idea |
|---|---|
| `design_matrix` | Polynomial features `[1, x, x², …, x^d]` |
| `ols` | Least squares via `lstsq` (stable even when `ΦᵀΦ` is ill-conditioned) |
| `projection_diagnostics` | Fitted values, residuals, and a check that the residual is orthogonal to every feature (`max |Φᵀe| ≈ 0`) |
| `ridge` | `(ΦᵀΦ + λR) w = Φᵀy`, intercept not penalised |
| `split_indices` | Random train / validation / test split |
| `standardize` | Z-score all features except the intercept |
| `select_degree`, `select_ridge` | Pick the degree or λ with the lowest validation error |
| `learning_curve` | Training and validation error as the training set grows |

## Demo results

150 noisy samples of `sin(2πx)`; the degree is chosen on the validation set
and reported on the untouched test set.

```
Best degree: 5
Best ridge lambda at degree 12: 0.0001
Test MSE, OLS degree 5: 0.0756
Test MSE, ridge degree 12:  0.0730
Residual orthogonality check max|Phi^T e| = 2.85e-13
```

A degree-12 polynomial overfits on its own, but with a small ridge penalty it
generalises as well as the best low-degree fit. The learning curve shows
training and validation error converging as data grows.
