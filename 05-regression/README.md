# Regression

Polynomial regression in NumPy (`regression.py`):

- `design_matrix` - features 1, x, x², ..., x^d
- `ols` - least squares using `lstsq`, since inverting ΦᵀΦ is unstable for high degrees
- `projection_diagnostics` - fitted values, residuals, and max |Φᵀe|, which should be ~0
- `ridge` - ridge regression, intercept not penalised
- `split_indices`, `standardize` - train/val/test split, z-scoring
- `select_degree`, `select_ridge`, `learning_curve` - model selection on a validation set

`python demo.py` fits 150 noisy samples of sin(2πx):

```
Best degree: 5
Best ridge lambda at degree 12: 0.0001
Test MSE, OLS degree 5: 0.0756
Test MSE, ridge degree 12:  0.0730
Residual orthogonality check max|Phi^T e| = 2.85e-13
```

Degree 12 on its own overfits, but with a small ridge penalty it does about as
well as degree 5 on the test set.

![regression demo](figures/regression.png)
