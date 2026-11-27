# Classification from Scratch

Classifiers and their building blocks in NumPy, evaluated on the Breast Cancer
Wisconsin dataset (569 patients, 30 features).

```bash
python demo.py
```

![Classification demo](figures/classification.png)

## What is implemented (`classification.py`)

| Area | Functions |
|---|---|
| Metrics | confusion matrix, accuracy / precision / recall / F1, F1-optimal threshold selection |
| Preprocessing | standardisation fitted on training data only |
| k-NN | class posteriors from the K nearest points, K chosen on validation data, Bayes vs 1-NN error |
| Naive Bayes | Gaussian (variance floor) and Bernoulli (Laplace smoothing), computed in log space |
| Logistic regression | stable sigmoid, cross-entropy, gradient and Hessian, batch gradient descent, Newton's method (IRLS) with backtracking line search and L2 penalty |
| Softmax regression | multiclass loss with the log-sum-exp trick |
| SVM | soft-margin primal objective, RBF kernel |
| Trees | Gini / entropy, best split search, recursive decision tree |
| Random forest | bootstrap samples, random feature subsets per split, majority vote, out-of-bag accuracy |

## Demo results (114 held-out patients)

```
model                            accuracy precision  recall     F1
k-NN (k=3)                          0.956     1.000   0.894  0.944
Gaussian naive Bayes                0.930     0.953   0.872  0.911
Logistic (gradient descent)         0.974     1.000   0.936  0.967
Logistic (Newton, t=0.15)           0.947     0.936   0.936  0.936
Decision tree (depth 4)             0.895     0.927   0.809  0.864
Random forest (40 trees)            0.921     0.952   0.851  0.899

Random forest out-of-bag accuracy: 0.953
Gradient descent: 300 steps, gradient norm still 8.1e-03
Newton's method:  7 steps, gradient norm 2.0e-07 (converged)
```

Newton's method converges in 7 iterations where gradient descent is still
moving after 300, because it uses curvature (the Hessian). The test suite
checks that its weights match scikit-learn's `LogisticRegression` to 1e-4.
