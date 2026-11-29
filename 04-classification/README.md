# Classification

`classification.py`:

- confusion matrix, accuracy / precision / recall / F1, picking the F1-best threshold
- standardising with train statistics only
- k-NN, choosing k on validation data
- Gaussian and Bernoulli naive Bayes (done in log space)
- logistic regression: gradient descent, and Newton's method with L2 and a backtracking line search
- softmax loss, SVM hinge objective, RBF kernel
- Gini / entropy, decision tree, random forest (bootstrap + random features per split, out-of-bag accuracy)

`python demo.py` trains everything on the breast cancer dataset (569 patients,
30 features), 114 held out for testing:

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

Newton's method converges in 7 steps because it uses the Hessian.

![classification](figures/classification.png)
