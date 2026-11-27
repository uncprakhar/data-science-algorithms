"""Train every classifier on the Breast Cancer Wisconsin dataset (binary,
30 features) and compare test accuracy and F1; also compare gradient descent
with Newton's method for logistic regression."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer

from classification import (binary_metrics, decision_tree_train_predict, forest_oob,
                            knn_model_selection, knn_posterior, logistic_gradient,
                            logistic_gradient_descent,
                            logistic_newton, naive_bayes_predict, select_f1_threshold,
                            stable_sigmoid, standardize_train_apply)

data = load_breast_cancer()
X, y = data.data, (data.target == 0).astype(int)        # 1 = malignant
order = np.random.default_rng(0).permutation(len(y))
train, val, test = order[:340], order[340:455], order[455:]

X_train, X_rest, _, _ = standardize_train_apply(X[train], X[np.r_[val, test]])
X_val, X_test = X_rest[:len(val)], X_rest[len(val):]
y_train, y_val, y_test = y[train], y[val], y[test]


def with_bias(M):
    return np.c_[np.ones(len(M)), M]


results = {}

best_k, _ = knn_model_selection(X_train, y_train, X_val, y_val, [1, 3, 5, 7, 9, 15])
knn_pred = np.array([np.argmax(knn_posterior(x, X_train, y_train, best_k, [0, 1])) for x in X_test])
results[f"k-NN (k={best_k})"] = knn_pred

results["Gaussian naive Bayes"] = naive_bayes_predict(X_train, y_train, X_test)[0]

w_gd, loss_gd = logistic_gradient_descent(with_bias(X_train), y_train, learning_rate=0.5,
                                          max_steps=300)
w_nt, loss_nt = logistic_newton(with_bias(X_train), y_train, l2=0.01)
threshold, _ = select_f1_threshold(y_val, stable_sigmoid(with_bias(X_val) @ w_nt),
                                   np.linspace(0.1, 0.9, 17))
results["Logistic (gradient descent)"] = (stable_sigmoid(with_bias(X_test) @ w_gd) >= 0.5).astype(int)
results[f"Logistic (Newton, t={threshold:.2f})"] = (
    stable_sigmoid(with_bias(X_test) @ w_nt) >= threshold).astype(int)

results["Decision tree (depth 4)"] = decision_tree_train_predict(X_train, y_train, X_test, 4)[1]
forest = forest_oob(X_train, y_train, X_test, n_estimators=40, max_depth=6, seed=0)
results["Random forest (40 trees)"] = forest["predictions"]

print(f"{'model':<32}{'accuracy':>9}{'precision':>10}{'recall':>8}{'F1':>7}")
for name, pred in results.items():
    m = binary_metrics(y_test, pred)
    print(f"{name:<32}{m['accuracy']:>9.3f}{m['precision']:>10.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}")
print(f"\nRandom forest out-of-bag accuracy: {forest['oob_accuracy']:.3f} "
      f"(an estimate of test accuracy without using the test set)")
gd_grad = np.linalg.norm(logistic_gradient(with_bias(X_train), y_train, w_gd))
nt_grad = np.linalg.norm(logistic_gradient(with_bias(X_train), y_train, w_nt, 0.01))
print(f"Gradient descent: {len(loss_gd) - 1} steps, gradient norm still {gd_grad:.1e}")
print(f"Newton's method:  {len(loss_nt) - 1} steps, gradient norm {nt_grad:.1e} (converged)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
names = list(results)
accs = [binary_metrics(y_test, results[n])["accuracy"] for n in names]
f1s = [binary_metrics(y_test, results[n])["f1"] for n in names]
pos = np.arange(len(names))
axes[0].barh(pos - 0.2, accs, height=0.4, label="accuracy")
axes[0].barh(pos + 0.2, f1s, height=0.4, label="F1")
axes[0].set_yticks(pos, names)
axes[0].set_xlim(0.8, 1.0)
axes[0].invert_yaxis()
axes[0].legend(loc="lower right")
axes[0].set_title("Test performance (breast cancer, 114 test patients)")

axes[1].semilogy(loss_gd, label="gradient descent (lr 0.5)")
axes[1].semilogy(loss_nt, "o-", label="Newton's method (objective includes L2 = 0.01)")
axes[1].set_xlabel("iteration")
axes[1].set_ylabel("training loss")
axes[1].set_title("Logistic regression: convergence")
axes[1].legend()
fig.tight_layout()
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/classification.png", dpi=130)
print("Saved figures/classification.png")
