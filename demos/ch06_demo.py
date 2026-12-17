"""Chapter 6 demonstrations: Listings 6.5, 6.16.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch06_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 6.5 ----
import numpy as np

from tinyml.base import Pipeline
from tinyml.data import make_churn
from tinyml.linear import LogisticRegression
from tinyml.metrics import log_loss
from tinyml.model_selection import StratifiedKFold, grid_search
from tinyml.preprocessing import TableEncoder, _take, train_test_split

NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "support_calls", "age"]
CATEGORICAL = ["contract", "payment_method", "region"]

table, y = make_churn()
X_train, X_test, y_train, y_test = train_test_split(
    table, y, test_size=0.2, seed=0, stratify=True)
pipe = Pipeline([("encode", TableEncoder(NUMERIC, CATEGORICAL)),
                 ("model", LogisticRegression())])
grid = {"model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0]}

search = grid_search(pipe, grid, X_train, y_train, cv=5, scoring=log_loss)
for r in search["results"]:
    print(f"alpha={r['params']['model__alpha']:<7g} CV log loss {r['mean']:.4f}")
print("chosen:", search["best_params"])

# Nested CV: the search runs inside each outer training fold, so
# the outer
# score measures the whole procedure, including the choice of
# alpha.
outer, scores, chosen = StratifiedKFold(5, seed=1), [], []
for train, test in outer.split(X_train, y_train):
    inner = grid_search(pipe, grid, _take(X_train, train), y_train[train],
                        cv=5, scoring=log_loss)
    model = inner["best_estimator"]
    scores.append(log_loss(y_train[test],
                           model.predict_proba(_take(X_train, test))[:, 1]))
    chosen.append(inner["best_params"]["model__alpha"])
print(f"nested CV log loss {np.mean(scores):.4f}, alphas chosen {chosen}")


# ---- Listing 6.16 ----
import math

import numpy as np

from tinyml.base import Pipeline
from tinyml.data import make_churn
from tinyml.linear import LogisticRegression, PolynomialFeatures
from tinyml.preprocessing import TableEncoder, _take, train_test_split

NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "support_calls", "age"]
CATEGORICAL = ["contract", "payment_method", "region"]


def vc_bound(train_error, d, n, delta=0.05):
    """Bound on the true error of every classifier in a class of VC
    dimension d, with probability 1 - delta (Mohri et al., Cor. 3.19).
    It requires n >= d."""
    if n < d:
        return math.inf
    return (train_error + math.sqrt(2 * d * math.log(math.e * n / d) / n)
            + math.sqrt(math.log(1 / delta) / (2 * n)))


table, y = make_churn()
X_train, X_test, y_train, y_test = train_test_split(
    table, y, test_size=0.2, seed=0, stratify=True)
# labels with no signal
shuffled = np.random.default_rng(0).permutation(y_train)

print("n     degree  labels  train acc  test acc  VC bound")
for n, degree in [(4000, 1), (100, 1), (100, 2)]:
    X_n = _take(X_train, np.arange(n))
    for name, labels in [("true", y_train[:n]), ("random", shuffled[:n])]:
        model = Pipeline([("encode", TableEncoder(NUMERIC, CATEGORICAL)),
                          ("poly", PolynomialFeatures(degree)),
                          ("model", LogisticRegression(alpha=1e-6))])
        model.fit(X_n, labels)
        # linear in the features
        d_vc = len(model["poly"].combinations_) + 1
        train_acc = np.mean(model.predict(X_n) == labels)
        test_acc = np.mean(model.predict(X_test) == y_test)
        bound = vc_bound(1 - train_acc, d_vc, n)
        print(f"{n:<5d} {degree:6d}  {name:6s}  {train_acc:9.3f}  {test_acc:8.3f}"
              f"  {bound:8.2f}")
