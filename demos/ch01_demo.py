"""Chapter 1 demonstrations: Listings 1.1, 1.2, 1.3, 1.4.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch01_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 1.1 ----
import numpy as np
from tinyml.data import make_churn
from tinyml.preprocessing import train_test_split

table, y = make_churn(n=5000, seed=0)
train, test, y_train, y_test = train_test_split(table, y, test_size=0.2,
                                                seed=0, stratify=True)


def expert_rule(t):
    """A hand-written rule: flag month-to-month customers who call support often."""
    risky_contract = t["contract"] == "month-to-month"
    many_calls = t["support_calls"] >= 3
    return (risky_contract & many_calls).astype(int)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


print(f"churn rate in test set:   {y_test.mean():.3f}")
print(f"expert rule, test accuracy: {accuracy(y_test, expert_rule(test)):.3f}")


# ---- Listing 1.2 ----
import numpy as np
from tinyml.data import make_churn
from tinyml.preprocessing import train_test_split

table, y = make_churn(n=5000, seed=0)
train, test, y_train, y_test = train_test_split(table, y, test_size=0.2,
                                                seed=0, stratify=True)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def cell_keys(t):
    """Puts each customer in a cell by contract, support calls, and tenure."""
    # 0, 1, ..., 5+
    calls = np.minimum(t["support_calls"], 5).astype(int)
    # <12, 12-35, 36+
    tenure = np.digitize(t["tenure_months"], [12, 36])
    return [f"{c}|{k}|{u}" for c, k, u in zip(t["contract"], calls, tenure)]


class LookupLearner:
    """Learns, for each cell, whether most training customers in it churned."""

    def fit(self, t, y):
        counts = {}
        for key, label in zip(cell_keys(t), y):
            churned, total = counts.get(key, (0, 0))
            counts[key] = (churned + label, total + 1)
        self.rule_ = {key: int(c / n > 0.5) for key, (c, n) in counts.items()}
        # for cells never seen in training
        self.default_ = int(y.mean() > 0.5)
        return self

    def predict(self, t):
        return np.array([self.rule_.get(k, self.default_) for k in cell_keys(t)])


rng = np.random.default_rng(1)
order = rng.permutation(len(y_train))
for m in [10, 30, 100, 300, 1000, 4000]:
    subset = order[:m]
    small = {name: column[subset] for name, column in train.items()}
    model = LookupLearner().fit(small, y_train[subset])
    score = accuracy(y_test, model.predict(test))
    print(f"m = {m:4d}: test accuracy {score:.3f}, {len(model.rule_):2d} cells seen")


# ---- Listing 1.3 ----
import numpy as np
from tinyml.data import make_churn
from tinyml.preprocessing import train_test_split

table, y = make_churn(n=5000, seed=0)
train, test, y_train, y_test = train_test_split(table, y, test_size=0.2,
                                                seed=0, stratify=True)


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


# Baseline: predict the most common training label for everyone.
majority = int(y_train.mean() > 0.5)
baseline = np.full(len(y_test), majority)
print(f"majority-class baseline:     {accuracy(y_test, baseline):.3f}")

# A rule that uses a column recorded *after* customers ask to
# cancel.
has_offer = ~np.isnan(test["retention_offer_days"])
print(f"'has a retention offer' rule: {accuracy(y_test, has_offer.astype(int)):.3f}")


# ---- Listing 1.4 ----
import itertools

import numpy as np

# The domain: all 3-bit inputs. Train on 5 of them, test on the
# other 3.
X = np.array(list(itertools.product([0, 1], repeat=3)))
train_idx, test_idx = np.arange(5), np.arange(5, 8)


def majority_learner(X_train, y_train):
    """Predicts the most common training label everywhere."""
    label = int(y_train.mean() >= 0.5)
    return lambda X_new: np.full(len(X_new), label)


def nearest_neighbor_learner(X_train, y_train):
    """Predicts the label of the closest training input (Hamming distance)."""
    def predict(X_new):
        dist = np.abs(X_new[:, None, :] - X_train[None, :, :]).sum(axis=2)
        return y_train[dist.argmin(axis=1)]
    return predict


def anti_majority_learner(X_train, y_train):
    """Deliberately perverse: predicts the *least* common training label."""
    label = int(y_train.mean() < 0.5)
    return lambda X_new: np.full(len(X_new), label)


learners = {"majority": majority_learner,
            "nearest neighbor": nearest_neighbor_learner,
            "anti-majority": anti_majority_learner}

# Every possible target function on 8 points: 2**8 = 256
# labelings.
targets = np.array(list(itertools.product([0, 1], repeat=8)))
# A structured family: labels copy one input bit, its negation,
# or a constant.
simple = [X[:, j] ^ c for j in range(3) for c in (0, 1)]
simple += [np.zeros(8, dtype=int), np.ones(8, dtype=int)]

for name, learner in learners.items():
    ots = []
    for f in targets:
        model = learner(X[train_idx], f[train_idx])
        ots.append(np.mean(model(X[test_idx]) == f[test_idx]))
    ots = np.array(ots)
    print(f"{name:17s} mean off-training-set accuracy: {ots.mean():.3f}")

print("Restricted to the 8 simple targets:")
for name, learner in learners.items():
    ots = [np.mean(learner(X[train_idx], f[train_idx])(X[test_idx]) == f[test_idx])
           for f in simple]
    print(f"{name:17s} mean off-training-set accuracy: {np.mean(ots):.3f}")
