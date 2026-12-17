"""Chapter 4 demonstrations: Listings 4.1, 4.2, 4.4, 4.6, 4.7, 4.8, 4.10, 4.12,
4.13.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
It includes the lab's Listing 4.12, which Listing 4.13 continues.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch04_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 4.1 ----
import numpy as np

from tinyml.data import make_churn
from tinyml.preprocessing import train_test_split

table, y = make_churn()
train, test, _, _ = train_test_split(table, y, test_size=0.2, seed=0, stratify=True)
charges = train["total_charges"][~np.isnan(train["total_charges"])]


def squared(r):
    return r ** 2


def absolute(r):
    return np.abs(r)


def huber(r, delta):
    """Squared near zero, linear beyond delta, and smooth where they meet."""
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))


# Find the best constant prediction under each loss by
# brute-force search.
grid = np.arange(0.0, 3000.0, 1.0)
for name, loss in [("squared", squared), ("absolute", absolute),
                   ("Huber, delta=500", lambda r: huber(r, 500.0))]:
    risk = [loss(charges - c).mean() for c in grid]
    print(f"{name:<17} best constant {grid[np.argmin(risk)]:7.1f}")
print(f"mean of charges {charges.mean():.1f}, median {np.median(charges):.1f}")


# ---- Listing 4.2 ----
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 200)
# columns 1, x, x^2, ..., x^11
X = np.vander(x, 12, increasing=True)
w_true = rng.normal(size=12)
y_exact = X @ w_true  # no noise, so w_true is the exact answer

print(f"cond(X) = {np.linalg.cond(X):.1e}, cond(X^T X) = {np.linalg.cond(X.T @ X):.1e}")
candidates = {
    "inv(X^T X) @ X^T y": np.linalg.inv(X.T @ X) @ (X.T @ y_exact),
    "solve(X^T X, X^T y)": np.linalg.solve(X.T @ X, X.T @ y_exact),
    "lstsq(X, y)": np.linalg.lstsq(X, y_exact, rcond=None)[0],
}
for name, w in candidates.items():
    print(f"{name:<21} error in w {np.linalg.norm(w - w_true):.1e}, "
          f"residual {np.linalg.norm(X @ w - y_exact):.1e}")


# ---- Listing 4.4 ----
present = ~np.isnan(train["total_charges"])
X = np.column_stack([train["tenure_months"], train["monthly_charges"]])[present]
t = train["total_charges"][present]
# standardized features
Z = (X - X.mean(axis=0)) / X.std(axis=0)
# with a column for the intercept
A = np.column_stack([np.ones(len(Z)), Z])
n = len(t)

# For the MSE, L is the largest eigenvalue of the Hessian (2/n)
# A^T A.
L = np.linalg.eigvalsh(2 / n * A.T @ A).max()
best = np.linalg.lstsq(A, t, rcond=None)[0]
print(f"L = {L:.3f}, so gradient descent needs lr < 2/L = {2 / L:.3f}")
print(f"lowest possible RMSE: {np.sqrt(np.mean((A @ best - t) ** 2)):.1f}")
for lr in [0.01, 0.1, 0.5, 0.9, 1.1]:
    w = np.zeros(3)
    for step in range(50):
        gradient = 2 / n * A.T @ (A @ w - t)
        w = w - lr * gradient
    rmse = np.sqrt(np.mean((A @ w - t) ** 2))
    print(f"lr = {lr:<4}  RMSE after 50 steps: {rmse:.4g}")


# ---- Listing 4.6 ----
from tinyml.optimize import minibatch_sgd


def mse_on_batch(w, A_batch, t_batch):
    """Mean squared error and its gradient on the rows given."""
    residual = A_batch @ w - t_batch
    return (residual @ residual / len(t_batch),
            2 / len(t_batch) * A_batch.T @ residual)


for batch_size, lr in [(n, 0.5), (32, 0.05), (1, 0.002)]:
    w, history = minibatch_sgd(mse_on_batch, np.zeros(3), A, t, lr=lr,
                               n_epochs=5, batch_size=batch_size, seed=0)
    steps = 5 * int(np.ceil(n / batch_size))
    rmse = " ".join(f"{np.sqrt(h):6.1f}" for h in history[1:])
    print(f"batch size {batch_size:4d}  lr {lr:<6} {steps:5d} steps  "
          f"RMSE by epoch {rmse}")


# ---- Listing 4.7 ----
from tinyml.optimize import gradient_descent

# tenure and monthly charges, unscaled
A_raw = np.column_stack([np.ones(n), X])
eigenvalues = np.linalg.eigvalsh(2 / n * A_raw.T @ A_raw)
mu, L_raw = eigenvalues.min(), eigenvalues.max()
root_kappa = np.sqrt(L_raw / mu)


def mse_raw(w):
    residual = A_raw @ w - t
    return residual @ residual / n, 2 / n * A_raw.T @ residual


settings = [("plain, lr = 1/L", 1 / L_raw, 0.0),
            ("momentum 0.9, lr = 1/L", 1 / L_raw, 0.9),
            ("momentum tuned to mu and L", 4 / (np.sqrt(L_raw) + np.sqrt(mu)) ** 2,
             ((root_kappa - 1) / (root_kappa + 1)) ** 2)]
for name, lr, momentum in settings:
    rmse = []
    for n_iter in [100, 1000, 10000]:
        _, history = gradient_descent(mse_raw, np.zeros(3), lr=lr, n_iter=n_iter,
                                      momentum=momentum)
        rmse.append(f"{np.sqrt(history[-1]):6.1f}")
    print(f"{name:<27} RMSE after 100, 1000, 10000 steps: {' '.join(rmse)}")


# ---- Listing 4.8 ----
for name, M in [("raw", A_raw), ("standardized", A)]:
    eigenvalues = np.linalg.eigvalsh(2 / n * M.T @ M)
    print(f"{name:<13} eigenvalues {np.array2string(eigenvalues, precision=3)}"
          f"  condition number {eigenvalues.max() / eigenvalues.min():.3g}")


# ---- Listing 4.10 ----
from tinyml.optimize import check_gradient


def mse_correct(w):
    residual = A @ w - t
    return residual @ residual / n, 2 / n * A.T @ residual


def mse_buggy(w):
    residual = A @ w - t
    # forgot the 2
    return residual @ residual / n, 1 / n * A.T @ residual


w = np.random.default_rng(0).normal(size=3)
for name, objective in [("correct", mse_correct), ("buggy", mse_buggy)]:
    print(f"{name:<8} relative error {check_gradient(objective, w):.1e}")


# ---- Listing 4.12 ----
import numpy as np

from tinyml.base import Pipeline
from tinyml.data import make_churn
from tinyml.linear import LinearRegression, add_intercept, mse_objective
from tinyml.optimize import check_gradient, gradient_descent
from tinyml.preprocessing import StandardScaler, train_test_split


def billing_table(table):
    """Features and target for predicting total_charges where it is recorded."""
    known = ~np.isnan(table["total_charges"])
    tenure = table["tenure_months"][known]
    monthly = table["monthly_charges"][known]
    features = {"tenure": tenure, "monthly": monthly, "product": tenure * monthly}
    return features, table["total_charges"][known]


def rmse(model, X, target):
    return np.sqrt(np.mean((model.predict(X) - target) ** 2))


table, y = make_churn()
train, test, _, _ = train_test_split(table, y, test_size=0.2, seed=0, stratify=True)
F_train, t_train = billing_table(train)
F_test, t_test = billing_table(test)

TWO, ALL = ["tenure", "monthly"], ["tenure", "monthly", "product"]
experiments = [
    ("normal, two features, scaled", TWO, True, LinearRegression()),
    ("normal, with product, scaled", ALL, True, LinearRegression()),
    ("gd, with product, scaled", ALL, True,
     LinearRegression("gd", lr=0.3, n_iter=2000)),
    ("normal, with product, raw", ALL, False, LinearRegression()),
    ("gd, with product, raw", ALL, False,
     LinearRegression("gd", lr=1e-7, n_iter=2000)),
]
fitted = {}
for name, columns, scale, model in experiments:
    X_train = np.column_stack([F_train[c] for c in columns])
    X_test = np.column_stack([F_test[c] for c in columns])
    # standardize with the training means and standard
    # deviations
    if scale:
        model = Pipeline([("scale", StandardScaler()), ("model", model)])
    fitted[name] = model.fit(X_train, t_train)
    final = model["model"] if scale else model
    weights = " ".join(f"{v:8.2f}" for v in np.r_[final.intercept_, final.coef_])
    print(f"{name:<29} RMSE train {rmse(model, X_train, t_train):5.1f} "
          f"test {rmse(model, X_test, t_test):5.1f}   w {weights}")

A = add_intercept(np.column_stack([F_train[c] for c in ALL]))
w = np.random.default_rng(0).normal(size=4)
print(f"gradient check on the raw problem: relative error "
      f"{check_gradient(mse_objective(A, t_train), w):.1e}")


# ---- Listing 4.13 ----
# Continues Listing 4.12: gradient descent on the standardized
# lab problem.
X_all = np.column_stack([F_train[c] for c in ALL])
Z = fitted["normal, with product, scaled"]["scale"].transform(X_all)
A = add_intercept(Z)
n = len(t_train)
# the Hessian's spectrum
eigenvalues = np.linalg.eigvalsh(2 / n * A.T @ A)
mu, L = eigenvalues.min(), eigenvalues.max()
objective = mse_objective(A, t_train)
f_star = objective(np.linalg.lstsq(A, t_train, rcond=None)[0])[0]
print(f"mu = {mu:.4f}, L = {L:.4f}, condition number = {L / mu:.1f}")

_, history = gradient_descent(objective, np.zeros(4), lr=1 / L, n_iter=200)
gap0 = history[0] - f_star
print("   k    f(w_k) - f*    bound (1 - mu/L)^k (f(w_0) - f*)")
for k in [0, 10, 50, 100, 200]:
    print(f"{k:4d}    {history[k] - f_star:11.4g}    {(1 - mu / L) ** k * gap0:11.4g}")
