"""Chapter 5 demonstrations: Listings 5.3, 5.10.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch05_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 5.3 ----
import numpy as np

from tinyml.base import Pipeline
from tinyml.linear import PolynomialFeatures, Ridge


def mse(y_true, y_pred):
    """Mean squared error. Chapter 6 adds this to tinyml/metrics.py."""
    return float(np.mean((y_true - y_pred) ** 2))


def make_wave(n, rng):
    """Noisy samples of a smooth curve on [-1, 1]."""
    x = rng.uniform(-1, 1, n)
    return x, np.sin(np.pi * x) + rng.normal(0, 0.3, n)


rng = np.random.default_rng(0)
x_train, y_train = make_wave(20, rng)
x_test, y_test = make_wave(1000, rng)

print("degree  alpha    train MSE  test MSE   max |w|")
for degree in [1, 3, 9, 15]:
    for alpha in [0.0, 1e-3]:
        model = Pipeline([("poly", PolynomialFeatures(degree)),
                          ("ridge", Ridge(alpha))]).fit(x_train, y_train)
        train = mse(y_train, model.predict(x_train))
        test = mse(y_test, model.predict(x_test))
        biggest = np.abs(model["ridge"].coef_).max()
        print(f"{degree:6d}  {alpha:<7g}  {train:9.3f}  {test:9.3f}  {biggest:9.1f}")


# ---- Listing 5.10 ----
import numpy as np

from tinyml.linear import PolynomialFeatures, Ridge

# noise standard deviation, so the irreducible error is 0.09
SIGMA = 0.3


def truth(x):
    return np.sin(np.pi * x)


rng = np.random.default_rng(0)
# where we measure error
x_grid = np.linspace(-1, 1, 200)
poly = PolynomialFeatures(9).fit(x_grid)
G = poly.transform(x_grid)

print("alpha     bias^2  variance  sum+noise  measured")
for alpha in [1e-6, 1e-3, 1e-1, 1.0, 10.0]:
    predictions, errors = [], []
    # 500 independent training sets
    for _ in range(500):
        x = rng.uniform(-1, 1, 20)
        y = truth(x) + rng.normal(0, SIGMA, 20)
        f_hat = Ridge(alpha).fit(poly.transform(x), y).predict(G)
        predictions.append(f_hat)
        y_new = truth(x_grid) + rng.normal(0, SIGMA, len(x_grid))
        errors.append(np.mean((y_new - f_hat) ** 2))
    predictions = np.array(predictions)
    mean_fit = predictions.mean(axis=0)
    bias2 = np.mean((mean_fit - truth(x_grid)) ** 2)
    variance = np.mean(predictions.var(axis=0))
    print(f"{alpha:<8g}  {bias2:6.3f}  {variance:8.3f}  {bias2 + variance + SIGMA**2:9.3f}"
          f"  {np.mean(errors):8.3f}")
