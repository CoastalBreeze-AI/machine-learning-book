"""Chapter 12 demonstrations: Listings 12.3, 12.5, 12.6, 12.11.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch12_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 12.3 ----
import numpy as np

from tinyml.autograd import Tensor
from tinyml.nn import Linear, Module


class RNNCell(Module):
    """h_t = tanh(x_t W_x + h_{t-1} W_h + b): one step of a simple RNN."""

    def __init__(self, n_in, n_hidden, rng=None, scale=1.0):
        self.input = Linear(n_in, n_hidden, rng, init="glorot")
        self.hidden = Linear(n_hidden, n_hidden, rng, init="glorot", bias=False)
        # to explore different regimes
        self.hidden.weight.data *= scale

    def forward(self, x, h):
        return (self.input(x) + self.hidden(h)).tanh()


rng = np.random.default_rng(0)
T, n_hidden = 50, 32
xs = [Tensor(rng.normal(size=(1, 4)), requires_grad=True) for _ in range(T)]
for scale in [0.5, 1.0, 3.0]:
    cell = RNNCell(4, n_hidden, rng=0, scale=scale)
    h = Tensor(np.zeros((1, n_hidden)))
    # unroll the same cell over 50 steps
    for x in xs:
        x.grad = None
        h = cell(x, h)
    # a loss that depends on the last state
    h.sum().backward()
    norms = [np.linalg.norm(x.grad) for x in xs]
    print(f"scale {scale}: |dL/dx_t| at t = 50, 40, 25, 1: "
          + ", ".join(f"{norms[t]:.1e}" for t in [49, 39, 24, 0]))


# ---- Listing 12.5 ----
from tinyml.nn import Linear, Module


class Residual(Module):
    """y = x + F(x), with F = Linear -> ReLU -> Linear."""

    def __init__(self, width, rng=None):
        self.f1, self.f2 = Linear(width, width, rng), Linear(width, width, rng)

    def forward(self, x):
        return x + self.f2(self.f1(x).relu())


# ---- Listing 12.6 ----
import numpy as np

from tinyml.autograd import Tensor
from tinyml.data import make_shapes
from tinyml.nn import Conv2d, Flatten, Linear, MaxPool2d, ReLU, Sequential, cross_entropy
from tinyml.optim import Adam

X, y = make_shapes(32, seed=0)                 # one small batch
rng = np.random.default_rng(0)
model = Sequential(Conv2d(1, 8, 3, padding=1, rng=rng), ReLU(), MaxPool2d(2),
                   Conv2d(8, 16, 3, padding=1, rng=rng), ReLU(), MaxPool2d(2),
                   Flatten(), Linear(16 * 3 * 3, 4, rng))
opt = Adam(model.parameters(), lr=1e-2)
print(f"expected initial loss ln(4) = {np.log(4):.3f}")
for step in range(201):
    opt.zero_grad()
    logits = model(Tensor(X))
    loss = cross_entropy(logits, y)
    loss.backward()
    opt.step()
    if step in (0, 25, 50, 100, 200):
        acc = (logits.data.argmax(1) == y).mean()
        print(f"step {step:3d}  loss {loss.item():.4f}  batch accuracy {acc:.2f}")


# ---- Listing 12.11 ----
import numpy as np


def random_features_risk(p, n=100, d=10, noise=0.5, trials=20, seed=0):
    """Test MSE of minimum-norm least squares on p random ReLU features.

    The target is a fixed nonlinear function of d inputs plus noise. For
    p >= n the fit interpolates the n training points exactly, and lstsq
    returns the interpolating solution with the smallest norm.
    """
    rng = np.random.default_rng(seed)
    risks = []
    for _ in range(trials):
        beta = rng.normal(size=d) / np.sqrt(d)
        target = lambda X: np.tanh(2 * X @ beta) + 0.5 * (X[:, 0] * X[:, 1])
        X_train, X_test = rng.normal(size=(n, d)), rng.normal(size=(2000, d))
        y_train = target(X_train) + rng.normal(0, noise, n)
        # fixed, random layer
        V = rng.normal(size=(d, p)) / np.sqrt(d)
        features = lambda X: np.maximum(X @ V, 0.0)
        w = np.linalg.lstsq(features(X_train), y_train, rcond=None)[0]
        risks.append(np.mean((features(X_test) @ w - target(X_test)) ** 2))
    return np.median(risks)


for p in [10, 25, 50, 75, 90, 100, 110, 125, 150, 200, 400, 1000, 4000]:
    risk = random_features_risk(p)
    print(f"p = {p:4d}  p/n = {p / 100:5.2f}  test MSE {risk:8.3f}  " + "#" * min(60, int(10 * risk)))
