"""Chapter 11 demonstrations: Listings 11.1, 11.2, 11.8, 11.15.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch11_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 11.1 ----
import numpy as np


def perceptron(X, y, max_epochs=100):
    """Rosenblatt's learning rule. Labels y must be -1 or +1.

    Returns (w, b, mistakes), where mistakes counts updates in each epoch.
    Training stops after the first epoch with no mistakes.
    """
    w, b = np.zeros(X.shape[1]), 0.0
    mistakes = []
    for epoch in range(max_epochs):
        errors = 0
        for xi, yi in zip(X, y):
            # wrong side of (or on) the boundary
            if yi * (xi @ w + b) <= 0:
                # nudge the boundary toward xi
                w += yi * xi
                b += yi
                errors += 1
        mistakes.append(errors)
        if errors == 0:
            break
    return w, b, mistakes


rng = np.random.default_rng(0)
X = rng.normal(size=(200, 2))
# separable by design
y = np.where(X @ np.array([2.0, -1.0]) + 0.5 > 0, 1, -1)
w, b, mistakes = perceptron(X, y)
print("separable: mistakes per epoch", mistakes)

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y_xor = np.array([-1, 1, 1, -1])
w, b, mistakes = perceptron(X_xor, y_xor)
print("XOR: epochs", len(mistakes), "last five", mistakes[-5:])


# ---- Listing 11.2 ----
import numpy as np


def forward_backward(params, X, y):
    """Loss and hand-derived gradients for a 2-layer tanh network.

    Model: H = tanh(X W1 + b1), z = H w2 + b2, p = sigmoid(z).
    Loss: mean binary cross-entropy of labels y in {0, 1}.
    """
    W1, b1, w2, b2 = params
    n = len(X)
    # Forward pass, keeping the intermediate values the backward
    # pass needs.
    A = X @ W1 + b1                 # (n, h) pre-activations
    H = np.tanh(A)                  # (n, h) hidden activations
    z = H @ w2 + b2                 # (n,)   output logits
    p = 1.0 / (1.0 + np.exp(-z))
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    # Backward pass: the chain rule, applied from the loss back
    # to W1.
    # dL/dz for sigmoid + cross-entropy
    dz = (p - y) / n
    dw2 = H.T @ dz                  # dL/dw2
    db2 = dz.sum()
    dH = np.outer(dz, w2)           # dL/dH
    # through tanh: tanh'(a) = 1 - tanh(a)^2
    dA = dH * (1.0 - H**2)
    dW1 = X.T @ dA
    db1 = dA.sum(axis=0)
    return loss, [dW1, db1, dw2, db2]


def numerical_gradients(params, X, y, eps=1e-6):
    """Central differences, one parameter element at a time."""
    grads = []
    for P in params:
        G = np.zeros_like(P)
        for i in np.ndindex(P.shape):
            saved = P[i]
            P[i] = saved + eps
            up = forward_backward(params, X, y)[0]
            P[i] = saved - eps
            down = forward_backward(params, X, y)[0]
            P[i] = saved
            G[i] = (up - down) / (2 * eps)
        grads.append(G)
    return grads


rng = np.random.default_rng(1)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([0, 1, 1, 0])
params = [rng.normal(0, 1, (2, 4)), np.zeros(4), rng.normal(0, 1, 4), np.zeros(())]

_, analytic = forward_backward(params, X, y)
numeric = numerical_gradients(params, X, y)
print("max gradient error:", max(np.abs(a - b).max() for a, b in zip(analytic, numeric)))

for step in range(2001):
    loss, grads = forward_backward(params, X, y)
    for P, G in zip(params, grads):
        # gradient descent, learning rate 1.0
        P -= 1.0 * G
    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss:.4f}")
H = np.tanh(X @ params[0] + params[1])
print("predictions:", (H @ params[2] + params[3] > 0).astype(int))


# ---- Listing 11.8 ----
from tinyml.autograd import Tensor

w = Tensor([[1.0, -2.0], [0.5, 3.0]], requires_grad=True)
b = Tensor([0.1, 0.2], requires_grad=True)
x = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
loss = (x @ w + b).tanh().sum()
loss.backward()
print(b.grad)


# ---- Listing 11.15 ----
import numpy as np

from tinyml.autograd import Tensor
from tinyml.nn import MLP, cross_entropy

rng = np.random.default_rng(0)
X = Tensor(rng.normal(size=(256, 64)))
y = rng.integers(0, 10, size=256)

for activation, std in [("sigmoid", None), ("tanh", None), ("relu", None),
                        ("relu", 0.01), ("relu", 0.2)]:
    net = MLP([64] + [64] * 20 + [10], rng=0, activation=activation)
    # every other layer is Linear
    linears = net.layers[::2]
    # override the default init
    if std is not None:
        for layer in linears:
            layer.weight.data = rng.normal(0, std, layer.weight.shape)
    cross_entropy(net(X), y).backward()
    norms = [np.linalg.norm(layer.weight.grad) for layer in linears]
    label = f"{activation}, " + ("default init" if std is None else f"std {std}")
    print(f"{label:22s} grad norm: layer 1 {norms[0]:.1e}, "
          f"layer 11 {norms[10]:.1e}, layer 21 {norms[20]:.1e}")
