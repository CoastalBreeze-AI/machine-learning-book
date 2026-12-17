"""Chapter 2 demonstrations: Listings 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.7, 2.8,
2.9, 2.10, 2.11.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch02_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 2.1 ----
import numpy as np

# Two customers described by tenure (months), monthly charges
# ($), support calls.
a = np.array([12.0, 70.0, 3.0])
b = np.array([60.0, 75.0, 0.0])

print("a + b      =", a + b)
print("2 * a      =", 2 * a)
# same as np.dot(a, b)
print("a . b      =", a @ b)
print("||a||_2    =", round(np.linalg.norm(a), 3))
print("||a||_1    =", np.linalg.norm(a, ord=1))
print("||a||_inf  =", np.linalg.norm(a, ord=np.inf))
print("distance   =", round(np.linalg.norm(a - b), 3))

cosine = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
angle = np.degrees(np.arccos(cosine))
print(f"cosine     = {cosine:.3f}  (angle {angle:.1f} degrees)")

# Measuring tenure in years instead of months changes which
# customers look close.
# a third customer, with a different profile
c = np.array([14.0, 30.0, 6.0])
to_years = np.array([1 / 12, 1.0, 1.0])
for name, scale in [("months", np.ones(3)), ("years", to_years)]:
    d_ab = np.linalg.norm((a - b) * scale)
    d_ac = np.linalg.norm((a - c) * scale)
    print(f"tenure in {name:6s}: d(a,b) = {d_ab:6.2f}, d(a,c) = {d_ac:6.2f}")


# ---- Listing 2.2 ----
import numpy as np

# A matrix as a map: the columns of A are where the unit vectors
# land.
A = np.array([[2.0, 1.0],
              [0.0, 1.0]])
corners = np.array([[0, 1, 1, 0],
                    # unit square, one corner per column
                    [0, 0, 1, 1]], dtype=float)
print("A @ corners =\n", A @ corners)
print("det(A) =", np.linalg.det(A), "(the square's area is scaled by this)")

# Rank: a column that is a combination of others adds no new
# direction.
B = np.array([[1.0, 2.0, 3.0],
              [2.0, 4.0, 6.5],
              [3.0, 6.0, 9.0]])
print("rank(B) =", np.linalg.matrix_rank(B))
C = B.copy()
# third column now redundant
C[:, 2] = C[:, 0] + C[:, 1]
print("rank(C) =", np.linalg.matrix_rank(C))

# Solving Ax = b: prefer solve() to forming the inverse.
rng = np.random.default_rng(0)
n = 200
M = rng.normal(size=(n, n))
# two nearly identical columns
M[:, -1] = M[:, 0] + 1e-10 * rng.normal(size=n)
x_true = np.ones(n)
rhs = M @ x_true
print(f"condition number = {np.linalg.cond(M):.1e}")
for name, x in [("solve", np.linalg.solve(M, rhs)),
                ("inv @ b", np.linalg.inv(M) @ rhs)]:
    residual = np.linalg.norm(M @ x - rhs)
    error = np.linalg.norm(x - x_true)
    print(f"{name:8s} residual {residual:.1e}   error in x {error:.1e}")


# ---- Listing 2.3 ----
import numpy as np

rng = np.random.default_rng(0)
# 500 points from a correlated 2-D distribution.
X = rng.multivariate_normal([0, 0], [[3.0, 1.2], [1.2, 1.0]], size=500)
# 2 x 2 sample covariance matrix
S = np.cov(X, rowvar=False)

# Eigendecomposition of a symmetric matrix: S = Q diag(lam) Q^T.
# eigh: for symmetric matrices
lam, Q = np.linalg.eigh(S)
print("eigenvalues:", np.round(lam, 3))
print("eigenvectors (columns):\n", np.round(Q, 3))
print("Q^T Q = I?", np.allclose(Q.T @ Q, np.eye(2)))
print("S v = lam v?", np.allclose(S @ Q[:, 1], lam[1] * Q[:, 1]))

# SVD of the centered data matrix: Xc = U diag(s) V^T.
Xc = X - X.mean(axis=0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
print("singular values:", np.round(s, 3))
print("s**2/(n-1) equals the eigenvalues:", np.round(s[::-1] ** 2 / (len(X) - 1), 3))

# Low-rank approximation of a larger matrix.
# rank 5
W = rng.normal(size=(50, 5)) @ rng.normal(size=(5, 40))
# plus noise
W += 0.1 * rng.normal(size=W.shape)
U, s, Vt = np.linalg.svd(W, full_matrices=False)
print("top 8 singular values:", np.round(s[:8], 2))
for k in [1, 3, 5, 10]:
    W_k = U[:, :k] * s[:k] @ Vt[:k]
    error = np.linalg.norm(W - W_k)        # Frobenius norm
    predicted = np.sqrt(np.sum(s[k:] ** 2))
    print(f"rank {k:2d}: error {error:7.3f}, sqrt(sum of dropped s^2) {predicted:7.3f}")


# ---- Listing 2.4 ----
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    """The exact derivative: sigma(z) * (1 - sigma(z))."""
    s = sigmoid(z)
    return s * (1.0 - s)


z = 0.7
exact = sigmoid_prime(z)
print(f"exact derivative at z = {z}: {exact:.12f}")
print("     h      forward error   central error")
for h in [1e-1, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]:
    forward = (sigmoid(z + h) - sigmoid(z)) / h
    central = (sigmoid(z + h) - sigmoid(z - h)) / (2 * h)
    print(f"{h:8.0e}   {abs(forward - exact):12.2e}   {abs(central - exact):12.2e}")


# ---- Listing 2.5 ----
import numpy as np


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def log_loss(w, X, y):
    """Average negative log-likelihood of a logistic model p = sigmoid(X w)."""
    p = sigmoid(X @ w)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss_grad(w, X, y):
    """Analytic gradient from the chain rule: X^T (p - y) / n."""
    p = sigmoid(X @ w)
    return X.T @ (p - y) / len(y)


def numerical_grad(f, w, h=1e-6):
    """Central differences, one coordinate at a time."""
    grad = np.zeros_like(w)
    for i in range(len(w)):
        step = np.zeros_like(w)
        step[i] = h
        grad[i] = (f(w + step) - f(w - step)) / (2 * h)
    return grad


rng = np.random.default_rng(0)
X = rng.normal(size=(100, 3))
y = (rng.random(100) < sigmoid(X @ np.array([1.0, -2.0, 0.5]))).astype(float)
w = rng.normal(size=3)

g_exact = log_loss_grad(w, X, y)
g_numeric = numerical_grad(lambda v: log_loss(v, X, y), w)
print("analytic: ", np.round(g_exact, 6))
print("numerical:", np.round(g_numeric, 6))
rel = np.linalg.norm(g_exact - g_numeric) / np.linalg.norm(g_exact + g_numeric)
print(f"relative difference: {rel:.1e}")

# One small step against the gradient lowers the loss.
print(f"loss before: {log_loss(w, X, y):.4f}, "
      f"after a step: {log_loss(w - 0.5 * g_exact, X, y):.4f}")


# ---- Listing 2.6 ----
import numpy as np

rng = np.random.default_rng(0)
n = 100_000

# Bernoulli(p): one yes/no outcome, such as whether a customer
# churns.
churn = rng.random(n) < 0.321
print(f"Bernoulli:   mean {churn.mean():.4f}  var {churn.var():.4f}"
      f"  (theory {0.321:.4f}, {0.321 * 0.679:.4f})")

# Categorical: one of k outcomes, such as a contract type.
contracts = rng.choice(3, size=n, p=[0.5, 0.3, 0.2])
print("Categorical: frequencies", np.round(np.bincount(contracts) / n, 4))

# Gaussian N(mu, sigma^2).
ages = rng.normal(45, 15, size=n)
print(f"Gaussian:    mean {ages.mean():.3f}  std {ages.std():.3f}"
      f"  P(|x - mu| < 2 sigma) = {np.mean(np.abs(ages - 45) < 30):.4f}")

# Multivariate Gaussian, built from standard normals: x = mu + L
# z, with L L^T = Sigma.
mu = np.array([1.0, -1.0])
Sigma = np.array([[2.0, 0.8],
                  [0.8, 1.0]])
L = np.linalg.cholesky(Sigma)
Z = rng.standard_normal(size=(n, 2))
X = mu + Z @ L.T
print("MVN:         sample mean", np.round(X.mean(axis=0), 3))
print("             sample covariance\n", np.round(np.cov(X, rowvar=False), 3))
corr = np.corrcoef(X, rowvar=False)[0, 1]
print(f"             correlation {corr:.3f} (theory {0.8 / np.sqrt(2.0):.3f})")


# ---- Listing 2.7 ----
import numpy as np
from tinyml.data import make_churn

table, y = make_churn(n=5000, seed=0)
# the "evidence"
many_calls = table["support_calls"] >= 3

# Direct estimate from the data: among customers with 3+ calls,
# how many churned?
direct = y[many_calls].mean()

# The same quantity through Bayes' rule, from three separately
# estimated pieces.
prior = y.mean()                                  # P(churn)
# P(3+ calls | churn)
likelihood = many_calls[y == 1].mean()
evidence = many_calls.mean()                      # P(3+ calls)
# P(churn | 3+ calls)
posterior = likelihood * prior / evidence

print(f"P(churn)               = {prior:.3f}")
print(f"P(3+ calls | churn)    = {likelihood:.3f}")
print(f"P(3+ calls | no churn) = {many_calls[y == 0].mean():.3f}")
print(f"P(3+ calls)            = {evidence:.3f}")
print(f"P(churn | 3+ calls)    = {posterior:.3f} by Bayes' rule, "
      f"{direct:.3f} directly")

# Independence check: does P(A and B) equal P(A) P(B)?
churned = y == 1
for name, event in [("month-to-month", table["contract"] == "month-to-month"),
                    ("region north", table["region"] == "north")]:
    joint = np.mean(churned & event)
    product = churned.mean() * event.mean()
    print(f"churn and {name:14s}: P(A and B) = {joint:.4f}, P(A) P(B) = {product:.4f}")


# ---- Listing 2.8 ----
import numpy as np

rng = np.random.default_rng(0)

# Law of large numbers: the running mean of Bernoulli(0.321)
# draws settles down.
draws = rng.random(100_000) < 0.321
running = np.cumsum(draws) / np.arange(1, len(draws) + 1)
for m in [10, 100, 1_000, 10_000, 100_000]:
    print(f"after {m:6d} draws: mean {running[m - 1]:.4f}, "
          f"|error| {abs(running[m - 1] - 0.321):.4f}")

# Central limit theorem: means of a skewed distribution become
# nearly Gaussian.
# Exponential(1) has mean 1 and standard deviation 1, and is far
# from symmetric.
print("\n   m   skewness   P(Z < -1.645)   P(Z > 1.645)   (Gaussian: 0, 0.05, 0.05)")
for m in [1, 5, 30, 200]:
    means = rng.exponential(1.0, size=(20_000, m)).mean(axis=1)
    # standardize with the true sd
    z = (means - 1.0) / (1.0 / np.sqrt(m))
    skew = np.mean(z ** 3)
    print(f"{m:4d}   {skew:8.3f}   {np.mean(z < -1.645):13.4f}"
          f"   {np.mean(z > 1.645):12.4f}")


# ---- Listing 2.9 ----
import numpy as np
from tinyml.data import make_churn

table, y = make_churn(n=5000, seed=0)


def bernoulli_log_likelihood(p, y):
    """log P(y | p) for independent Bernoulli(p) labels."""
    k, n = y.sum(), len(y)
    return k * np.log(p) + (n - k) * np.log(1 - p)


# steps of 0.001
grid = np.linspace(0.01, 0.99, 981)
ll = bernoulli_log_likelihood(grid, y)
print(f"grid maximizer of the log-likelihood: p = {grid[ll.argmax()]:.3f}")
print(f"sample mean of y (closed-form MLE):   p = {y.mean():.4f}")
for p in [0.2, 0.3, y.mean(), 0.4]:
    print(f"  log-likelihood at p = {p:.4f}: {bernoulli_log_likelihood(p, y):10.2f}")

# Gaussian MLE for ages: the sample mean, and the variance with
# divisor n (not n - 1).
age = table["age"]
mu_hat = age.mean()
# same as age.var(ddof=0)
var_hat = np.mean((age - mu_hat) ** 2)
print(f"\nGaussian MLE for age: mu = {mu_hat:.3f}, sigma = {np.sqrt(var_hat):.3f}")
print(f"unbiased sample sd (ddof=1):  {age.std(ddof=1):.3f}")


# ---- Listing 2.10 ----
import numpy as np


def numerical_grad(f, X, h=1e-6):
    """Central-difference gradient of a scalar f with respect to an array X."""
    G = np.zeros_like(X)
    for idx in np.ndindex(X.shape):
        step = np.zeros_like(X)
        step[idx] = h
        G[idx] = (f(X + step) - f(X - step)) / (2 * h)
    return G


rng = np.random.default_rng(0)
A = rng.normal(size=(4, 4))
b = rng.normal(size=4)
x = rng.normal(size=4)
M = rng.normal(size=(5, 4))
c = rng.normal(size=5)
# symmetric positive definite
P = A @ A.T + 4 * np.eye(4)

checks = {
    "d(a^T x)/dx = a": (lambda v: b @ v, b),
    "d(x^T A x)/dx = (A + A^T) x": (lambda v: v @ A @ v, (A + A.T) @ x),
    "d||Mx - c||^2/dx = 2 M^T (Mx - c)": (lambda v: np.sum((M @ v - c) ** 2),
                                          2 * M.T @ (M @ x - c)),
}
for name, (f, exact) in checks.items():
    err = np.max(np.abs(numerical_grad(f, x) - exact))
    print(f"{name:36s} max error {err:.1e}")

# Matrix-valued arguments: trace and log-determinant.
B = rng.normal(size=(4, 4))
err = np.max(np.abs(numerical_grad(lambda X: np.trace(B @ X), P) - B.T))
print(f"{'d tr(BX)/dX = B^T':36s} max error {err:.1e}")
logdet = lambda X: np.linalg.slogdet(X)[1]
err = np.max(np.abs(numerical_grad(logdet, P) - np.linalg.inv(P).T))
print(f"{'d log det X / dX = X^-T':36s} max error {err:.1e}")


# ---- Listing 2.11 ----
import numpy as np


def entropy(p):
    """H(p) in nats. Terms with p_i = 0 contribute 0."""
    p = np.asarray(p, dtype=float)
    nz = p > 0
    return -np.sum(p[nz] * np.log(p[nz]))


def cross_entropy(p, q):
    """H(p, q) = -sum p_i log q_i, in nats."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    nz = p > 0
    return -np.sum(p[nz] * np.log(q[nz]))


def kl(p, q):
    """KL(p || q) = H(p, q) - H(p)."""
    return cross_entropy(p, q) - entropy(p)


p = np.array([0.5, 0.3, 0.2])
q = np.array([0.1, 0.6, 0.3])
print(f"H(p) = {entropy(p):.4f} nats = {entropy(p) / np.log(2):.4f} bits")
print(f"H(uniform over 3) = {entropy(np.ones(3) / 3):.4f} = log 3 = {np.log(3):.4f}")
print(f"H(p, q) = {cross_entropy(p, q):.4f}")
print(f"KL(p||q) = {kl(p, q):.4f},  KL(q||p) = {kl(q, p):.4f},  KL(p||p) = {kl(p, p):.4f}")

# Log loss is the average cross-entropy between one-hot labels
# and predictions.
rng = np.random.default_rng(0)
y = rng.integers(0, 2, size=8)
# a model's P(y = 1)
prob1 = np.clip(rng.random(8), 0.05, 0.95)
log_loss = -np.mean(y * np.log(prob1) + (1 - y) * np.log(1 - prob1))
per_example = [cross_entropy([1 - t, t], [1 - s, s]) for t, s in zip(y, prob1)]
print(f"log loss = {log_loss:.4f}, mean cross-entropy = {np.mean(per_example):.4f}")
