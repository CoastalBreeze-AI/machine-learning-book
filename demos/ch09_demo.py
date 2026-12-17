"""Chapter 9 demonstrations: Listings 9.1, 9.6, 9.11.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch09_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 9.1 ----
import numpy as np


def beta_binomial_summary(a, b, k, n):
    """Prior Beta(a, b) on a churn rate theta; k churners among n customers.
    Returns the MLE, MAP, posterior mean, and a 95% credible interval."""
    # conjugacy: still a beta
    post_a, post_b = a + k, b + n - k
    mle = k / n
    map_ = (post_a - 1) / (post_a + post_b - 2)
    mean = post_a / (post_a + post_b)
    # The interval comes from the posterior density evaluated on
    # a fine grid.
    theta = np.linspace(0, 1, 100_001)[1:-1]
    log_density = (post_a - 1) * np.log(theta) + (post_b - 1) * np.log1p(-theta)
    density = np.exp(log_density - log_density.max())
    cdf = np.cumsum(density) / density.sum()
    low, high = theta[np.searchsorted(cdf, 0.025)], theta[np.searchsorted(cdf, 0.975)]
    return mle, map_, mean, low, high


print(f"{'data':>9} {'MLE':>6} {'MAP':>6} {'mean':>6}   95% interval")
for k, n in [(2, 2), (7, 20), (70, 200), (700, 2000)]:
    mle, map_, mean, low, high = beta_binomial_summary(2, 4, k, n)
    print(f"{k:>4}/{n:<4} {mle:6.3f} {map_:6.3f} {mean:6.3f}   [{low:.3f}, {high:.3f}]")


# ---- Listing 9.6 ----
import numpy as np


def log_posterior(theta, a=2, b=4, k=7, n=20):
    """Unnormalized log posterior of a churn rate: Beta(a, b) prior, binomial data."""
    if not 0 < theta < 1:
        return -np.inf
    return (a - 1 + k) * np.log(theta) + (b - 1 + n - k) * np.log(1 - theta)


def metropolis(log_density, start, n_samples, step, seed=0):
    """Random-walk Metropolis: propose a nearby point, and accept it with
    probability min(1, density ratio). Needs the density only up to a constant."""
    rng = np.random.default_rng(seed)
    samples, current, current_lp, accepted = [], start, log_density(start), 0
    for _ in range(n_samples):
        proposal = current + step * rng.normal()
        proposal_lp = log_density(proposal)
        if np.log(rng.random()) < proposal_lp - current_lp:
            current, current_lp = proposal, proposal_lp
            accepted += 1
        samples.append(current)
    return np.array(samples), accepted / n_samples


samples, rate = metropolis(log_posterior, start=0.5, n_samples=20_000, step=0.1)
# discard the burn-in period
kept = samples[2_000:]
print(f"acceptance rate {rate:.2f}")
print(f"MCMC posterior mean {kept.mean():.3f}, 95% interval "
      f"[{np.quantile(kept, 0.025):.3f}, {np.quantile(kept, 0.975):.3f}]")
print(f"exact posterior mean {9 / 26:.3f} (Beta(9, 17))")


# ---- Listing 9.11 ----
import numpy as np


def rbf_kernel(a, b, length_scale=1.0, signal_var=1.0):
    """Squared-exponential covariance between 1-D input arrays a and b."""
    sq_dist = (a[:, None] - b[None, :]) ** 2
    return signal_var * np.exp(-0.5 * sq_dist / length_scale ** 2)


def gp_regression(x_train, y_train, x_test, length_scale, signal_var, noise_var):
    """GP posterior predictive mean and std at x_test, and the log marginal
    likelihood of the training data (Rasmussen and Williams, Algorithm 2.1)."""
    n = len(x_train)
    K = rbf_kernel(x_train, x_train, length_scale, signal_var) + noise_var * np.eye(n)
    # K = L L^T
    L = np.linalg.cholesky(K)
    # K^{-1} y
    weights = np.linalg.solve(L.T, np.linalg.solve(L, y_train))
    K_star = rbf_kernel(x_train, x_test, length_scale, signal_var)
    mean = K_star.T @ weights
    v = np.linalg.solve(L, K_star)
    # variance of f(x*)
    latent_var = signal_var - np.sum(v ** 2, axis=0)
    # add noise for y(x*)
    std = np.sqrt(latent_var + noise_var)
    log_ml = (-0.5 * y_train @ weights - np.sum(np.log(np.diag(L)))
              - n / 2 * np.log(2 * np.pi))
    return mean, std, log_ml


# the same data as Listing 9.7
rng = np.random.default_rng(0)
x_train = np.concatenate([rng.uniform(-1.0, -0.3, 10), rng.uniform(0.3, 1.0, 10)])
y_train = 0.5 * x_train - 0.8 * x_train ** 3 + rng.normal(0, 0.1, 20)
x_test = np.array([-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0])

for ell in [0.1, 0.5, 2.0]:
    _, _, log_ml = gp_regression(x_train, y_train, x_test, ell, 1.0, 0.01)
    print(f"length scale {ell:3.1f}: log marginal likelihood {log_ml:7.2f}")
mean, std, _ = gp_regression(x_train, y_train, x_test, 0.5, 1.0, 0.01)
print(f"{'x':>5} {'mean':>7} {'std':>6}")
for row in zip(x_test, mean, std):
    print("{:5.1f} {:7.3f} {:6.3f}".format(*row))
