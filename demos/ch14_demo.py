"""Chapter 14 demonstrations: Listing 14.5.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch14_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 14.5 ----
import numpy as np


def run_bandit(epsilon, n_arms=10, n_steps=1000, n_runs=500, seed=0):
    """Average reward per step of epsilon-greedy on random Gaussian bandits.

    Each run draws true arm means from N(0, 1). Pulling arm a pays
    N(mean[a], 1). Estimates are sample averages, updated incrementally.
    """
    rng = np.random.default_rng(seed)
    means = rng.normal(size=(n_runs, n_arms))
    estimates = np.zeros((n_runs, n_arms))
    counts = np.zeros((n_runs, n_arms))
    rows = np.arange(n_runs)
    avg_reward, best_share = np.zeros(n_steps), np.zeros(n_steps)
    for t in range(n_steps):
        greedy = estimates.argmax(axis=1)
        random_arm = rng.integers(n_arms, size=n_runs)
        explore = rng.random(n_runs) < epsilon
        arm = np.where(explore, random_arm, greedy)
        reward = rng.normal(means[rows, arm], 1.0)
        counts[rows, arm] += 1
        estimates[rows, arm] += (reward - estimates[rows, arm]) / counts[rows, arm]
        avg_reward[t] = reward.mean()
        best_share[t] = np.mean(arm == means.argmax(axis=1))
    return avg_reward, best_share


for eps in (0.0, 0.01, 0.1):
    reward, best = run_bandit(eps)
    print(f"epsilon={eps:<5} reward(last 100)={reward[-100:].mean():.3f}  "
          f"best arm chosen={best[-100:].mean():.1%}")
