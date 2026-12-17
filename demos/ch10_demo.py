"""Chapter 10 demonstrations: Listings 10.6, 10.7, 10.9, 10.13.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch10_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 10.6 ----
import numpy as np


def agglomerative(X, linkage="average"):
    """Naive agglomerative clustering. Starts with every point in its own
    cluster and repeatedly merges the closest pair. Returns the merges as
    (members of A, members of B, distance). O(n^3): for small data only."""
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    combine = {"single": np.min, "complete": np.max, "average": np.mean}[linkage]
    clusters = [[i] for i in range(len(X))]
    merges = []
    while len(clusters) > 1:
        best = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                d = combine(D[np.ix_(clusters[a], clusters[b])])
                if best is None or d < best[0]:
                    best = (d, a, b)
        d, a, b = best
        merges.append((clusters[a], clusters[b], d))
        clusters = ([c for i, c in enumerate(clusters) if i not in (a, b)]
                    + [clusters[a] + clusters[b]])
    return merges


points = np.array([[0.0, 0.0], [0.3, 0.1], [0.1, 0.4], [3.0, 3.0],
                   [3.2, 3.3], [6.0, 0.0], [6.1, 0.4], [3.1, 1.6]])
for linkage in ["single", "complete"]:
    print(linkage)
    for a, b, d in agglomerative(points, linkage):
        print(f"  merge {sorted(a)} + {sorted(b)} at distance {d:.2f}")


# ---- Listing 10.7 ----
import numpy as np

from tinyml.cluster import KMeans, adjusted_rand_index, silhouette_score, squared_distances


def dbscan(X, eps, min_samples):
    """Density-based clustering. A core point has at least min_samples points
    (itself included) within eps. Clusters grow outward from core points;
    points reachable from no core point are labeled -1, meaning noise."""
    neighbors = [np.flatnonzero(row <= eps ** 2) for row in squared_distances(X, X)]
    core = np.array([len(nb) >= min_samples for nb in neighbors])
    labels = np.full(len(X), -1)
    cluster = 0
    for start in np.flatnonzero(core):
        if labels[start] != -1:
            continue
        labels[start], frontier = cluster, [start]
        # breadth-first search over core points
        while frontier:
            point = frontier.pop()
            for nb in neighbors[point]:
                if labels[nb] == -1:
                    labels[nb] = cluster
                    if core[nb]:
                        frontier.append(nb)
        cluster += 1
    return labels


def make_moons(n=400, noise=0.08, seed=0):
    """Two interleaved half-circles, a shape that k-means can't separate."""
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, np.pi, n)
    side = rng.integers(0, 2, n)
    x = np.where(side == 0, np.cos(t), 1 - np.cos(t))
    y = np.where(side == 0, np.sin(t), 0.5 - np.sin(t))
    return np.column_stack([x, y]) + rng.normal(0, noise, (n, 2)), side


X, truth = make_moons()
km_labels = KMeans(n_clusters=2, seed=0).fit(X).labels_
db_labels = dbscan(X, eps=0.2, min_samples=5)
print(f"k-means ARI: {adjusted_rand_index(truth, km_labels):.3f}, "
      f"silhouette {silhouette_score(X, km_labels):.3f}")
print(f"DBSCAN  ARI: {adjusted_rand_index(truth, db_labels):.3f}, "
      f"silhouette {silhouette_score(X, db_labels):.3f}, "
      f"{db_labels.max() + 1} clusters, {np.sum(db_labels == -1)} noise points")


# ---- Listing 10.9 ----
import numpy as np

from tinyml.data import make_churn
from tinyml.decomposition import PCA
from tinyml.preprocessing import TableEncoder, train_test_split

NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "support_calls", "age"]
table, y = make_churn()
X_train, X_test, _, _ = train_test_split(table, y, test_size=0.2, seed=0, stratify=True)

# Corrupt 30 test rows by shuffling total_charges among them.
# Each corrupted
# value is a real customer's value, so every column's
# distribution is unchanged.
rng = np.random.default_rng(1)
n_test = len(X_test["age"])
corrupt = rng.choice(n_test, size=30, replace=False)
original = X_test["total_charges"].copy()
X_test = {name: column.copy() for name, column in X_test.items()}
X_test["total_charges"][corrupt] = X_test["total_charges"][rng.permutation(corrupt)]
is_bad = np.zeros(n_test, dtype=bool)
is_bad[corrupt] = True

encoder = TableEncoder(NUMERIC, []).fit(X_train)
Z_train, Z_test = encoder.transform(X_train), encoder.transform(X_test)

# largest per-feature z-score
z_score = np.abs(Z_test).max(axis=1)
pca = PCA(n_components=4).fit(Z_train)
recon_error = np.sum((Z_test - pca.inverse_transform(pca.transform(Z_test))) ** 2, axis=1)

for name, score in [("max |z|", z_score), ("PCA reconstruction", recon_error)]:
    top = np.argsort(-score)[:30]
    print(f"{name:<19} corrupted rows among the top 30: {is_bad[top].sum():2d} of 30")
# NaN compares False
moved = np.abs(X_test["total_charges"] - original) > 1000
top = np.argsort(-recon_error)[:30]
print(f"corrupted rows whose total moved by over $1,000: {moved.sum()}, "
      f"of which {moved[top].sum()} are in the PCA top 30")


# ---- Listing 10.13 ----
import numpy as np

from tinyml.cluster import KMeans, adjusted_rand_index, squared_distances


def spectral_clustering(X, k, sigma, seed=0):
    """Ng-Jordan-Weiss spectral clustering with a Gaussian affinity."""
    W = np.exp(-squared_distances(X, X) / (2 * sigma ** 2))
    np.fill_diagonal(W, 0.0)
    d = W.sum(axis=1)
    # D^{-1/2} W D^{-1/2}
    M = W / np.sqrt(np.outer(d, d))
    # eigenvalues in ascending order
    _, vectors = np.linalg.eigh(M)
    # the k largest eigenvectors
    U = vectors[:, -k:]
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    return KMeans(n_clusters=k, seed=seed).fit(U).labels_


def make_circles(n=400, noise=0.05, seed=0):
    """A small ring inside a large one."""
    rng = np.random.default_rng(seed)
    ring = rng.integers(0, 2, n)
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = np.where(ring == 0, 1.0, 0.4)
    X = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    return X + rng.normal(0, noise, (n, 2)), ring


X, truth = make_circles()
print(f"k-means  ARI: {adjusted_rand_index(truth, KMeans(2, seed=0).fit(X).labels_):.3f}")
for sigma in [0.05, 0.1, 0.5]:
    labels = spectral_clustering(X, 2, sigma)
    print(f"spectral ARI (sigma={sigma}): {adjusted_rand_index(truth, labels):.3f}")
