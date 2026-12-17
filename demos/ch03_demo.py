"""Chapter 3 demonstrations: Listings 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 3.16.

Generated from the chapter, so it matches the printed code.
Printed numbers match the book's, except timings.
Run it from the folder that contains demos/ and tinyml/:
    python demos/ch03_demo.py
"""
import os
import sys

# Make tinyml, in the folder above demos/, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 3.1 ----
import numpy as np

from tinyml.data import make_churn
from tinyml.preprocessing import train_test_split

table, y = make_churn(n=5000, seed=0)
train, test, y_train, y_test = train_test_split(table, y, test_size=0.2,
                                                seed=0, stratify=True)
# The test set is now locked away. Everything below uses the
# training set.
fit, val, y_fit, y_val = train_test_split(train, y_train, test_size=0.2,
                                          seed=1, stratify=True)

print("columns:", ", ".join(train))
for name, labels in [("train", y_train), ("  fit", y_fit), ("  val", y_val),
                     ("test", y_test)]:
    print(f"{name:<6} {len(labels):5d} rows, churn rate {labels.mean():.3f}")


# ---- Listing 3.2 ----
def describe(table, columns):
    """Prints a one-line numeric summary of each column, ignoring NaNs."""
    header = ["missing", "min", "25%", "median", "mean", "75%", "max"]
    print(f"{'column':<16}" + "".join(f"{h:>9}" for h in header))
    for name in columns:
        values = table[name]
        present = values[~np.isnan(values)]
        q1, median, q3 = np.percentile(present, [25, 50, 75])
        stats = [present.min(), q1, median, present.mean(), q3, present.max()]
        missing = f"{np.isnan(values).mean():.1%}"
        print(f"{name:<16}{missing:>9}" + "".join(f"{s:9.1f}" for s in stats))


NUMERIC = ["tenure_months", "monthly_charges", "total_charges",
           "support_calls", "age"]
describe(train, NUMERIC)


# ---- Listing 3.3 ----
def text_histogram(values, bins=8, width=40):
    """Prints a histogram as rows of '#' characters, one row per bin."""
    values = values[~np.isnan(values)]
    counts, edges = np.histogram(values, bins=bins)
    for count, low, high in zip(counts, edges[:-1], edges[1:]):
        bar = "#" * round(width * count / counts.max())
        print(f"{low:6.1f} to {high:5.1f} | {bar} {count}")


def rate_by_group(column, labels):
    """Prints the size and churn rate of each value of a categorical column."""
    for value in np.unique(column):
        members = column == value
        print(f"  {value:<15} n={members.sum():5d}   "
              f"churn rate {labels[members].mean():.3f}")


print("tenure_months")
text_histogram(train["tenure_months"])
for name in ["contract", "payment_method"]:
    print(name)
    rate_by_group(train[name], y_train)


# ---- Listing 3.4 ----
# corrcoef cannot skip NaNs
complete = ~np.isnan(train["total_charges"])
M = np.column_stack([train[c][complete] for c in NUMERIC] + [y_train[complete]])
R = np.corrcoef(M, rowvar=False)
names = ["tenure", "monthly", "total", "calls", "age", "churned"]
print(" " * 9 + "".join(f"{n:>9}" for n in names))
for name, row in zip(names, R):
    print(f"{name:<9}" + "".join(f"{r:9.2f}" for r in row))


# ---- Listing 3.5 ----
tenure = train["tenure_months"]
missing = np.isnan(train["total_charges"])
print(f"total_charges missing overall: {missing.mean():.3f}")
for label, rows in [("tenure <= 2", tenure <= 2), ("tenure  > 2", tenure > 2)]:
    print(f"  {label}: n={rows.sum():4d}, missing rate {missing[rows].mean():.3f}")
print(f"churn rate when missing:  {y_train[missing].mean():.3f}")
print(f"churn rate when present:  {y_train[~missing].mean():.3f}")


# ---- Listing 3.6 ----
def iqr_fences(values, k=1.5):
    """Tukey's fences: values outside [Q1 - k*IQR, Q3 + k*IQR] are flagged."""
    q1, q3 = np.nanpercentile(values, [25, 75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


for name in ["total_charges", "support_calls", "age"]:
    values = train[name]
    low, high = iqr_fences(values)
    flagged = (values < low) | (values > high)
    print(f"{name:<14} fences [{low:8.1f}, {high:7.1f}]  flagged {flagged.sum():4d}")

# Simulate data-entry errors: 1% of ages typed with an extra
# digit (45 -> 450).
ages = train["age"].copy()
typos = np.random.default_rng(0).choice(len(ages), size=40, replace=False)
ages[typos] *= 10
for label, a in [("clean", train["age"]), ("typos", ages)]:
    q1, q3 = np.percentile(a, [25, 75])
    print(f"{label}: mean {a.mean():5.1f}  std {a.std():5.1f}  "
          f"median {np.median(a):4.1f}  IQR {q3 - q1:4.1f}")


# ---- Listing 3.7 ----
# Does total_charges add anything beyond tenure and
# monthly_charges?
present = ~np.isnan(train["total_charges"])
ratio = (train["total_charges"] / (train["tenure_months"]
                                   * train["monthly_charges"]))[present]
print(f"total / (tenure * monthly): mean {ratio.mean():.3f}, std {ratio.std():.3f}")

# Churn by binned tenure: is the relationship a straight line?
edges = [1, 4, 13, 25, 49, 73]
bins = np.digitize(train["tenure_months"], edges) - 1
for b in range(len(edges) - 1):
    rows = bins == b
    print(f"tenure {edges[b]:2d}-{edges[b + 1] - 1:2d}: n={rows.sum():4d}, "
          f"churn {y_train[rows].mean():.3f}")

# Do support calls matter more on month-to-month contracts?
m2m = train["contract"] == "month-to-month"
many = train["support_calls"] >= 4
for label, rows in [("month-to-month, calls < 4", m2m & ~many),
                    ("month-to-month, calls >= 4", m2m & many),
                    ("longer contract, calls < 4", ~m2m & ~many),
                    ("longer contract, calls >= 4", ~m2m & many)]:
    print(f"{label:<28} n={rows.sum():4d}, churn {y_train[rows].mean():.3f}")


# ---- Listing 3.16 ----
tenure = train["tenure_months"]
missing = np.isnan(train["total_charges"])
monthly = train["monthly_charges"]

# Within each tenure stratum, do rows with and without
# total_charges differ?
for label, rows in [("tenure <= 2", tenure <= 2), ("tenure  > 2", tenure > 2)]:
    m, p = rows & missing, rows & ~missing
    print(f"{label}: missing {missing[rows].mean():.3f} | churn "
          f"{y_train[m].mean():.3f} vs {y_train[p].mean():.3f} | monthly "
          f"{monthly[m].mean():5.1f} vs {monthly[p].mean():5.1f}")

# How much would we bill on average? In this simulation, the
# expected total
# is tenure * monthly, which is known for every row, missing or
# not.
expected = tenure * monthly
filled = np.where(missing, np.nanmedian(train["total_charges"]),
                  train["total_charges"])
by_model = np.where(missing, expected, train["total_charges"])
print(f"reference, all rows:       {expected.mean():7.1f}")
print(f"complete cases only:       {np.nanmean(train['total_charges']):7.1f}")
print(f"median imputation:         {filled.mean():7.1f}")
print(f"impute from tenure*monthly:{by_model.mean():7.1f}")
