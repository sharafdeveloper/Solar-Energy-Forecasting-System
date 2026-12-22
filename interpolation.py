"""Module 1: interpolation methods written from scratch, and their comparison."""
import numpy as np
from data_loader import load_data, split_data


def linear(x, y, t):
    i = min(max(np.searchsorted(x, t) - 1, 0), len(x) - 2)
    return y[i] + (y[i + 1] - y[i]) * (t - x[i]) / (x[i + 1] - x[i])


def lagrange(x, y, t):
    total = 0.0
    for i in range(len(x)):
        term = y[i]
        for j in range(len(x)):
            if i != j:
                term *= (t - x[j]) / (x[i] - x[j])
        total += term
    return total


def newton(x, y, t):
    coef = np.array(y, dtype=float)
    for k in range(1, len(x)):  # divided difference table
        coef[k:] = (coef[k:] - coef[k - 1:-1]) / (x[k:] - x[:-k])
    result = coef[-1]
    for k in range(len(x) - 2, -1, -1):
        result = result * (t - x[k]) + coef[k]
    return result


def cubic_spline(x, y, t):
    """Natural cubic spline; M holds the second derivatives."""
    n = len(x)
    h = np.diff(x)
    a, b, c, d = np.zeros(n), np.ones(n), np.zeros(n), np.zeros(n)
    for i in range(1, n - 1):
        a[i], b[i], c[i] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        d[i] = 6 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    for i in range(1, n):  # Thomas algorithm: forward elimination
        m = a[i] / b[i - 1]
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]
    M = np.zeros(n)
    M[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):  # back substitution
        M[i] = (d[i] - c[i] * M[i + 1]) / b[i]

    i = min(max(np.searchsorted(x, t) - 1, 0), n - 2)
    left, right = x[i + 1] - t, t - x[i]
    return ((M[i] * left**3 + M[i + 1] * right**3) / (6 * h[i])
            + (y[i] / h[i] - M[i] * h[i] / 6) * left
            + (y[i + 1] / h[i] - M[i + 1] * h[i] / 6) * right)


# method name: (function, known points used on each side of a gap)
METHODS = {
    "Linear": (linear, 1),
    "Lagrange": (lagrange, 2),
    "Newton": (newton, 2),
    "Cubic spline": (cubic_spline, 5),
}


def fill_gaps(values, method):
    func, side = METHODS[method]
    values = np.array(values, dtype=float)
    known = np.flatnonzero(~np.isnan(values))
    filled = values.copy()
    for t in np.flatnonzero(np.isnan(values)):
        p = np.searchsorted(known, t)
        near = known[max(p - side, 0):p + side]
        filled[t] = func(near.astype(float), values[near], float(t))
    return filled


def compare(values, gap_length, gaps=100, seed=1):
    values = np.array(values, dtype=float)
    rng = np.random.default_rng(seed)
    # one gap per block, so gaps never touch each other
    block = len(values) // gaps
    starts = [i * block + rng.integers(6, block - gap_length - 6) for i in range(gaps)]
    hidden = np.concatenate([np.arange(s, s + gap_length) for s in starts])
    damaged = values.copy()
    damaged[hidden] = np.nan

    print(f"\nGap length: {gap_length} day(s)")
    for name in METHODS:
        error = fill_gaps(damaged, name)[hidden] - values[hidden]
        print(f"  {name:13s} MAE = {np.mean(np.abs(error)):.4f}"
              f"   RMSE = {np.sqrt(np.mean(error**2)):.4f}")


if __name__ == "__main__":
    train, _ = split_data(load_data("data/karachi.csv"))
    for length in (1, 3, 7):
        compare(train["irradiance"].to_numpy(), length)