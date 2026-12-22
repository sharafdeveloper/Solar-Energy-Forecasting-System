"""Module 1: Runge's phenomenon, polynomial vs cubic spline."""
import numpy as np
import matplotlib.pyplot as plt
from interpolation import lagrange, cubic_spline


def runge(x):
    return 1 / (1 + 25 * x**2)


t = np.linspace(-1, 1, 500)
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)

for ax, n in zip(axes, (5, 11, 15)):
    x = np.linspace(-1, 1, n)  # equally spaced points
    y = runge(x)
    poly = np.array([lagrange(x, y, v) for v in t])
    spline = np.array([cubic_spline(x, y, v) for v in t])

    print(f"{n:2d} points: max error  polynomial = {np.max(np.abs(poly - runge(t))):.4f}"
          f"   spline = {np.max(np.abs(spline - runge(t))):.4f}")

    ax.plot(t, runge(t), "k", label="True function")
    ax.plot(t, poly, label="Lagrange polynomial")
    ax.plot(t, spline, "--", label="Cubic spline")
    ax.plot(x, y, "ko")
    ax.set_title(f"{n} points (degree {n - 1})")
    ax.set_ylim(-1, 2)

axes[0].legend()
plt.tight_layout()
plt.savefig("runge.png", dpi=150)
plt.show()