"""Module 2: least squares fitting and forecasting."""
import numpy as np
import matplotlib.pyplot as plt
from data_loader import load_data, split_data
from solvers import gaussian, lu, cholesky, qr, condition_number


def years_since_start(dates):
    return (dates - dates[0].replace(year=2015, month=1, day=1)).days.to_numpy() / 365.25


def design_matrix(t, harmonics, degree=1):
    # trend terms (t scaled to keep numbers small) + yearly sine/cosine terms
    cols = [(t / 10) ** p for p in range(degree + 1)]
    for k in range(1, harmonics + 1):
        cols += [np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)]
    return np.column_stack(cols)


def report(name, actual, predicted):
    e = actual - predicted
    print(f"  {name:22s} MAE = {np.mean(np.abs(e)):.4f}  RMSE = {np.sqrt(np.mean(e**2)):.4f}"
          f"  MAPE = {100 * np.mean(np.abs(e / actual)):.2f}%")


train, test = split_data(load_data("data/karachi.csv"))
y, actual = train["irradiance"].to_numpy(), test["irradiance"].to_numpy()
t, t_test = years_since_start(train.index), years_since_start(test.index)

print("Fourier series + linear trend (test data: 2024-2025)")
for h in range(1, 6):
    X = design_matrix(t, h)
    c = qr(X, y)
    report(f"{h} harmonic(s)", actual, design_matrix(t_test, h) @ c)

print("\nPolynomial only")
for d in (2, 4, 6):
    c = qr(design_matrix(t, 0, d), y)
    report(f"degree {d}", actual, design_matrix(t_test, 0, d) @ c)

X = design_matrix(t, 3)
A, b = X.T @ X, X.T @ y  # normal equations
reference = np.linalg.lstsq(X, y, rcond=None)[0]  # used only for checking
print(f"\nCondition number of normal equations: {condition_number(A):.2f}")
print("Solver check (max difference from NumPy), 3 harmonics:")
for name, c in [("Gaussian", gaussian(A, b)), ("LU", lu(A, b)),
                ("Cholesky", cholesky(A, b)), ("QR", qr(X, y))]:
    print(f"  {name:10s} {np.max(np.abs(c - reference)):.2e}")

plt.figure(figsize=(13, 4))
plt.plot(test.index, actual, label="Actual", alpha=0.6)
plt.plot(test.index, design_matrix(t_test, 3) @ qr(X, y), "r", label="Forecast (3 harmonics)")
plt.ylabel("Irradiance (kWh/m²/day)")
plt.legend()
plt.tight_layout()
plt.savefig("forecast.png", dpi=150)
plt.show()