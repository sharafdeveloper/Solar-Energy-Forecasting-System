"""Module 3: energy, integration, differentiation and root-finding."""
import numpy as np
import pandas as pd
from data_loader import load_data
from solvers import qr
from forecast_model import design_matrix, years_since_start

# Panel settings (change these; the rate is an assumed value)
AREA, EFFICIENCY, LOSSES, RATE = 20.0, 0.20, 0.14, 50.0  # m2, -, -, PKR/kWh
YEAR, HARMONICS = 2027, 3

data = load_data("data/karachi.csv")
coef = qr(design_matrix(years_since_start(data.index), HARMONICS), data["irradiance"].to_numpy())
start = (pd.Timestamp(YEAR, 1, 1) - pd.Timestamp(2015, 1, 1)).days


def power(day):
    """Forecast energy (kWh per day) at a day number counted from 1 January."""
    t = np.atleast_1d((start + day) / 365.25)
    return (design_matrix(t, HARMONICS) @ coef)[0] * AREA * EFFICIENCY * (1 - LOSSES)


def trapezoidal(y, h):
    return h * (y[0] / 2 + y[1:-1].sum() + y[-1] / 2)


def simpson13(y, h):  # intervals must be even
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


def simpson38(y, h):  # intervals must be a multiple of 3
    return 3 * h / 8 * sum(y[i] + 3 * y[i + 1] + 3 * y[i + 2] + y[i + 3]
                           for i in range(0, len(y) - 1, 3))


def derivative(f, x, h=1e-3):  # central difference
    return (f(x + h) - f(x - h)) / (2 * h)


def bisection(f, a, b, tol=1e-6, history=None):
    n = 0
    while b - a > tol:
        m, n = (a + b) / 2, n + 1
        if history is not None:
            history.append(m)
        if f(a) * f(m) <= 0:
            b = m
        else:
            a = m
    return (a + b) / 2, n


def secant(f, a, b, tol=1e-6, history=None):
    for n in range(1, 50):
        a, b = b, b - f(b) * (b - a) / (f(b) - f(a))
        if history is not None:
            history.append(b)
        if abs(b - a) < tol:
            break
    return b, n


def newton(f, x, tol=1e-6, history=None):
    for n in range(1, 50):
        step = f(x) / derivative(f, x)
        x -= step
        if history is not None:
            history.append(x)
        if abs(step) < tol:
            break
    return x, n


def date_of(day):
    return (pd.Timestamp(YEAR, 1, 1) + pd.Timedelta(days=float(day))).strftime("%d %b")


def brackets(f):
    days = np.arange(0, 366, 5)
    return [(a, b) for a, b in zip(days[:-1], days[1:]) if f(a) * f(b) < 0]


if __name__ == "__main__":
    # 1. Yearly energy and savings
    # (1e6 intervals gives a reference value to measure the errors against)
    def integrate(rule, n):
        x = np.linspace(0, 365, n + 1)
        return rule(np.array([power(v) for v in x]), 365 / n)


    fine = np.linspace(0, 365, 100001)
    values = design_matrix((start + fine) / 365.25, HARMONICS) @ coef * AREA * EFFICIENCY * (1 - LOSSES)
    exact = trapezoidal(values, 365 / 100000)
    print(f"Forecast for {YEAR}: {exact:.0f} kWh, savings about PKR {exact * RATE:,.0f}")

    print("\nIntegration error (kWh)")
    print("intervals  trapezoidal  simpson 1/3  simpson 3/8")
    for n in (6, 12, 24, 48):
        errors = [abs(integrate(r, n) - exact) for r in (trapezoidal, simpson13, simpson38)]
        print(f"{n:9d}  " + "  ".join(f"{e:11.4f}" for e in errors))


    # 2. Peak days: the derivative is zero and changes from + to -
    def slope(day):
        return derivative(power, day)


    print("\nPeak days (day number, iterations)")
    for a, b in brackets(slope):
        if slope(a) > 0:
            for name, (root, n) in [("Bisection", bisection(slope, a, b)),
                                    ("Secant", secant(slope, a, b)),
                                    ("Newton", newton(slope, (a + b) / 2))]:
                print(f"  {name:10s} {date_of(root)}  day {root:.3f}  {n} iterations"
                      f"  {power(root):.2f} kWh/day")

    # 3. Days when output crosses a threshold
    threshold = exact / 365
    print(f"\nOutput crosses the yearly average ({threshold:.2f} kWh/day) on:")
    for a, b in brackets(lambda d: power(d) - threshold):
        root, _ = bisection(lambda d: power(d) - threshold, a, b)
        print(f"  {date_of(root)}")