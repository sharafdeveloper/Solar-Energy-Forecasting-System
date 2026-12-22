"""Module 4: Streamlit dashboard."""
import io
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_data, split_data
from interpolation import lagrange, cubic_spline, compare
from solvers import gaussian, lu, cholesky, qr, condition_number
from forecast_model import design_matrix, years_since_start
from energy import trapezoidal, simpson13, simpson38, derivative, bisection, secant, newton

st.set_page_config(page_title="Karachi Solar Forecast", layout="wide")
st.title("Solar Energy Forecasting System for Karachi")

side = st.sidebar
upload = side.file_uploader("NASA POWER CSV (optional)", type="csv")
path = "data/karachi.csv"
if upload:
    path = "data/uploaded.csv"
    with open(path, "wb") as f:
        f.write(upload.getvalue())

harmonics = side.slider("Fourier harmonics", 1, 5, 3)
degree = side.slider("Trend degree", 0, 3, 1)
solver = side.selectbox("Linear solver", ["QR", "Gaussian", "LU", "Cholesky"])
first = side.date_input("Forecast from", pd.Timestamp(2027, 1, 1))
last = side.date_input("Forecast to", pd.Timestamp(2027, 12, 31))
area = side.number_input("Panel area (m²)", 1.0, 10000.0, 20.0)
efficiency = side.slider("Panel efficiency (%)", 5, 30, 20) / 100
losses = side.slider("System losses (%)", 0, 40, 14) / 100
rate = side.number_input("Electricity rate (PKR/kWh)", 0.0, 500.0, 50.0)
method = side.selectbox("Integration rule", ["Simpson 1/3", "Simpson 3/8", "Trapezoidal"])
finder = side.selectbox("Root-finding method", ["Newton-Raphson", "Secant", "Bisection"])

if last <= first:
    st.error("The end date must be after the start date.")
    st.stop()


def fit(frame, h, d):
    X = design_matrix(years_since_start(frame.index), h, d)
    y = frame["irradiance"].dropna()
    X = X[frame["irradiance"].notna().to_numpy()]
    y = y.to_numpy()
    if solver == "QR":
        return X, qr(X, y)
    func = {"Gaussian": gaussian, "LU": lu, "Cholesky": cholesky}[solver]
    return X, func(X.T @ X, X.T @ y)


data = load_data(path)
train, test = split_data(data)
X, coef = fit(data, harmonics, degree)
origin = (pd.Timestamp(first) - pd.Timestamp(2015, 1, 1)).days
factor = area * efficiency * (1 - losses)


def power(day):
    t = np.atleast_1d((origin + day) / 365.25)
    value = design_matrix(t, harmonics, degree) @ coef * factor
    return value if np.ndim(day) else value[0]


def chart(traces, ytitle):
    fig = go.Figure(traces)
    fig.update_layout(yaxis_title=ytitle, height=420)
    st.plotly_chart(fig)


tabs = st.tabs(["Data", "Forecast and energy", "Peaks", "Accuracy", "Runge"])

with tabs[0]:
    st.write(f"{len(data)} days, {int(data['irradiance'].isna().sum())} missing values")
    chart([go.Scatter(x=data.index, y=data["irradiance"])], "kWh/m²/day")
    gap = st.selectbox("Test gap length (days)", [1, 3, 7])
    text = io.StringIO()
    with redirect_stdout(text):
        compare(train["irradiance"].to_numpy(), gap)
    st.code(text.getvalue())

with tabs[1]:
    length = (last - first).days + 1
    n = 6 * max(1, length // 6)  # suits both Simpson rules
    x = np.linspace(0, length, n + 1)
    rule = {"Trapezoidal": trapezoidal, "Simpson 1/3": simpson13, "Simpson 3/8": simpson38}[method]
    total = rule(power(x), length / n)
    a, b = st.columns(2)
    a.metric("Total energy", f"{total:,.0f} kWh")
    b.metric("Estimated savings", f"PKR {total * rate:,.0f}")
    days = np.arange(length)
    dates = pd.date_range(first, periods=length)
    chart([go.Scatter(x=dates, y=power(days))], "kWh per day")
    table = pd.DataFrame({"kWh": power(days)}, index=dates).resample("MS").sum()
    table.index = table.index.strftime("%b %Y")
    st.dataframe(table.round(1))

with tabs[2]:
    def slope(d):
        return derivative(power, d)

    grid = np.arange(0, length, 5)
    rows = []
    for a, b in zip(grid[:-1], grid[1:]):
        if slope(a) > 0 and slope(b) < 0:
            if finder == "Bisection":
                root, steps = bisection(slope, a, b)
            elif finder == "Secant":
                root, steps = secant(slope, a, b)
            else:
                root, steps = newton(slope, (a + b) / 2)
            date = pd.Timestamp(first) + pd.Timedelta(days=float(root))
            rows.append({"Peak date": date.strftime("%d %b %Y"),
                         "kWh/day": round(float(power(root)), 2), "Iterations": steps})
    if rows:
        st.table(pd.DataFrame(rows))
    else:
        st.info("No peak inside this period.")

with tabs[3]:
    actual = test["irradiance"].to_numpy()
    results = []
    models = [(f"Fourier, {h} harmonic(s)", h, 1) for h in range(1, 6)]
    models += [(f"Polynomial, degree {d}", 0, d) for d in (2, 4, 6)]
    for name, h, d in models:
        _, c = fit(train, h, d)
        predicted = design_matrix(years_since_start(test.index), h, d) @ c
        e = actual - predicted
        results.append({"Model": name, "MAE": np.nanmean(np.abs(e)),
                        "RMSE": np.sqrt(np.nanmean(e**2)),
                        "MAPE %": 100 * np.nanmean(np.abs(e / actual))})
    st.dataframe(pd.DataFrame(results).set_index("Model").round(4))
    st.write(f"Condition number of current normal equations: {condition_number(X.T @ X):,.2f}")
    _, c = fit(train, harmonics, degree)
    chart([go.Scatter(x=test.index, y=actual, name="Actual"),
           go.Scatter(x=test.index, name="Forecast",
                      y=design_matrix(years_since_start(test.index), harmonics, degree) @ c)],
          "kWh/m²/day")

with tabs[4]:
    points = st.slider("Number of points", 5, 21, 11)
    x = np.linspace(-1, 1, points)
    y = 1 / (1 + 25 * x**2)
    t = np.linspace(-1, 1, 400)
    chart([go.Scatter(x=t, y=1 / (1 + 25 * t**2), name="True function"),
           go.Scatter(x=t, y=[lagrange(x, y, v) for v in t], name="Lagrange"),
           go.Scatter(x=t, y=[cubic_spline(x, y, v) for v in t], name="Cubic spline")], "y")