"""One dashboard: a simple calculator for users and a numerical analysis section."""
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
st.title("☀️ Solar Energy Forecasting System for Karachi")

LOSSES = 0.14


@st.cache_data
def get_data(path):
    return load_data(path)


def chart(traces, ytitle):
    fig = go.Figure(traces)
    fig.update_layout(yaxis_title=ytitle, height=420)
    st.plotly_chart(fig)


def user_tab():
    st.write("Apni details likhein aur dekhein ke solar se kitni bijli banegi.")
    a, b = st.columns(2)
    panels = a.number_input("Kitni solar plates?", 1, 200, 10)
    watts = b.number_input("Aik plate kitne watt ki hai?", 100, 800, 550, step=10)
    usage = a.number_input("Mahine mein kitne units use hote hain?", 1, 100000, 600)
    rate = b.number_input("Aik unit ki qeemat (Rs)", 1.0, 200.0, 50.0)

    data = get_data("data/karachi.csv")
    coef = qr(design_matrix(years_since_start(data.index), 3), data["irradiance"].to_numpy())
    dates = pd.date_range("2027-01-01", "2027-12-31")
    t = (dates - pd.Timestamp(2015, 1, 1)).days.to_numpy() / 365.25
    size = panels * watts / 1000
    daily = design_matrix(t, 3) @ coef * size * (1 - LOSSES)
    monthly = pd.Series(daily, index=dates).resample("MS").sum()
    savings = np.minimum(monthly, usage) * rate

    st.subheader("Aap ka result (2027 ka andaza)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("System size", f"{size:.2f} kW")
    c2.metric("Units har mahine", f"{monthly.mean():,.0f}")
    c3.metric("Bachat har mahine", f"Rs {savings.mean():,.0f}")
    c4.metric("Saal ki bachat", f"Rs {savings.sum():,.0f}")
    covered = 100 * np.minimum(monthly, usage).sum() / (usage * 12)
    st.success(f"Solar aap ki zaroorat ka taqreeban {covered:.0f}% poora karega.")
    names = monthly.index.strftime("%b")
    chart([go.Bar(x=names, y=monthly, name="Solar units"),
           go.Scatter(x=names, y=[usage] * 12, name="Aap ka use")], "Units (kWh)")
    st.caption("Yeh andaza hai. Extra units ki qeemat is bachat mein shamil nahi.")


def na_tab():
    with st.expander("Settings", expanded=True):
        upload = st.file_uploader("NASA POWER CSV (optional)", type="csv")
        c1, c2, c3 = st.columns(3)
        harmonics = c1.slider("Fourier harmonics", 1, 5, 3)
        degree = c1.slider("Trend degree", 0, 3, 1)
        solver = c1.selectbox("Linear solver", ["QR", "Gaussian", "LU", "Cholesky"])
        first = c2.date_input("Forecast from", pd.Timestamp(2027, 1, 1))
        last = c2.date_input("Forecast to", pd.Timestamp(2027, 12, 31))
        method = c2.selectbox("Integration rule", ["Simpson 1/3", "Simpson 3/8", "Trapezoidal"])
        area = c3.number_input("Panel area (m²)", 1.0, 10000.0, 20.0)
        efficiency = c3.slider("Panel efficiency (%)", 5, 30, 20) / 100
        losses = c3.slider("System losses (%)", 0, 40, 14) / 100
        rate = c3.number_input("Electricity rate (PKR/kWh)", 0.0, 500.0, 50.0, key="na_rate")
        finder = c3.selectbox("Root-finding method", ["Newton-Raphson", "Secant", "Bisection"])

    if last <= first:
        st.error("The end date must be after the start date.")
        return

    path = "data/karachi.csv"
    if upload:
        path = "data/uploaded.csv"
        with open(path, "wb") as f:
            f.write(upload.getvalue())
    data = get_data(path)
    train, test = split_data(data)

    def fit(frame, h, d):
        keep = frame["irradiance"].notna().to_numpy()
        X = design_matrix(years_since_start(frame.index), h, d)[keep]
        y = frame["irradiance"].to_numpy()[keep]
        if solver == "QR":
            return X, qr(X, y)
        func = {"Gaussian": gaussian, "LU": lu, "Cholesky": cholesky}[solver]
        return X, func(X.T @ X, X.T @ y)

    X, coef = fit(data, harmonics, degree)
    origin = (pd.Timestamp(first) - pd.Timestamp(2015, 1, 1)).days
    factor = area * efficiency * (1 - losses)

    def power(day):
        t = np.atleast_1d((origin + day) / 365.25)
        value = design_matrix(t, harmonics, degree) @ coef * factor
        return value if np.ndim(day) else value[0]

    length = (last - first).days + 1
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
        n = 6 * max(1, length // 6)
        x = np.linspace(0, length, n + 1)
        rule = {"Trapezoidal": trapezoidal, "Simpson 1/3": simpson13,
                "Simpson 3/8": simpson38}[method]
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
            e = actual - design_matrix(years_since_start(test.index), h, d) @ c
            results.append({"Model": name, "MAE": np.nanmean(np.abs(e)),
                            "RMSE": np.sqrt(np.nanmean(e**2)),
                            "MAPE %": 100 * np.nanmean(np.abs(e / actual))})
        st.dataframe(pd.DataFrame(results).set_index("Model").round(4))
        st.write(f"Condition number of current normal equations: "
                 f"{condition_number(X.T @ X):,.2f}")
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


first_tab, second_tab = st.tabs(["☀️ Solar Calculator", "🔬 Numerical Analysis"])
with first_tab:
    user_tab()
with second_tab:
    na_tab()