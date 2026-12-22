"""Karachi Solar Forecasting System: one dashboard, three tabs."""
import io
import time
from contextlib import redirect_stdout
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_data, split_data
from interpolation import METHODS, fill_gaps, compare, lagrange, cubic_spline
from solvers import gaussian, lu, cholesky, qr, condition_number
from forecast_model import design_matrix, years_since_start
from energy import trapezoidal, simpson13, simpson38, derivative, bisection, secant, newton

LOSSES = 0.14
PROTECTED = [(100, 10.54), (200, 13.01)]
NON_PROTECTED = [(100, 22.44), (200, 28.91), (300, 33.10), (400, 37.99),
                 (500, 40.22), (600, 41.62), (700, 42.76), (float("inf"), 47.69)]
st.set_page_config(page_title="Solar Karachi", page_icon="☀️", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.5rem;max-width:1250px}
.hero{background:linear-gradient(120deg,#f59e0b 0%,#ea580c 60%,#c2410c 100%);padding:1.8rem 2.2rem;
border-radius:20px;margin-bottom:1.2rem;box-shadow:0 8px 24px rgba(234,88,12,.25)}
.hero h1{color:#fff;margin:0;font-size:2.1rem}.hero p{color:#ffedd5;margin:.4rem 0 .8rem}
.chip{display:inline-block;background:rgba(255,255,255,.2);color:#fff;border-radius:20px;
padding:.2rem .9rem;margin-right:.5rem;font-size:.85rem}
[data-baseweb=tab-highlight],[data-baseweb=tab-border]{display:none}
.stTabs [data-baseweb=tab-list]{gap:8px}
.stTabs [data-baseweb=tab]{background:#fff1e0;border-radius:12px;padding:.5rem 1.2rem;font-weight:600;color:#7c2d12}
.stTabs [aria-selected=true]{background:#ea580c;color:#fff}
[data-testid=stMetric]{background:#fff;border:1px solid #fed7aa;border-left:5px solid #ea580c;
border-radius:14px;padding:.9rem 1rem;box-shadow:0 2px 8px rgba(0,0,0,.04)}
[data-testid=stVerticalBlockBorderWrapper]{border-radius:16px;background:#fff}
.badge{display:inline-block;border-radius:20px;padding:.25rem .9rem;font-weight:700;color:#fff}
.green{background:#16a34a}.red{background:#dc2626}
h3{color:#9a3412}
[data-testid=stMetricValue]{font-size:1.6rem}
[data-testid=stMetricValue] *,[data-testid=stMetricLabel] *{white-space:normal !important;overflow:visible !important;text-overflow:clip !important}
</style>""", unsafe_allow_html=True)


@st.cache_data
def get_data(path):
    return load_data(path)


def show(traces, ytitle, log=False):
    fig = go.Figure(traces)
    fig.update_layout(yaxis_title=ytitle, height=380, margin=dict(t=20),
                      legend=dict(orientation="h", y=1.12))
    if log:
        fig.update_yaxes(type="log")
    st.plotly_chart(fig)


def fit(frame, h, d, solver="QR"):
    ok = frame["irradiance"].notna().to_numpy()
    X = design_matrix(years_since_start(frame.index), h, d)[ok]
    y = frame["irradiance"].to_numpy()[ok]
    if solver == "QR":
        return qr(X, y), X
    f = {"Gaussian": gaussian, "LU": lu, "Cholesky": cholesky}[solver]
    return f(X.T @ X, X.T @ y), X


def rate(units, protected):
    """Slab rate (Rs/unit) that applies to the whole bill for this consumption."""
    for limit, value in (PROTECTED if protected else NON_PROTECTED):
        if units <= limit:
            return value
    return PROTECTED[-1][1]


def bill(units, protected):
    return units * rate(units, protected)


data = get_data("data/karachi.csv")
train, test = split_data(data)
st.markdown(f"""<div class="hero"><h1>☀️ Solar Energy Forecasting System</h1>
<p>Forecast solar power, electricity savings and bills for Karachi using numerical analysis methods
written from scratch.</p><span class="chip">📍 Karachi 24.86°N, 67.01°E</span>
<span class="chip">🛰️ NASA POWER {data.index[0].year}–{data.index[-1].year}</span>
<span class="chip">📅 {len(data):,} days of data</span></div>""", unsafe_allow_html=True)

tab_user, tab_tech, tab_info = st.tabs(["☀️ Solar Calculator", "🔬 Technical Analysis",
                                        "📚 Panels and Tariffs"])

# ---------------------------------------------------------------- user tab
with tab_user:
    left, right = st.columns([1, 2], gap="large")
    with left, st.container(border=True):
        st.markdown("### 🏠 Your details")
        panels = st.number_input("Number of solar panels", 1, 200, 10)
        watts = st.selectbox("Power of one panel (watts)",
                             [100, 200, 300, 400, 450, 500, 550, 585, 600, 650, 700], index=6)
        usage = st.number_input("Average monthly usage (units)", 1, 5000, 350)
        peak6 = st.number_input("Highest month in the last 6 months (units)", 1, 5000, 350)
        st.caption("Rates are applied automatically from the official 2026 slabs.")
    protected = max(peak6, usage) <= 200
    size = panels * watts / 1000
    dates = pd.date_range("2027-01-01", "2027-12-31")
    coef, _ = fit(data, 3, 1)
    daily = design_matrix(((dates - pd.Timestamp(2015, 1, 1)).days.to_numpy()) / 365.25, 3, 1) \
        @ coef * size * (1 - LOSSES)
    gen = pd.Series(daily, index=dates).resample("MS").sum()
    before = bill(usage, protected)
    after = gen.apply(lambda g: bill(max(usage - g, 0), protected))
    saving = before - after
    covered = 100 * np.minimum(gen, usage).sum() / (usage * 12)
    with right:
        cls, label = ("green", "Protected customer") if protected else ("red", "Non-protected customer")
        st.markdown(f'<span class="badge {cls}">{label}</span> &nbsp; Your rate: '
                    f'**Rs {rate(usage, protected):.2f} per unit**', unsafe_allow_html=True)
        k = st.columns(3)
        k[0].metric("⚡ System size", f"{size:.2f} kW")
        k[1].metric("🔆 Solar units / month", f"{gen.mean():,.0f}")
        k[2].metric("🧾 Bill before solar", f"Rs {before:,.0f}")
        k = st.columns(3)
        k[0].metric("✅ Bill after solar", f"Rs {after.mean():,.0f}")
        k[1].metric("💰 Savings per month", f"Rs {saving.mean():,.0f}")
        k[2].metric("🎉 Savings per year", f"Rs {saving.sum():,.0f}")
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    names = gen.index.strftime("%b")
    with c1, st.container(border=True):
        st.markdown("**Solar generation vs your usage**")
        show([go.Bar(x=names, y=gen, name="Solar units", marker_color="#f59e0b"),
              go.Scatter(x=names, y=[usage] * 12, name="Your usage", line_color="#7c2d12")], "Units (kWh)")
    with c2, st.container(border=True):
        st.markdown("**Monthly bill, before and after**")
        show([go.Bar(x=names, y=[before] * 12, name="Before", marker_color="#fdba74"),
              go.Bar(x=names, y=after, name="After", marker_color="#16a34a")], "Rs")
    with c3, st.container(border=True):
        st.markdown("**Share of your usage covered**")
        fig = go.Figure(go.Indicator(mode="gauge+number", value=covered, number={"suffix": "%"},
                                     gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#ea580c"}}))
        fig.update_layout(height=300, margin=dict(t=30, b=10))
        st.plotly_chart(fig)
    st.caption("Estimate only: fixed charges, taxes and fuel adjustments are not included, and "
               "surplus units sent to the grid are not counted.")

# ----------------------------------------------------------- technical tab
with tab_tech:
    with st.container(border=True):
        st.markdown("### ⚙️ Model settings")
        k = st.columns(5)
        harmonics = k[0].slider("Fourier harmonics", 1, 5, 3)
        degree = k[1].slider("Trend degree", 0, 3, 1)
        solver = k[2].selectbox("Linear solver", ["QR", "Gaussian", "LU", "Cholesky"])
        method = k[3].selectbox("Integration rule", ["Simpson 1/3", "Simpson 3/8", "Trapezoidal"])
        finder = k[4].selectbox("Root-finding method", ["Newton-Raphson", "Secant", "Bisection"])
        d = st.columns(2)
        first = d[0].date_input("Forecast from", pd.Timestamp(2027, 1, 1))
        last = d[1].date_input("Forecast to", pd.Timestamp(2027, 12, 31))
        st.caption(f"Panel system used here: {size:.2f} kW (set in the Solar Calculator tab).")
    if last <= first:
        st.error("The end date must be after the start date.")
        st.stop()
    coef, X = fit(data, harmonics, degree, solver)
    length = (last - first).days + 1
    origin = (pd.Timestamp(first) - pd.Timestamp(2015, 1, 1)).days
    factor = size * (1 - LOSSES)

    def power(day):
        v = design_matrix(np.atleast_1d((origin + day) / 365.25), harmonics, degree) @ coef * factor
        return v if np.ndim(day) else v[0]

    rules = {"Trapezoidal": trapezoidal, "Simpson 1/3": simpson13, "Simpson 3/8": simpson38}
    sub = st.tabs(["Forecast and energy", "⚖️ Method comparison", "Peaks", "Accuracy",
                   "Interpolation", "Runge"])

    with sub[0]:
        def integrate(rule, n):
            x = np.linspace(0, length, n + 1)
            return rule(power(x), length / n)
        n = 6 * max(1, length // 6)
        total = integrate(rules[method], n)
        a, b = st.columns(2)
        a.metric("Total energy", f"{total:,.0f} kWh")
        b.metric(f"Value at Rs {rate(usage, protected):.2f}/unit", f"Rs {total * rate(usage, protected):,.0f}")
        days = np.arange(length)
        idx = pd.date_range(first, periods=length)
        show([go.Scatter(x=idx, y=power(days), line_color="#ea580c")], "kWh per day")
        fine = trapezoidal(power(np.linspace(0, length, 20001)), length / 20000)
        rows = [{"Intervals": m, **{nm: abs(integrate(r, m) - fine) for nm, r in rules.items()}}
                for m in (6, 12, 24, 48)]
        st.write("Integration error (kWh) against a very fine reference")
        st.dataframe(pd.DataFrame(rows).set_index("Intervals").round(4))

    with sub[1]:
        st.caption("Your choices in the settings above are marked with ★. Everything below compares "
                   "all methods side by side.")
        ok = data["irradiance"].notna().to_numpy()
        y = data["irradiance"].to_numpy()[ok]
        A, rhs = X.T @ X, X.T @ y
        ref = np.linalg.lstsq(X, y, rcond=None)[0]  # used only for checking

        with st.container(border=True):
            st.markdown("### 1. Linear solvers")
            rows = []
            for name in ["Gaussian", "LU", "Cholesky", "QR"]:
                t0 = time.perf_counter()
                c = qr(X, y) if name == "QR" else {"Gaussian": gaussian, "LU": lu,
                                                    "Cholesky": cholesky}[name](A, rhs)
                ms = (time.perf_counter() - t0) * 1000
                rows.append({"Solver": ("★ " if name == solver else "") + name,
                             "Works on": "Data matrix" if name == "QR" else "Normal equations",
                             "Time (ms)": round(ms, 2),
                             "Max error vs NumPy": f"{np.max(np.abs(c - ref)):.2e}"})
            st.dataframe(pd.DataFrame(rows).set_index("Solver"))
            st.write("On this easy problem all four give the same answer. Make the problem harder "
                     "with a high-degree polynomial and the differences appear:")
            deg = st.slider("Stress test: polynomial degree", 2, 14, 8)
            tt = years_since_start(data.index)
            tt = (tt - tt.min()) / (tt.max() - tt.min())
            Xp = np.column_stack([tt**p for p in range(deg + 1)])[ok]
            Ap, rp = Xp.T @ Xp, Xp.T @ y
            refp = np.linalg.lstsq(Xp, y, rcond=None)[0]
            rows = []
            for name in ["Gaussian", "LU", "Cholesky", "QR"]:
                with np.errstate(all="ignore"):
                    try:
                        c = qr(Xp, y) if name == "QR" else {"Gaussian": gaussian, "LU": lu,
                                                             "Cholesky": cholesky}[name](Ap, rp)
                        e = np.max(np.abs(c - refp))
                        shown = f"{e:.2e}" if np.isfinite(e) else "FAILED"
                    except Exception:
                        shown = "FAILED"
                rows.append({"Solver": name, "Max error vs NumPy": shown})
            st.dataframe(pd.DataFrame(rows).set_index("Solver"))
            st.write(f"Condition number of the normal equations: **{condition_number(Ap):,.3e}**. "
                     "The bigger it is, the harder the problem. QR works on the data matrix directly, "
                     "so it usually stays accurate for longer.")

        with st.container(border=True):
            st.markdown("### 2. Integration rules")
            n_int = st.select_slider("Number of intervals", [6, 12, 24, 48, 96, 192], 12)
            rows = []
            for name, r in rules.items():
                t0 = time.perf_counter()
                v = integrate(r, n_int)
                us = (time.perf_counter() - t0) * 1e6
                rows.append({"Rule": ("★ " if name == method else "") + name,
                             "Total energy (kWh)": round(v, 4),
                             "Error vs fine reference (kWh)": f"{abs(v - fine):.2e}",
                             "Time (µs)": round(us)})
            st.dataframe(pd.DataFrame(rows).set_index("Rule"))
            ns = [6, 12, 24, 48, 96, 192]
            show([go.Scatter(x=ns, y=[max(abs(integrate(r, m) - fine), 1e-12) for m in ns],
                             name=nm, mode="lines+markers") for nm, r in rules.items()],
                 "Error (kWh), log scale", log=True)
            st.caption("More intervals means a smaller error. The lines show how fast each rule improves.")

        with st.container(border=True):
            st.markdown("### 3. Root-finding methods (peak days)")

            def sl(x):
                return derivative(power, x)
            gridp = np.arange(0, length, 5.0)
            peaks = [(lo, hi) for lo, hi in zip(gridp[:-1], gridp[1:]) if sl(lo) > 0 > sl(hi)]
            if not peaks:
                st.info("No peak in this period. Choose a longer forecast period.")
            else:
                rows, curves = [], {}
                for pi, (lo, hi) in enumerate(peaks):
                    truth, _ = bisection(sl, lo, hi, tol=1e-10)
                    for name, fn in [("Bisection", lambda h: bisection(sl, lo, hi, history=h)),
                                     ("Secant", lambda h: secant(sl, lo, hi, history=h)),
                                     ("Newton-Raphson", lambda h: newton(sl, (lo + hi) / 2, history=h))]:
                        hist = []
                        t0 = time.perf_counter()
                        root, steps = fn(hist)
                        us = (time.perf_counter() - t0) * 1e6
                        if pi == 0:
                            curves[name] = [max(abs(v - truth), 1e-12) for v in hist]
                        rows.append({"Peak": pi + 1, "Method": ("★ " if name == finder else "") + name,
                                     "Peak date": (pd.Timestamp(first) + pd.Timedelta(days=float(root))
                                                   ).strftime("%d %b"),
                                     "Iterations": steps, "Time (µs)": round(us),
                                     "Error (days)": f"{abs(root - truth):.1e}"})
                st.dataframe(pd.DataFrame(rows).set_index("Peak"))
                show([go.Scatter(x=list(range(1, len(v) + 1)), y=v, name=k, mode="lines+markers")
                      for k, v in curves.items()], "Distance from true peak (days), log scale", log=True)
                st.caption("Newton and Secant reach the answer in a few steps. Bisection is slower "
                           "but always safe.")

    with sub[2]:
        def slope(x):
            return derivative(power, x)
        grid = np.arange(0, length, 5.0)
        rows = []
        for lo, hi in zip(grid[:-1], grid[1:]):
            if slope(lo) > 0 > slope(hi):
                fn = {"Bisection": lambda: bisection(slope, lo, hi),
                      "Secant": lambda: secant(slope, lo, hi),
                      "Newton-Raphson": lambda: newton(slope, (lo + hi) / 2)}[finder]
                root, steps = fn()
                rows.append({"Peak date": (pd.Timestamp(first) + pd.Timedelta(days=float(root))
                                           ).strftime("%d %b %Y"),
                             "kWh/day": round(float(power(root)), 2), "Iterations": steps})
        st.table(pd.DataFrame(rows)) if rows else st.info("No peak in this period.")
        avg = total / length
        crossing = []
        for lo, hi in zip(grid[:-1], grid[1:]):
            if (power(lo) - avg) * (power(hi) - avg) < 0:
                root, _ = bisection(lambda x: power(x) - avg, lo, hi)
                crossing.append((pd.Timestamp(first) + pd.Timedelta(days=float(root))).strftime("%d %b"))
        st.write(f"Output crosses the average ({avg:.2f} kWh/day) on: " + ", ".join(crossing))

    with sub[3]:
        actual = test["irradiance"].to_numpy()
        res = []
        for name, h, dg in [(f"Fourier, {h} harmonic(s)", h, 1) for h in range(1, 6)] + \
                           [(f"Polynomial, degree {q}", 0, q) for q in (2, 4, 6)]:
            c, _ = fit(train, h, dg)
            e = actual - design_matrix(years_since_start(test.index), h, dg) @ c
            res.append({"Model": name, "MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e**2)),
                        "MAPE %": 100 * np.mean(np.abs(e / actual))})
        st.dataframe(pd.DataFrame(res).set_index("Model").round(4))
        st.write(f"Condition number of the normal equations: {condition_number(X.T @ X):,.2f}")
        c, _ = fit(train, harmonics, degree, solver)
        show([go.Scatter(x=test.index, y=actual, name="Actual", opacity=.6),
              go.Scatter(x=test.index, name="Forecast", line_color="red",
                         y=design_matrix(years_since_start(test.index), harmonics, degree) @ c)],
             "kWh/m²/day")

    with sub[4]:
        s = train["irradiance"].to_numpy()[500:540].copy()
        s_hidden = s.copy()
        s_hidden[15:20] = np.nan
        traces = [go.Scatter(y=s, name="Actual", line_color="black")]
        traces += [go.Scatter(y=fill_gaps(s_hidden, m), name=m, mode="lines", line_dash="dash")
                   for m in METHODS]
        show(traces, "kWh/m²/day")
        gap = st.selectbox("Gap length (days)", [1, 3, 7])
        buf = io.StringIO()
        with redirect_stdout(buf):
            compare(train["irradiance"].to_numpy(), gap)
        st.code(buf.getvalue())

    with sub[5]:
        pts = st.slider("Number of points", 5, 21, 11)
        x = np.linspace(-1, 1, pts)
        y = 1 / (1 + 25 * x**2)
        tt = np.linspace(-1, 1, 400)
        show([go.Scatter(x=tt, y=1 / (1 + 25 * tt**2), name="True function"),
              go.Scatter(x=tt, y=[lagrange(x, y, v) for v in tt], name="Lagrange"),
              go.Scatter(x=tt, y=[cubic_spline(x, y, v) for v in tt], name="Cubic spline")], "y")

# ---------------------------------------------------------------- info tab
with tab_info:
    with st.container(border=True):
        st.markdown("### 1. Solar Panels")
        st.write("Panels range from **100W to 700W**. The most common are **550W, 585W and 600W**.")
        st.dataframe(pd.DataFrame({
            "Type": ["Monocrystalline", "Polycrystalline", "Bifacial", "Thin Film"],
            "Characteristics": ["High efficiency, the most common today, higher price",
                                "Cheaper, lower efficiency, older technology",
                                "Also collects light from the back, more output over reflective ground",
                                "Light and flexible, lowest efficiency, needs more area"]
        }).set_index("Type"))
    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True):
        st.markdown("### 2. Protected Customers")
        st.write("Residential customers whose consumption was **200 units or less in every one of the "
                 "last 6 months**.")
        st.table(pd.DataFrame({"Units": ["1 – 100", "101 – 200"],
                               "Base rate (Rs/unit)": [f"{v:.2f}" for _, v in PROTECTED]}))
    with c2, st.container(border=True):
        st.markdown("### 3. Non-Protected Customers")
        st.write("Residential customers whose consumption was **above 200 units in any of the last "
                 "6 months**.")
        st.table(pd.DataFrame({
            "Units": ["1 – 100", "101 – 200", "201 – 300", "301 – 400", "401 – 500", "501 – 600",
                      "601 – 700", "Above 700"],
            "Base rate (Rs/unit)": [f"{v:.2f}" for _, v in NON_PROTECTED]}))
    st.info("These are the 2026 NEPRA base rates. The slab rate that matches your total units is "
            "applied to all of your units. Fixed charges, taxes and quarterly adjustments are billed "
            "separately and are not included. Some reports list the 301–400 slab as high as Rs 39.05, "
            "so check your own bill.")