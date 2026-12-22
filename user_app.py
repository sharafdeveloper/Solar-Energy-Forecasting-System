"""Simple screen for a normal user."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_loader import load_data
from solvers import qr
from forecast_model import design_matrix, years_since_start

LOSSES = 0.14  # dust, heat, wiring, inverter

st.set_page_config(page_title="Solar Calculator Karachi")
st.title("☀️ Solar Calculator, Karachi")
st.write("Apni details likhein aur dekhein ke solar se kitni bijli banegi.")

panels = st.number_input("1. Kitni solar plates?", 1, 200, 10)
watts = st.number_input("2. Aik plate kitne watt ki hai?", 100, 800, 550, step=10)
usage = st.number_input("3. Mahine mein kitne units use hote hain?", 1, 100000, 600)
rate = st.number_input("4. Aik unit ki qeemat (Rs)", 1.0, 200.0, 50.0)

if st.button("Calculate karein", type="primary"):
    data = load_data("data/karachi.csv")
    coef = qr(design_matrix(years_since_start(data.index), 3), data["irradiance"].to_numpy())

    dates = pd.date_range("2027-01-01", "2027-12-31")
    t = ((dates - pd.Timestamp(2015, 1, 1)).days.to_numpy()) / 365.25
    size = panels * watts / 1000  # system size in kW
    daily = design_matrix(t, 3) @ coef * size * (1 - LOSSES)
    monthly = pd.Series(daily, index=dates).resample("MS").sum()
    savings = np.minimum(monthly, usage) * rate  # only units you would have bought

    st.subheader("Aap ka result (2027 ka andaza)")
    a, b, c = st.columns(3)
    a.metric("System size", f"{size:.2f} kW")
    b.metric("Units har mahine", f"{monthly.mean():,.0f}")
    c.metric("Bachat har mahine", f"Rs {savings.mean():,.0f}")
    st.metric("Saal ki total bachat", f"Rs {savings.sum():,.0f}")

    covered = 100 * np.minimum(monthly, usage).sum() / (usage * 12)
    st.success(f"Solar aap ki zaroorat ka taqreeban {covered:.0f}% poora karega.")

    names = monthly.index.strftime("%b")
    fig = go.Figure([go.Bar(x=names, y=monthly, name="Solar units"),
                     go.Scatter(x=names, y=[usage] * 12, name="Aap ka use")])
    fig.update_layout(yaxis_title="Units (kWh)")
    st.plotly_chart(fig)
    st.caption("Yeh andaza hai. Extra units ki qeemat is bachat mein shamil nahi.")