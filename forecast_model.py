"""Module 2: the forecasting model."""
import numpy as np


def years_since_start(dates):
    return (dates - dates[0].replace(year=2015, month=1, day=1)).days.to_numpy() / 365.25


def design_matrix(t, harmonics, degree=1):
    # trend terms (t scaled to keep numbers small) + yearly sine/cosine terms
    cols = [(t / 10) ** p for p in range(degree + 1)]
    for k in range(1, harmonics + 1):
        cols += [np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)]
    return np.column_stack(cols)