"""Deterministic helpers for assumption-driven projections (CPI indexing, fixed growth)
and the linear trend used for egg productivity. Statistical models live in models.py."""

import numpy as np
from sklearn.linear_model import LinearRegression


def compound_by_cpi(df, cols, after_year, cpi_col="cpi"):
    """For rows with year > after_year, set each column to last year's value × (1 + CPI/100).

    `df` must be sorted by year and contain a CPI column (in %).
    """
    out = df.reset_index(drop=True).copy()
    for col in cols:
        for i in range(1, len(out)):
            if out.loc[i, "year"] > after_year:
                out.loc[i, col] = out.loc[i - 1, col] * (1 + out.loc[i, cpi_col] / 100)
    return out


def project_with_cpi(base_values, years, cpi):
    """Grow `base_values` (scalar or array) year by year with CPI. Returns one array per year."""
    values = np.asarray(base_values, dtype=float)
    out = []
    for y in years:
        rate = cpi.loc[cpi["year"] == y, "cpi"].values[0] / 100
        values = values * (1 + rate)
        out.append(values)
    return out


def grow_at_rate(df, col, base_year, rate):
    """For years after base_year, compound the base_year value at a fixed annual rate."""
    out = df.copy()
    value = out.loc[out["year"] == base_year, col].values[0]
    for idx in out.index[out["year"] > base_year]:
        value = value * (1 + rate)
        out.loc[idx, col] = value
    return out


def linear_trend_forecast(years, values, future_years):
    """Fit value = a + b·t (t = years since the first year) and predict future years."""
    years = np.asarray(years)
    t = (years - years.min()).reshape(-1, 1)
    model = LinearRegression().fit(t, np.asarray(values))
    t_future = np.asarray(future_years) - years.min()
    return model.intercept_ + model.coef_[0] * t_future
