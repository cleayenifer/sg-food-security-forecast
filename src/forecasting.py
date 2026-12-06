"""Reusable forecasting helpers shared by the domain modules."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from . import config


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


def stochastic_growth_forecast(years, values, end_year, rng,
                               vol_scale=config.VOLATILITY_SCALE,
                               reversion=config.TREND_REVERSION):
    """Random-walk growth model for short, volatile series.

    Each year: next = current × (1 + shock), shock ~ N(mean growth, vol_scale × std growth),
    then pulled `reversion` of the way towards the historical linear trend. Floors at 0.
    Pass a shared `np.random.RandomState` to reproduce a sequence of draws.
    """
    years = np.asarray(years)
    y = np.asarray(values, dtype=float)
    trend = np.poly1d(np.polyfit(years, y, 1))
    growth = np.diff(y) / y[:-1]
    growth = growth[~np.isnan(growth)]
    mu, sigma = np.mean(growth), np.std(growth) * vol_scale

    future_years = np.arange(years[-1] + 1, end_year + 1)
    forecast, current = [], y[-1]
    for yr in future_years:
        next_val = current * (1 + rng.normal(mu, sigma))
        next_val += reversion * (trend(yr) - next_val)
        forecast.append(max(next_val, 0))
        current = next_val
    return future_years, np.array(forecast)


def append_forecast(history, future_years, values, col):
    """Stack a forecast under the historical frame."""
    return pd.concat([history, pd.DataFrame({"year": future_years, col: values})], ignore_index=True)
