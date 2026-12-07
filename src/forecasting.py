"""Deterministic helpers for assumption-driven projections (CPI indexing). Statistical
models live in models.py."""

import numpy as np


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
