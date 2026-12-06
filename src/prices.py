"""Cost and sale prices of locally produced food, and import costs."""

import pandas as pd

from . import config
from .forecasting import compound_by_cpi, project_with_cpi

COST_COLS = {
    "eggs": "cost price of locally produced hen shell eggs ($/piece)",
    "seafood": "cost price of locally produced seafood ($/tonne)",
    "veg": "cost price of locally produced veg ($/tonne)",
}
IMPORT_COLS = ["import cost (hen shell eggs)", "import cost (seafood)", "import cost (veg)"]


def local_cost_prices(local_prod):
    """Cost price = value of local production / volume, per category."""
    df = local_prod[["year"]].copy()
    df[COST_COLS["veg"]] = local_prod["value (veg)"] / local_prod["local production of veg"]
    df[COST_COLS["seafood"]] = local_prod["value (seafood)"] / local_prod["local production of seafood"]
    df[COST_COLS["eggs"]] = local_prod["value (hen shell eggs)"] / local_prod["local production of hen shell eggs"]
    return df


def sale_prices(local_prod, cpi, markup=config.MARKUP, last_obs_year=2024):
    """Cost prices (CPI-indexed after last_obs_year) and sale prices = (1 + markup) × cost."""
    cols = [COST_COLS["eggs"], COST_COLS["seafood"], COST_COLS["veg"]]
    df = local_cost_prices(local_prod)[["year"] + cols].dropna()
    df = compound_by_cpi(df.merge(cpi, on="year", how="outer"), cols, last_obs_year)
    df = df[["year"] + cols]
    for cost_col in cols:
        df[cost_col.replace("cost price", "sale price")] = (1 + markup) * df[cost_col]
    return df.dropna().reset_index(drop=True)


def import_costs_annual(import_cost, cpi, end_year=config.FORECAST_END):
    """Average quarterly import costs to annual, then index to CPI up to end_year."""
    annual = import_cost.groupby("year")[IMPORT_COLS].mean().reset_index()
    last_year = int(annual["year"].max())
    years = list(range(last_year + 1, end_year + 1))
    base = annual.loc[annual["year"] == last_year, IMPORT_COLS].values[0]
    rows = [{"year": y, **dict(zip(IMPORT_COLS, v))} for y, v in zip(years, project_with_cpi(base, years, cpi))]
    return pd.concat([annual, pd.DataFrame(rows)], ignore_index=True)


def price_table(import_annual, local_prod):
    """Import costs alongside the value of local production (inputs to the veg regression)."""
    value_cols = ["year", "value (seafood)", "value (veg)", "value (hen shell eggs)"]
    return import_annual.merge(local_prod[value_cols], on="year", how="outer")
