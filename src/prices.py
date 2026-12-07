"""Import costs, and the value of local production (used for the price regression spec)."""

import pandas as pd

from . import config
from .forecasting import project_with_cpi

IMPORT_COLS = ["import cost (hen shell eggs)", "import cost (seafood)", "import cost (veg)"]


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
