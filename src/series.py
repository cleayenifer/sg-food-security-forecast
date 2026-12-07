"""The time series the model forecasts statistically, with their candidate models and
backtest settings. Each spec turns the raw inputs into (years, values).

Series that come from assumptions (land target, CPI indexing, etc.) are not
here: they are scenarios, not statistical forecasts, and are covered by the sensitivity analysis.
"""

from dataclasses import dataclass, field

import numpy as np

from .models import LONG_SERIES_MODELS, SHORT_SERIES_MODELS


@dataclass
class SeriesSpec:
    name: str
    label: str
    unit: str
    get: callable                      # inputs -> (years, values)
    candidates: list
    min_train: int                     # smallest training window in the rolling backtest
    horizon: int                       # forecast steps scored at each backtest origin
    original: str                      # model used in the original notebook
    integer: bool = False
    used_in_final: bool = True
    notes: str = ""
    extra: dict = field(default_factory=dict)


def _farms(col):
    return lambda d: (d["farms"]["year"].astype(int).values, d["farms"][col].astype(float).values)


def _cols(table, col, scale=1.0):
    return lambda d: (d[table]["year"].astype(int).values, d[table][col].astype(float).values * scale)


def _veg_production(d):
    lp = d["local_prod"][["year", "local production of veg"]].dropna()
    lp = lp[(lp["year"] >= 1991) & (lp["year"] <= 2025)]   # same years as the regression sample
    return lp["year"].astype(int).values, lp["local production of veg"].astype(float).values


def _veg_fruit_exports_annual(d):
    """Annual veg & fruit exports. The last year is partial (Jan–Nov 2025), so it is annualised
    for the annual models; the monthly SARIMA uses the observed months directly."""
    m = d["fibre_exports_monthly"]["Vegetables & Fruit"]
    annual = m.groupby(m.index.year).agg(["sum", "count"])
    values = annual["sum"] * 12 / annual["count"]
    return annual.index.values.astype(int), values.values.astype(float)


SERIES = {s.name: s for s in [
    SeriesSpec("protein_farms", "Protein farms", "farms", _farms("protein farms"),
               SHORT_SERIES_MODELS + ["ARIMA(1,0,0)"], min_train=4, horizon=1,
               original="ARIMA(1,0,0)", integer=True,
               notes="7 yearly points (2019–2025): only 3 one-step backtest forecasts"),
    SeriesSpec("fibre_farms", "Fibre farms", "farms", _farms("fibre farms"),
               SHORT_SERIES_MODELS + ["ARIMA(1,1,0)"], min_train=4, horizon=1,
               original="Prophet", integer=True, used_in_final=False,
               notes="Does not feed the final share. Originally Prophet, which lost the backtest "
                     "(MASE 1.98 vs 0.70 for Naive) and was removed with its dependency"),
    SeriesSpec("food_waste", "Total food waste", "tonnes", _cols("food_waste_hist", "Total Food Waste (Tonnes)"),
               SHORT_SERIES_MODELS, min_train=5, horizon=1, original="LinearTrend"),
    SeriesSpec("seafood_exports", "Seafood exports", "tonnes", _cols("seafood_exports_hist", "Seafood Export Volume"),
               LONG_SERIES_MODELS + ["AutoARIMA(log)"], min_train=12, horizon=3, original="AutoARIMA(log)"),
    SeriesSpec("veg_fruit_exports", "Veg & fruit exports", "tonnes", _veg_fruit_exports_annual,
               LONG_SERIES_MODELS + ["SARIMA(monthly)"], min_train=35, horizon=3, original="SARIMA(monthly)",
               notes="2025 is Jan–Nov only, annualised for the annual models"),
    SeriesSpec("egg_imports", "Egg imports", "million pcs", _cols("protein_imports_hist", "Egg - Import (million pcs)"),
               SHORT_SERIES_MODELS + ["StochasticGrowth"], min_train=3, horizon=1, original="StochasticGrowth",
               notes="5 points: only 2 backtest forecasts, so the choice is close to arbitrary"),
    SeriesSpec("seafood_imports", "Seafood imports", "tonnes", _cols("protein_imports_hist", "Seafood - Import (tonnes)"),
               SHORT_SERIES_MODELS + ["StochasticGrowth"], min_train=3, horizon=1, original="StochasticGrowth",
               notes="5 points: only 2 backtest forecasts"),
    SeriesSpec("veg_imports", "Vegetable imports", "tonnes",
               _cols("veg_fruit_imports_hist", "Veg Imports (thousand tonnes)", 1000),
               SHORT_SERIES_MODELS + ["StochasticGrowth"], min_train=3, horizon=1, original="StochasticGrowth",
               notes="5 points: only 2 backtest forecasts"),
    SeriesSpec("egg_exports", "Egg exports", "pcs", _cols("egg_exports_hist", "Egg - Export (pcs)"),
               SHORT_SERIES_MODELS + ["StochasticGrowth"], min_train=3, horizon=1, original="StochasticGrowth",
               notes="6 points, with a 2019→2020 jump of +118%"),
    SeriesSpec("veg_production", "Local veg production", "tonnes", _veg_production,
               LONG_SERIES_MODELS, min_train=15, horizon=3, original="(regression)",
               notes="Univariate alternative to the cost regression; used when "
                     "config.VEG_PRODUCTION_METHOD = 'series'"),
    SeriesSpec("total_employment", "Total employment", "persons", _cols("employment_hist", "total employment"),
               LONG_SERIES_MODELS, min_train=20, horizon=3, original="LinearTrend"),
    SeriesSpec("agri_employment_share", "Agriculture % of employment", "%",
               _cols("agri_share_hist", "agriculture % of employment"),
               LONG_SERIES_MODELS + ["CAGR(10)"], min_train=20, horizon=3, original="CAGR(10)"),
]}


def history(name, inputs):
    """(years, values) for a series, dropping missing values."""
    years, values = SERIES[name].get(inputs)
    ok = ~np.isnan(values)
    return years[ok], values[ok]
