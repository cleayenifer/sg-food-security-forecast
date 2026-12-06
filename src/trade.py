"""Food waste, imports and exports forecasts."""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from . import config
from .forecasting import stochastic_growth_forecast


# ---------------------------------------------------------------- food waste
def forecast_food_waste(history, end_year=config.FORECAST_END,
                        protein_share=config.PROTEIN_WASTE_SHARE, fibre_share=config.FIBRE_WASTE_SHARE):
    """OLS linear trend on total food waste, split into protein and fibre waste by fixed shares."""
    col = "Total Food Waste (Tonnes)"
    t = np.arange(len(history))
    model = sm.OLS(history[col].values, sm.add_constant(t)).fit()
    years = list(range(int(history["year"].max()) + 1, end_year + 1))
    t_future = np.arange(len(history), len(history) + len(years))
    fc = pd.DataFrame({"year": years, col: model.predict(sm.add_constant(t_future))})

    out = pd.concat([history[["year", col]], fc], ignore_index=True)
    out["Protein Waste (Tonnes)"] = out[col] * protein_share
    out["Fibre Waste (Tonnes)"] = out[col] * fibre_share
    return out


# ---------------------------------------------------------------- imports
def forecast_protein_imports(history, end_year=config.FORECAST_END, seed=config.RANDOM_SEED):
    """Stochastic growth forecast of egg and seafood imports; total protein in tonnes.
    Eggs are drawn first, then seafood, from the same random stream."""
    rng = np.random.RandomState(seed)
    years = history["year"].values
    fut, egg = stochastic_growth_forecast(years, history["Egg - Import (million pcs)"].values, end_year, rng)
    _, sea = stochastic_growth_forecast(years, history["Seafood - Import (tonnes)"].values, end_year, rng)
    df = pd.DataFrame({
        "year": np.concatenate([years, fut]),
        "Egg - Import (million pcs)": np.concatenate([history["Egg - Import (million pcs)"], egg]),
        "Seafood - Import (tonnes)": np.concatenate([history["Seafood - Import (tonnes)"], sea]),
    })
    df["Protein - Import (tonnes)"] = (df["Egg - Import (million pcs)"] * 1_000_000 * config.EGG_WEIGHT_TONNES
                                       + df["Seafood - Import (tonnes)"]).round(0).astype(int)
    return df


def veg_share_of_veg_fruit_imports(veg_fruit):
    """Average share of vegetables in combined vegetable + fruit imports."""
    veg = veg_fruit["Veg Imports (thousand tonnes)"]
    return (veg / (veg + veg_fruit["Fruit Imports (thousand tonnes)"])).mean()


def forecast_fibre_imports(veg_fruit, end_year=config.FORECAST_END, seed=config.RANDOM_SEED):
    """Stochastic growth forecast of vegetable imports (tonnes)."""
    col = "Fibre - Import (tonnes)"
    hist = pd.DataFrame({"year": veg_fruit["year"], col: veg_fruit["Veg Imports (thousand tonnes)"] * 1000})
    fut, fc = stochastic_growth_forecast(hist["year"].values, hist[col].values, end_year,
                                         np.random.RandomState(seed))
    out = pd.concat([hist, pd.DataFrame({"year": fut, col: fc})])
    out[col] = out[col].round(0).astype(int)
    return out


# ---------------------------------------------------------------- exports
def forecast_fibre_exports(monthly, veg_share, end_year=config.FORECAST_END):
    """Seasonal auto-ARIMA (m=12) on monthly veg & fruit exports, summed to years, then scaled
    by the vegetable share of imports. Returns (annual frame, monthly forecast series)."""
    import pmdarima as pm

    model = pm.auto_arima(monthly["Vegetables & Fruit"], seasonal=True, m=12, trace=False,
                          error_action="ignore", suppress_warnings=True, stepwise=True)
    last = monthly.index[-1]
    n = (end_year - last.year) * 12 + (12 - last.month)
    idx = pd.date_range(last + pd.offsets.MonthBegin(1), periods=n, freq="MS")
    fc = pd.Series(np.asarray(model.predict(n_periods=n)), index=idx)

    combined = pd.concat([monthly[["Vegetables & Fruit"]], fc.to_frame("Vegetables & Fruit")])
    annual = combined.groupby(combined.index.year)["Vegetables & Fruit"].sum().reset_index()
    annual.columns = ["year", "Vegetables & Fruit"]
    annual["Vegetables & Fruit"] = annual["Vegetables & Fruit"].round(0).astype(int)
    annual["Fibre - Export (tonnes)"] = (veg_share * annual["Vegetables & Fruit"]).round(0).astype(int)
    return annual, fc


def forecast_seafood_exports(seafood_exp, end_year=config.FORECAST_END):
    """Auto-ARIMA on log seafood export volume. Returns (annual frame, forecast series)."""
    import pmdarima as pm

    s = seafood_exp.copy()
    s.index = pd.to_datetime(s["year"].astype(str), format="%Y")
    y = s["Seafood Export Volume"].astype(float)
    n = end_year - y.index[-1].year
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pm.auto_arima(np.log(y), seasonal=False, stepwise=True, suppress_warnings=True)
    fc = pd.Series(np.exp(np.asarray(model.predict(n_periods=n))),
                   index=pd.date_range(y.index[-1] + pd.offsets.YearBegin(1), periods=n, freq="YS"))
    out = pd.DataFrame({"year": np.concatenate([y.index.year, fc.index.year]),
                        "Seafood Export Volume": np.concatenate([y.values, fc.values])})
    out["Seafood Export Volume"] = out["Seafood Export Volume"].round(0).astype(int)
    return out, fc


def forecast_egg_exports(history, end_year=config.FORECAST_END, seed=config.RANDOM_SEED):
    """Stochastic growth forecast of egg exports (pieces)."""
    col = "Egg - Export (pcs)"
    fut, fc = stochastic_growth_forecast(history["year"].values, history[col].values, end_year,
                                         np.random.RandomState(seed))
    out = pd.concat([history[["year", col]], pd.DataFrame({"year": fut, col: fc})])
    out[col] = out[col].round(0).astype(int)
    return out


def protein_exports(seafood_fc, egg_fc):
    """Seafood exports (tonnes) and egg exports (pcs) for the years covered by egg exports."""
    return seafood_fc.merge(egg_fc, on="year", how="right")
