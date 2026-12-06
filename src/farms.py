"""Number of protein and fibre farms: preparation and forecasts (ARIMA, Prophet)."""

import logging
import warnings

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from . import config


def prepare_farm_counts(farms):
    """Add protein/fibre farm counts and their share of land-based farms."""
    df = farms.copy()
    df["protein farms"] = df["sea-based seafood"] + df["land-based seafood"] + df["hen shell eggs"]
    df["land protein farms"] = df["land-based seafood"] + df["hen shell eggs"]
    df["fibre farms"] = df["vegetables"]
    land_based = df["number of licensed local food farms"] - df["sea-based seafood"]
    df["ratio - land-based protein"] = df["land protein farms"] / land_based
    df["ratio - fibre"] = df["fibre farms"] / land_based
    return df


def forecast_protein_farms(farms, order=(1, 0, 0), n_backcast=5,
                           end_year=config.FORECAST_END, egg_farms=config.EGG_FARMS):
    """AR(1) forecast of protein farms, split into seafood farms and a fixed number of egg farms.

    Note: as in the original notebook, the "backcast" rows are the model's in-sample
    predictions for the last `n_backcast` observed years, relabelled to the years before
    the data starts. They are kept only for continuity and are not used downstream.
    """
    first, last = int(farms["year"].min()), int(farms["year"].max())
    series = pd.Series(farms["protein farms"].tolist(), index=pd.period_range(first, last, freq="Y"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(series, order=order).fit()

    backcast = fit.predict(start=-n_backcast, end=-1).round().astype(int)
    backcast.index = pd.period_range(first - n_backcast, first - 1, freq="Y")
    n_forecast = end_year - last
    forecast = fit.forecast(steps=n_forecast).round().astype(int)
    forecast.index = pd.period_range(last + 1, end_year, freq="Y")

    combined = pd.concat([backcast, series, forecast]).sort_index()
    out = pd.DataFrame({"year": combined.index.year.astype(int),
                        "Number of Protein Farms": combined.values})
    out["Seafood Farms"] = out["Number of Protein Farms"] - egg_farms
    out["Egg Farms"] = egg_farms
    return out


def _prophet_model():
    from prophet import Prophet  # imported lazily: slow import, optional for most functions
    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    logging.getLogger("prophet").setLevel(logging.WARNING)
    return Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)


def forecast_fibre_farms_prophet(farms, backcast_start=2014, end_year=config.FORECAST_END):
    """Prophet trend fitted on observed fibre farm counts, used to backcast and forecast."""
    obs = pd.DataFrame({"year": farms["year"].astype(int), "Number of Fibre Farms": farms["fibre farms"]})
    train = pd.DataFrame({"ds": pd.to_datetime(obs["year"].astype(str), format="%Y"),
                          "y": obs["Number of Fibre Farms"]})
    model = _prophet_model()
    model.fit(train)
    future = pd.DataFrame({"ds": pd.date_range(f"{backcast_start}-01-01", f"{end_year}-01-01", freq="YS")})
    pred = model.predict(future)[["ds", "yhat", "yhat_lower", "yhat_upper"]]
    pred["year"] = pred["ds"].dt.year
    pred["Number of Fibre Farms"] = pred["yhat"].round(0).astype(int)

    outside = pred[(pred["year"] < obs["year"].min()) | (pred["year"] > obs["year"].max())]
    return (pd.concat([outside[["year", "Number of Fibre Farms"]], obs])
            .sort_values("year").reset_index(drop=True))


def forecast_fibre_farms_arima(farms, order=(1, 1, 0), end_year=config.FORECAST_END):
    """ARIMA alternative for fibre farms, with 95% confidence intervals (for comparison)."""
    last = int(farms["year"].max())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ARIMA(farms["fibre farms"].reset_index(drop=True), order=order).fit()
    frame = fit.get_forecast(steps=end_year - last).summary_frame()
    frame["year"] = range(last + 1, end_year + 1)
    return frame[["year", "mean", "mean_ci_lower", "mean_ci_upper"]].reset_index(drop=True)
