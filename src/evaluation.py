"""Evaluation metrics and holdout backtests for the forecasting models.

Most series are short (7 years of farm counts, 8 of food waste), so holdouts are only a few
points long. Treat these numbers as a sanity check, and compare every model with the naive
"last value carried forward" baseline.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA

from .production import veg_regression_predict


# ---------------------------------------------------------------- metrics
def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def mape(y_true, y_pred):
    """Mean absolute percentage error, in %. Ignores points where the actual value is 0."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    nz = y_true != 0
    return float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100)


def bias(y_true, y_pred):
    """Mean error (forecast − actual). Positive means the model over-predicts."""
    return float(np.mean(np.asarray(y_pred, float) - np.asarray(y_true, float)))


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot else float("nan")


def regression_metrics(y_true, y_pred):
    """All metrics for one set of predictions, as a dict."""
    return {"n": len(y_true), "MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred),
            "MAPE (%)": mape(y_true, y_pred), "Bias": bias(y_true, y_pred), "R2": r2(y_true, y_pred)}


# ---------------------------------------------------------------- in-sample fit
def evaluate_veg_regression(features, last_obs_year=2025):
    """In-sample fit of the R regression on the years where all its inputs are observed.

    Returns (metrics dict, frame with year, actual and fitted values).
    """
    fitted = veg_regression_predict(features)
    df = pd.DataFrame({"year": features["year"], "actual": features["local production of veg"],
                       "fitted": fitted})
    df = df[df["year"] <= last_obs_year].dropna().reset_index(drop=True)
    return regression_metrics(df["actual"], df["fitted"]), df


# ---------------------------------------------------------------- holdout backtests
def _quiet_arima_forecast(train, order, steps):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(ARIMA(np.asarray(train, float), order=order).fit().forecast(steps=steps))


def _prophet_forecast(years, values, test_years):
    from .farms import _prophet_model

    model = _prophet_model()
    model.fit(pd.DataFrame({"ds": pd.to_datetime([str(y) for y in years], format="%Y"), "y": values}))
    future = pd.DataFrame({"ds": pd.to_datetime([str(y) for y in test_years], format="%Y")})
    return model.predict(future)["yhat"].values


def _trend_forecast(train, steps):
    t = np.arange(len(train))
    fit = sm.OLS(np.asarray(train, float), sm.add_constant(t)).fit()
    return fit.predict(sm.add_constant(np.arange(len(train), len(train) + steps)))


def _row(series, model, y_test, y_pred):
    m = regression_metrics(y_test, y_pred)
    m.pop("R2")  # not meaningful on 2–3 holdout points
    return {"series": series, "model": model, **m}


def backtest_models(farms, food_waste, seafood_exp, n_test=2):
    """Hold out the last `n_test` years of each series, refit, and score the forecasts.

    `farms` comes from farms.prepare_farm_counts; `food_waste` is the historical table;
    `seafood_exp` is the annual seafood export table.
    """
    rows = []

    # protein farms: AR(1) as used in the model
    y = farms["protein farms"].astype(float).values
    train, test = y[:-n_test], y[-n_test:]
    rows.append(_row("Protein farms", "ARIMA(1,0,0)", test, _quiet_arima_forecast(train, (1, 0, 0), n_test)))
    rows.append(_row("Protein farms", "Naive (last value)", test, np.repeat(train[-1], n_test)))

    # fibre farms: Prophet (used) vs ARIMA(1,1,0) (alternative)
    years = farms["year"].astype(int).values
    y = farms["fibre farms"].astype(float).values
    train, test = y[:-n_test], y[-n_test:]
    rows.append(_row("Fibre farms", "Prophet", test, _prophet_forecast(years[:-n_test], train, years[-n_test:])))
    rows.append(_row("Fibre farms", "ARIMA(1,1,0)", test, _quiet_arima_forecast(train, (1, 1, 0), n_test)))
    rows.append(_row("Fibre farms", "Naive (last value)", test, np.repeat(train[-1], n_test)))

    # food waste: OLS linear trend
    y = food_waste["Total Food Waste (Tonnes)"].astype(float).values
    train, test = y[:-n_test], y[-n_test:]
    rows.append(_row("Food waste", "OLS trend", test, _trend_forecast(train, n_test)))
    rows.append(_row("Food waste", "Naive (last value)", test, np.repeat(train[-1], n_test)))

    # seafood exports: auto-ARIMA on logs
    import pmdarima as pm

    y = seafood_exp["Seafood Export Volume"].astype(float).values
    train, test = y[:-n_test], y[-n_test:]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pm.auto_arima(np.log(train), seasonal=False, stepwise=True, suppress_warnings=True)
    rows.append(_row("Seafood exports", "auto-ARIMA (log)", test, np.exp(np.asarray(model.predict(n_periods=n_test)))))
    rows.append(_row("Seafood exports", "Naive (last value)", test, np.repeat(train[-1], n_test)))

    return pd.DataFrame(rows)
