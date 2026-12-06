"""Evaluation: error metrics, and rolling-origin backtests with model selection for the
statistically forecast series (the veg regression is tested in veg_regression.py).

Rolling-origin backtest (time-series cross-validation): for each origin, fit on the years up
to the origin only, forecast the next `horizon` years, and score against what happened.
Origins move forward one year at a time. This never lets a model see the future, unlike a
random train/test split.

MASE (mean absolute scaled error) = MAE / in-sample MAE of a one-step naive forecast. It is
comparable across series; < 1 means better than the naive one-step benchmark.
"""

import numpy as np
import pandas as pd

from . import config
from .models import make_model
from .series import SERIES, history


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
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - np.sum((y_true - y_pred) ** 2) / ss_tot) if ss_tot else float("nan")


def mase_scale(y):
    """In-sample MAE of the one-step naive forecast (the MASE denominator)."""
    return float(np.mean(np.abs(np.diff(np.asarray(y, float)))))


def regression_metrics(y_true, y_pred):
    return {"n": len(y_true), "MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred),
            "MAPE (%)": mape(y_true, y_pred), "Bias": bias(y_true, y_pred), "R2": r2(y_true, y_pred)}


# ---------------------------------------------------------------- rolling-origin backtest
def rolling_backtest(years, values, model_name, min_train, horizon, monthly=None):
    """Forecast errors from every origin. Returns a frame of origin, step, year, actual, forecast.
    Raises if the model cannot be fitted at some origin."""
    rows = []
    for i in range(min_train, len(values)):
        h = min(horizon, len(values) - i)
        model = make_model(model_name, monthly=monthly)
        if len(values[:i]) < model.min_obs:
            raise ValueError(f"{model_name} needs ≥{model.min_obs} points, has {i}")
        fc = model.fit(years[:i], values[:i]).forecast(h)
        for s in range(h):
            rows.append({"origin": int(years[i - 1]), "step": s + 1, "year": int(years[i + s]),
                         "actual": values[i + s], "forecast": float(fc[s])})
    return pd.DataFrame(rows)


def backtest_series(name, inputs):
    """Score every candidate model for one series. Returns one row per model."""
    spec = SERIES[name]
    years, values = history(name, inputs)
    scale = mase_scale(values)
    monthly = inputs["fibre_exports_monthly"]["Vegetables & Fruit"]
    rows = []
    for model_name in spec.candidates:
        row = {"series": name, "model": model_name, "original": model_name == spec.original}
        try:
            bt = rolling_backtest(years, values, model_name, spec.min_train, spec.horizon, monthly)
            e = bt["forecast"] - bt["actual"]
            row.update({"n_forecasts": len(bt), "MASE": float(np.mean(np.abs(e)) / scale),
                        "MAE": float(np.mean(np.abs(e))), "MAPE (%)": mape(bt["actual"], bt["forecast"]),
                        "Bias": float(e.mean()), "status": "ok"})
        except Exception as exc:  # model can't be fitted on this little data
            row.update({"n_forecasts": 0, "MASE": np.nan, "MAE": np.nan, "MAPE (%)": np.nan,
                        "Bias": np.nan, "status": f"failed: {type(exc).__name__}"})
        rows.append(row)
    return pd.DataFrame(rows)


def backtest_all(inputs, names=None):
    """Backtest every series (or the given names). Returns one row per series × model."""
    names = names or list(SERIES)
    out = pd.concat([backtest_series(n, inputs) for n in names], ignore_index=True)
    out["n_obs"] = out["series"].map(lambda n: len(history(n, inputs)[0]))
    out["horizon"] = out["series"].map(lambda n: SERIES[n].horizon)
    return out


def select_models(backtest):
    """Lowest-MASE model per series among models that ran at every origin. Ties go to the
    model listed first in the candidates (simpler models are listed first)."""
    ok = backtest[backtest["status"] == "ok"]
    return {s: g.loc[g["MASE"].idxmin(), "model"] for s, g in ok.groupby("series", sort=False)}


def selection_table(backtest):
    """One row per series: original model vs selected model and their MASE."""
    sel = select_models(backtest)
    rows = []
    for name, g in backtest.groupby("series", sort=False):
        g = g.set_index("model")
        orig = SERIES[name].original
        rows.append({
            "series": SERIES[name].label, "obs": int(g["n_obs"].iloc[0]),
            "backtest forecasts": int(g.loc[sel[name], "n_forecasts"]),
            "original model": orig, "original MASE": g["MASE"].get(orig, np.nan),
            "selected model": sel[name], "selected MASE": g.loc[sel[name], "MASE"],
            "naive MASE": g.loc["Naive", "MASE"], "used in final share": SERIES[name].used_in_final,
        })
    return pd.DataFrame(rows)
