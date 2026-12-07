"""Regression specifications for local vegetable production, tested out of sample.

Each spec is an OLS regression on a transformed target. Specs with a lagged term are
forecast recursively: each year's prediction becomes the next year's lag, so the backtest
scores genuine multi-year forecasts (given the actual drivers in the test years).

Columns available to the formulas (one row per year):
    y, ly           production (tonnes) and its log
    y_l1, ly_l1     last year's production / log production
    dly             growth in log production (ly − ly_l1)
    agri, lagri     land for fibre farms (km²) and its log; dlagri = yearly change in lagri
    labour, llab    labour cost of veg farms ($) and its log; dllab = yearly change
    lyield          log yield per km² (ly − lagri); lyield_l1 = last year's
    t               years since config.VEG_REGRESSION_T0
    lprice          log price of local veg ($/t = value / volume, 2014–2024)
    lelec           log low-tension electricity tariff (2005 onwards)
    lfund           log committed government budget for agri-food (2014 onwards)

Specs marked as driver tests add one candidate driver to the selected spec. They are kept to
show the driver was tested; none is significant or forecasts better, so none is in the final
model. Land cost could not be tested: only 6 observed years (2018–2023, from a few tenders).
"""

import re
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.stattools import durbin_watson

from . import config
from .evaluation import mape, mase_scale
from .models import make_model

LAG_TERMS = {"y_l1", "ly_l1", "lyield_l1"}


@dataclass
class VegSpec:
    name: str
    formula: str
    target: str                  # "y", "ly", "dly" or "lyield"
    start: int = 1991            # first year of the estimation sample
    description: str = ""
    driver_test: bool = False    # adds one candidate driver, to test it; not a final-model candidate


SPECS = {s.name: s for s in [
    VegSpec("Original (trend × land)", "y ~ t + agri + np.sqrt(labour) + labour + agri:labour + t:agri", "y",
            description="The original specification"),
    VegSpec("Partial adjustment", "y ~ y_l1 + agri + llab", "y",
            description="Production adjusts gradually from last year's level"),
    VegSpec("Log partial adjustment", "ly ~ ly_l1 + lagri + llab", "ly",
            description="As above in logs, so coefficients are elasticities"),
    VegSpec("Log growth", "dly ~ dlagri + dllab", "dly",
            description="Year-on-year growth explained by growth in land and labour"),
    VegSpec("Yield AR(1)", "lyield ~ lyield_l1", "lyield",
            description="Production = land × yield; yield follows its own history (land elasticity fixed at 1)"),
    VegSpec("Yield AR(1) + labour", "lyield ~ lyield_l1 + llab", "lyield",
            description="Yield model with labour affecting yield"),
    VegSpec("Log partial adjustment + price", "ly ~ ly_l1 + lprice", "ly", start=2014, driver_test=True,
            description="Tests the local veg price (data 2014–2024 only)"),
    VegSpec("Log partial adjustment + electricity", "ly ~ ly_l1 + lagri + llab + lelec", "ly", driver_test=True,
            description="Tests the electricity tariff (data from 2005)"),
    VegSpec("Log partial adjustment + funding", "ly ~ ly_l1 + lagri + lfund", "ly", start=2014, driver_test=True,
            description="Tests committed government funding (data from 2014 only)"),
]}


# ---------------------------------------------------------------- data
def prepare(features):
    """Regression variables per year from the veg feature table (see build_veg_features)."""
    d = pd.DataFrame({"year": features["year"].astype(int).values,
                      "y": features["local production of veg"].astype(float).values,
                      "agri": features["land_fibrefarm_sqkm"].astype(float).values,
                      "labour": features["labour cost (veg)"].astype(float).values})
    d["t"] = d["year"] - config.VEG_REGRESSION_T0
    d["lelec"] = np.log(features["LT"].astype(float).values)
    d["lfund"] = np.log(features["committed funding"].astype(float).values)
    with np.errstate(divide="ignore", invalid="ignore"):
        d["lprice"] = np.log(features["value (veg)"].astype(float).values / d["y"].values)
    d = d.sort_values("year").reset_index(drop=True)
    d["ly"], d["lagri"], d["llab"] = np.log(d["y"]), np.log(d["agri"]), np.log(d["labour"])
    d["y_l1"], d["ly_l1"] = d["y"].shift(1), d["ly"].shift(1)
    d["dly"] = d["ly"] - d["ly_l1"]
    d["dlagri"], d["dllab"] = d["lagri"].diff(), d["llab"].diff()
    d["lyield"] = d["ly"] - d["lagri"]
    d["lyield_l1"] = d["lyield"].shift(1)
    return d


def _vars(spec):
    return sorted(set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", spec.formula)) - {"np", "sqrt", "log"})


def fit(spec, data, train_end):
    rows = data[(data["year"] >= spec.start) & (data["year"] <= train_end)].dropna(subset=_vars(spec))
    with warnings.catch_warnings():       # short-sample specs can be rank-deficient at early origins
        warnings.simplefilter("ignore")
        return smf.ols(spec.formula, rows).fit()


# ---------------------------------------------------------------- forecasting
def paths(spec, res, data, origin, years, betas=None, shocks=None):
    """Recursive production forecasts for `years` (consecutive, starting origin+1), from the
    actual production at `origin`. Vectorised over paths:
        betas  (n, k) coefficient draws (default: the point estimates, n = 1)
        shocks (n, h) residual shocks added to the transformed target (default: none)
    Returns an (n, h) array of production in tonnes."""
    d = data.set_index("year")
    years = list(years)
    betas = res.params.values[None, :] if betas is None else np.asarray(betas)
    n, h = betas.shape[0], len(years)
    names = list(res.params.index)
    lag = [nm for nm in names if nm in LAG_TERMS]
    lag_idx = names.index(lag[0]) if lag else None

    rows = d.loc[years].copy()
    for c in LAG_TERMS:
        rows[c] = 0.0                                     # lag enters separately below
    X0 = np.asarray(res._transform_predict_exog(rows.reset_index())[0], dtype=float)   # (h, k)
    base = betas @ X0.T                                   # (n, h): everything except the lag term
    lagri = d["lagri"].reindex([years[0] - 1] + years).values

    prev = np.full(n, float(d.loc[origin, "y"]))
    out = np.empty((n, h))
    for j in range(h):
        pred = base[:, j].copy()
        if lag_idx is not None:
            lag_value = {"y_l1": prev, "ly_l1": np.log(prev), "lyield_l1": np.log(prev) - lagri[j]}[lag[0]]
            pred += betas[:, lag_idx] * lag_value
        if shocks is not None:
            pred += shocks[:, j]
        if spec.target == "y":
            prod = pred
        elif spec.target == "ly":
            prod = np.exp(pred)
        elif spec.target == "dly":
            prod = prev * np.exp(pred)
        else:                                             # lyield
            prod = np.exp(pred + lagri[j + 1])
        prev = np.maximum(prod, 1.0)
        out[:, j] = prev
    return out


def forecast(spec, res, data, origin, years):
    return paths(spec, res, data, origin, years)[0]


def simulate(spec, res, data, origin, years, n, rng):
    """Simulated paths with coefficient uncertainty (multivariate normal draws, restricted to a
    lag coefficient below 1) and AR(1) residuals matching the in-sample autocorrelation."""
    betas = rng.multivariate_normal(res.params.values, res.cov_params().values, size=n)
    lag = [i for i, nm in enumerate(res.params.index) if nm in LAG_TERMS]
    if lag:   # keep only draws where the lag coefficient is < 1 (paths that settle, not explode)
        for _ in range(100):
            bad = betas[:, lag[0]] >= 1
            if not bad.any():
                break
            betas[bad] = rng.multivariate_normal(res.params.values, res.cov_params().values, size=bad.sum())
    phi = float(pd.Series(res.resid).autocorr(1))
    phi = 0.0 if np.isnan(phi) else phi
    sigma = np.sqrt(res.scale * (1 - phi ** 2))
    shocks = np.zeros((n, len(years)))
    prev = np.zeros(n)
    for j in range(len(years)):
        prev = phi * prev + rng.normal(0, sigma, n)
        shocks[:, j] = prev
    return paths(spec, res, data, origin, years, betas, shocks)


# ---------------------------------------------------------------- testing
def rolling_backtest(data, first_origin=2005, last_origin=2022, horizon=3, last_obs_year=2023, specs=None):
    """Rolling-origin backtest of every spec plus naive and damped-trend benchmarks, on the
    same origins and test years. Returns (summary table, detailed forecasts)."""
    specs = specs or list(SPECS)
    obs = data[(data["year"] >= 1991) & (data["year"] <= last_obs_year)]
    rows = []
    for origin in range(first_origin, min(last_origin, last_obs_year - 1) + 1):
        test_years = [y for y in range(origin + 1, origin + horizon + 1) if y <= last_obs_year]
        actual = obs.set_index("year").loc[test_years, "y"].values
        train = obs[obs["year"] <= origin]
        preds = {}
        for name in specs:
            spec = SPECS[name]
            try:
                res = fit(spec, data, origin)
            except Exception:
                continue
            if res.nobs < len(res.params) + 3:             # too few points to estimate
                continue
            preds[name] = forecast(spec, res, data, origin, test_years)
        for m in ["Naive", "DampedTrend"]:
            preds[m] = make_model(m).fit(train["year"].values, train["y"].values).forecast(len(test_years))
        for name, p in preds.items():
            for s, (yr, a, f) in enumerate(zip(test_years, actual, p)):
                rows.append({"model": name, "origin": origin, "step": s + 1, "year": yr, "actual": a, "forecast": f})
    detail = pd.DataFrame(rows)
    scale = mase_scale(obs["y"])
    detail["abs_err"] = (detail["forecast"] - detail["actual"]).abs()
    summary = detail.groupby("model").agg(origins=("origin", "nunique"), n_forecasts=("abs_err", "size"),
                                          MAE=("abs_err", "mean"))
    summary["MASE"] = summary["MAE"] / scale
    summary["MAPE (%)"] = detail.groupby("model").apply(lambda g: mape(g["actual"], g["forecast"]))
    return summary.sort_values("MASE"), detail


def coefficient_table(data, train_end=2023, specs=None):
    """Full-sample coefficients, p-values and fit statistics for every spec."""
    rows = []
    for name in specs or SPECS:
        res = fit(SPECS[name], data, train_end)
        for term in res.params.index:
            rows.append({"spec": name, "term": term, "coef": res.params[term], "p-value": res.pvalues[term],
                         "n": int(res.nobs), "adj. R2": res.rsquared_adj, "DW": durbin_watson(res.resid)})
    return pd.DataFrame(rows)


def select_spec(summary, min_origins=10):
    """Lowest-MASE regression spec among those backtested on at least `min_origins` origins
    (driver tests are judged on significance and are not final-model candidates)."""
    candidates = [n for n, s in SPECS.items() if not s.driver_test]
    regs = summary[summary.index.isin(candidates) & (summary["origins"] >= min_origins)]
    return regs["MASE"].idxmin()
