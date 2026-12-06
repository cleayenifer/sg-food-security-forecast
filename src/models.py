"""Forecasting models for annual series, behind one interface so they can be backtested,
compared and simulated the same way.

Every model has:
    fit(years, values)         -> self
    forecast(h)                -> array of h point forecasts
    simulate(h, n, rng)        -> array (n, h) of simulated future paths

`make_model(name)` builds a model from its name (the names used in config.MODEL_CHOICE).
"""

import logging
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd

from . import config


class Model:
    name = "model"
    min_obs = 2

    def fit(self, years, values):
        self.years = np.asarray(years, dtype=int)
        self.y = np.asarray(values, dtype=float)
        self._fit()
        return self

    def _fit(self):
        pass

    def forecast(self, h):
        raise NotImplementedError

    def simulate(self, h, n, rng):
        raise NotImplementedError


# ---------------------------------------------------------------- simple baselines
class Naive(Model):
    """Last value carried forward. Simulated as a random walk."""
    name = "Naive"

    def _fit(self):
        d = np.diff(self.y)
        self.sigma = d.std(ddof=1) if len(d) > 1 else 0.0

    def forecast(self, h):
        return np.repeat(self.y[-1], h)

    def simulate(self, h, n, rng):
        return self.y[-1] + np.cumsum(rng.normal(0, self.sigma, (n, h)), axis=1)


class Mean(Model):
    """Historical mean; simulated as independent noise around it (for series that fluctuate
    around a stable level)."""
    name = "Mean"

    def _fit(self):
        self.mu = self.y.mean()
        self.sigma = self.y.std(ddof=1) if len(self.y) > 1 else 0.0

    def forecast(self, h):
        return np.repeat(self.mu, h)

    def simulate(self, h, n, rng):
        return self.mu + rng.normal(0, self.sigma, (n, h))


class Drift(Model):
    """Last value plus the average historical change per year (random walk with drift)."""
    name = "Drift"

    def _fit(self):
        d = np.diff(self.y)
        self.drift = d.mean()
        self.sigma = d.std(ddof=1) if len(d) > 1 else 0.0

    def forecast(self, h):
        return self.y[-1] + self.drift * np.arange(1, h + 1)

    def simulate(self, h, n, rng):
        return self.y[-1] + np.cumsum(rng.normal(self.drift, self.sigma, (n, h)), axis=1)


class LinearTrend(Model):
    """OLS straight line through all observations; residuals simulated as independent noise."""
    name = "LinearTrend"
    min_obs = 3

    def _fit(self):
        t = self.years - self.years[0]
        self.b, self.a = np.polyfit(t, self.y, 1)
        resid = self.y - (self.a + self.b * t)
        self.sigma = np.sqrt((resid ** 2).sum() / max(len(self.y) - 2, 1))

    def _t_future(self, h):
        return self.years[-1] - self.years[0] + np.arange(1, h + 1)

    def forecast(self, h):
        return self.a + self.b * self._t_future(h)

    def simulate(self, h, n, rng):
        return self.forecast(h) + rng.normal(0, self.sigma, (n, h))


class CAGR(Model):
    """Constant compound growth rate measured over the last `window` years."""
    min_obs = 3

    def __init__(self, window=10):
        self.window = window
        self.name = f"CAGR({window})"

    def _fit(self):
        w = min(self.window, len(self.y) - 1)
        self.rate = (self.y[-1] / self.y[-1 - w]) ** (1 / w) - 1
        logd = np.diff(np.log(self.y[-1 - w:]))
        self.sigma = logd.std(ddof=1) if len(logd) > 1 else 0.0

    def forecast(self, h):
        return self.y[-1] * (1 + self.rate) ** np.arange(1, h + 1)

    def simulate(self, h, n, rng):
        steps = rng.normal(np.log1p(self.rate), self.sigma, (n, h))
        return self.y[-1] * np.exp(np.cumsum(steps, axis=1))


class StochasticGrowth(Model):
    """Average growth plus random shocks, partly pulled towards the linear trend (the model
    originally used for imports and egg exports). Point forecast = median of simulated paths."""
    name = "StochasticGrowth"
    min_obs = 3

    def __init__(self, vol_scale=config.VOLATILITY_SCALE, reversion=config.TREND_REVERSION):
        self.vol_scale, self.reversion = vol_scale, reversion

    def _fit(self):
        self.trend = np.poly1d(np.polyfit(self.years, self.y, 1))
        g = np.diff(self.y) / self.y[:-1]
        g = g[~np.isnan(g)]
        self.mu, self.sigma = g.mean(), g.std() * self.vol_scale

    def simulate(self, h, n, rng):
        out = np.empty((n, h))
        current = np.repeat(self.y[-1], n)
        for j, yr in enumerate(self.years[-1] + np.arange(1, h + 1)):
            nxt = current * (1 + rng.normal(self.mu, self.sigma, n))
            nxt = nxt + self.reversion * (self.trend(yr) - nxt)
            out[:, j] = np.maximum(nxt, 0)
            current = nxt
        return out

    def forecast(self, h):
        return np.median(self.simulate(h, 2000, np.random.RandomState(config.RANDOM_SEED)), axis=0)


# ---------------------------------------------------------------- statistical models
@contextmanager
def _quiet():
    """Silence convergence/frequency warnings from statsmodels and pmdarima on tiny series."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _sm_simulate(res, h, n, rng):
    # statsmodels takes a numpy Generator; derive one from our RandomState for reproducibility
    gen = np.random.default_rng(rng.randint(2**31 - 1))
    sims = res.simulate(nsimulations=h, repetitions=n, anchor="end", rng=gen)
    return np.asarray(sims).reshape(h, n).T


class DampedTrend(Model):
    """Exponential smoothing with a damped additive trend (ETS A,Ad,N)."""
    name = "DampedTrend"
    min_obs = 8

    def _fit(self):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel
        with _quiet():
            self.res = ETSModel(self.y, error="add", trend="add", damped_trend=True).fit(disp=False)

    def forecast(self, h):
        return np.asarray(self.res.forecast(h))

    def simulate(self, h, n, rng):
        return _sm_simulate(self.res, h, n, rng)


class ARIMAModel(Model):
    """ARIMA with a fixed order (statsmodels)."""
    min_obs = 4

    def __init__(self, order=(1, 0, 0)):
        self.order = tuple(order)
        self.name = f"ARIMA{self.order}".replace(" ", "")

    def _fit(self):
        from statsmodels.tsa.arima.model import ARIMA
        with _quiet():
            self.res = ARIMA(self.y, order=self.order).fit()

    def forecast(self, h):
        return np.asarray(self.res.forecast(h))

    def simulate(self, h, n, rng):
        return _sm_simulate(self.res, h, n, rng)


class AutoARIMA(Model):
    """Non-seasonal ARIMA with the order picked by AIC (pmdarima). Optionally on logs."""
    min_obs = 8

    def __init__(self, log=False):
        self.log = log
        self.name = "AutoARIMA(log)" if log else "AutoARIMA"

    def _fit(self):
        import pmdarima as pm
        z = np.log(self.y) if self.log else self.y
        with _quiet():
            self.res = pm.auto_arima(z, seasonal=False, stepwise=True, suppress_warnings=True,
                                     error_action="ignore")

    def _back(self, z):
        return np.exp(z) if self.log else z

    def forecast(self, h):
        return self._back(np.asarray(self.res.predict(n_periods=h)))

    def simulate(self, h, n, rng):
        return self._back(_sm_simulate(self.res.arima_res_, h, n, rng))


class ProphetModel(Model):
    """Prophet trend (no seasonality). Simulated as independent normal noise around the
    forecast, with the spread taken from Prophet's 80% interval."""
    name = "Prophet"
    min_obs = 3

    def _fit(self):
        from prophet import Prophet
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        self.m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
        self.m.fit(pd.DataFrame({"ds": pd.to_datetime(self.years.astype(str), format="%Y"), "y": self.y}))

    def _predict(self, h):
        years = self.years[-1] + np.arange(1, h + 1)
        return self.m.predict(pd.DataFrame({"ds": pd.to_datetime(years.astype(str), format="%Y")}))

    def forecast(self, h):
        return self._predict(h)["yhat"].values

    def simulate(self, h, n, rng):
        p = self._predict(h)
        sigma = (p["yhat_upper"] - p["yhat_lower"]).values / (2 * 1.2816)
        return p["yhat"].values + rng.normal(0, 1, (n, h)) * sigma


class MonthlySARIMA(Model):
    """Seasonal ARIMA fitted on the monthly series, with forecasts summed to calendar years.

    The annual value for the last year may be partly observed: observed months are kept and
    only the remaining months are forecast. The order is fixed (chosen once on the full data
    with auto-ARIMA) so that backtest refits are fast.
    """
    name = "SARIMA(monthly)"
    min_obs = 10

    def __init__(self, monthly, order, seasonal_order):
        self.monthly = monthly
        self.order, self.seasonal_order = tuple(order), tuple(seasonal_order)

    def _fit(self):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        self.train = self.monthly[self.monthly.index.year <= self.years[-1]]
        with _quiet():
            self.res = SARIMAX(self.train.values, order=self.order,
                               seasonal_order=self.seasonal_order).fit(disp=False)
        last = self.train.index[-1]
        self.partial = self.train[self.train.index.year == last.year].sum() if last.month < 12 else 0.0
        self.months_left = 12 - last.month

    def _n_months(self, h):
        return self.months_left + 12 * h

    def _to_annual(self, monthly_paths, h):
        """monthly_paths: (n, months) -> (n, h) annual totals for the h years after years[-1]."""
        rest = monthly_paths[:, self.months_left:]
        return rest.reshape(rest.shape[0], h, 12).sum(axis=2)

    def forecast(self, h):
        f = np.asarray(self.res.forecast(self._n_months(h)))[None, :]
        return self._to_annual(f, h)[0]

    def simulate(self, h, n, rng):
        return self._to_annual(_sm_simulate(self.res, self._n_months(h), n, rng), h)


# ---------------------------------------------------------------- factory
SHORT_SERIES_MODELS = ["Mean", "Naive", "Drift", "LinearTrend"]
LONG_SERIES_MODELS = SHORT_SERIES_MODELS + ["DampedTrend", "AutoARIMA"]


def make_model(name, monthly=None):
    """Build a model from its name, e.g. 'Drift', 'ARIMA(1,0,0)', 'CAGR(10)', 'AutoARIMA(log)'."""
    simple = {"Mean": Mean, "Naive": Naive, "Drift": Drift, "LinearTrend": LinearTrend, "DampedTrend": DampedTrend,
              "StochasticGrowth": StochasticGrowth, "Prophet": ProphetModel, "AutoARIMA": AutoARIMA}
    if name in simple:
        return simple[name]()
    if name == "AutoARIMA(log)":
        return AutoARIMA(log=True)
    if name.startswith("ARIMA("):
        return ARIMAModel(tuple(int(x) for x in name[6:-1].split(",")))
    if name.startswith("CAGR("):
        return CAGR(int(name[5:-1]))
    if name == "SARIMA(monthly)":
        return MonthlySARIMA(monthly, config.SARIMA_ORDER, config.SARIMA_SEASONAL_ORDER)
    raise ValueError(f"Unknown model: {name}")
