"""Monte Carlo uncertainty for the final local shares.

Each simulated path draws a future for every statistically forecast series from its fitted
model (models.simulate) and, when veg production comes from the regression, draws the
regression coefficients and AR(1) residuals (veg_regression.simulate). The shares are then
recomputed for every path, including any decision levers set in the parameters.

Not included: uncertainty in the scenario assumptions (see sensitivity.py) and in the
labour-cost inputs to the regression, which are held at their point forecasts.
"""

import numpy as np
import pandas as pd

from . import config
from . import veg_regression as vr
from .production import growth_factor


def _paths(r, name, years, n, rng, floor=0.0):
    """(n, len(years)) values for a series: history where observed, simulations after."""
    f = r["forecasts"][name]
    base = f["frame"].set_index("year")["value"].reindex(years).values.astype(float)
    out = np.tile(base, (n, 1))
    last = int(f["years"][-1])
    future = years > last
    if future.any():
        h = int(years.max()) - last
        sims = f["model"].simulate(h, n, rng)
        if name in ("protein_farms", "fibre_farms"):
            sims = np.round(sims)
        cols = years[future] - last - 1
        out[:, future] = np.maximum(sims[:, cols], floor)
    return out


def _veg_paths(r, years, n, rng):
    """Veg production paths: actual where observed, simulated after 2025 (regression or
    univariate model), times any yield uplift lever."""
    base = r["veg_prod"].set_index("year")["local production of veg"].reindex(years).values.astype(float)
    out = np.tile(base, (n, 1))
    future = years >= r["veg_years"][0]
    if not future.any():
        return out
    if r["veg_method"] == "regression":
        sims = vr.simulate(r["veg_spec"], r["veg_fit"], r["veg_forecast_data"], 2025, r["veg_years"], n, rng)
    else:
        sims = _paths(r, "veg_production", np.array(r["veg_years"]), n, rng)
    sims = sims * r["veg_multiplier"]
    pos = {y: i for i, y in enumerate(r["veg_years"])}
    out[:, future] = sims[:, [pos[y] for y in years[future]]]
    return out


def simulate_final_shares(r, n=config.N_SIMULATIONS, seed=config.RANDOM_SEED):
    """Simulated fibre and protein local shares (%). Returns (years, fibre, protein) with
    fibre/protein arrays of shape (n, len(years))."""
    rng = np.random.RandomState(seed)
    p = r["params"]
    years = r["final_percentage"].dropna()["year"].astype(int).values
    w = config.EGG_WEIGHT_TONNES

    # fibre
    veg = _veg_paths(r, years, n, rng)
    fibre_net = (_paths(r, "veg_imports", years, n, rng)
                 - r["veg_share_of_imports"] * _paths(r, "veg_fruit_exports", years, n, rng))
    waste = _paths(r, "food_waste", years, n, rng)
    fibre = (1 - p["avg_leftover"]) * veg / (veg + fibre_net - waste * p["fibre_waste_share"]) * 100

    # protein
    pp = r["protein_prod"]
    prot = np.tile(pp.set_index("year")["local production of protein"].reindex(years).values.astype(float), (n, 1))
    future = years > pp.attrs["last_actual_year"]
    farms = _paths(r, "protein_farms", years, n, rng)
    last, fy = pp.attrs["last_actual_year"], years[future]
    seafood_farms = (farms[:, future] - config.EGG_FARMS) * growth_factor(fy, last, p["seafood_farm_growth"])
    prot[:, future] = (pp.attrs["seafood_per_farm"] * seafood_farms * growth_factor(fy, last, p["seafood_yield_uplift"])
                       + pp.attrs["eggs_per_farm"] * config.EGG_FARMS * growth_factor(fy, last, p["egg_output_growth"]))
    prot_imp = _paths(r, "egg_imports", years, n, rng) * 1e6 * w + _paths(r, "seafood_imports", years, n, rng)
    prot_net = (prot_imp - _paths(r, "seafood_exports", years, n, rng)
                - _paths(r, "egg_exports", years, n, rng) * w)
    protein = (1 - p["avg_leftover"]) * prot / (prot + prot_net - waste * p["protein_waste_share"]) * 100
    return years, fibre, protein


def summarise(years, fibre, protein, lo=5, hi=95):
    """Median and lo–hi percentile band per year for both shares."""
    q = lambda a, pct: np.percentile(a, pct, axis=0)
    return pd.DataFrame({
        "year": years,
        "fibre p50": q(fibre, 50), f"fibre p{lo}": q(fibre, lo), f"fibre p{hi}": q(fibre, hi),
        "protein p50": q(protein, 50), f"protein p{lo}": q(protein, lo), f"protein p{hi}": q(protein, hi),
    })


def target_probability(years, fibre, protein, year=config.FORECAST_END):
    """Share of simulated paths that reach each target in `year`."""
    j = int(np.where(years == year)[0][0])
    return {"fibre": float(np.mean(fibre[:, j] >= config.TARGET_FIBRE_PCT)),
            "protein": float(np.mean(protein[:, j] >= config.TARGET_PROTEIN_PCT))}
