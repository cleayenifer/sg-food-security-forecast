"""Local production forecasts: vegetables (regression fitted in R) and protein (per-farm output)."""

import numpy as np
import pandas as pd

from . import config
from .forecasting import linear_trend_forecast

# OLS coefficients for local vegetable production, estimated in R on veg_local_prod.csv.
# t = years since the first year in the feature table; agri = land for fibre farms (km²);
# labour = labour cost for veg farms ($).
VEG_REGRESSION_COEFS = {
    "intercept": -4.567e+05,
    "t": -9.771e+02,
    "agri": 3.748e+03,
    "sqrt_labour": 1.500e+02,
    "labour": -1.090e-02,
    "agri_x_labour": -2.546e-04,
    "t_x_agri": 1.699e+02,
}


def build_veg_features(local_prod, elec_cost, labour_cost, veg_land_cost, land_full,
                       total_funding, total_funding_rnd, price_table):
    """One row per year with veg production and its candidate drivers (exported for R)."""
    return (local_prod[["year", "local production of veg"]].reset_index(drop=True)
            .merge(elec_cost[["year", "LT"]], on="year", how="outer")
            .merge(labour_cost[["year", "labour cost (veg)"]], on="year", how="left")
            .merge(veg_land_cost, on="year", how="left")
            .merge(land_full[["year", "land_fibrefarm_sqkm"]], on="year", how="left")
            .merge(total_funding, on="year", how="left")
            .merge(total_funding_rnd, on="year", how="left")
            .merge(price_table[["year", "import cost (veg)", "value (veg)"]], on="year", how="left"))


def veg_regression_predict(features, coefs=VEG_REGRESSION_COEFS):
    """Apply the veg production regression to every row of `features`."""
    t = features["year"] - features["year"].min()
    agri = features["land_fibrefarm_sqkm"].astype(float)
    labour = features["labour cost (veg)"].astype(float)
    return (coefs["intercept"] + coefs["t"] * t + coefs["agri"] * agri
            + coefs["sqrt_labour"] * np.sqrt(labour) + coefs["labour"] * labour
            + coefs["agri_x_labour"] * agri * labour + coefs["t_x_agri"] * t * agri)


def forecast_veg_production(features, start_year=2026, coefs=VEG_REGRESSION_COEFS):
    """Fill 'local production of veg' from start_year onwards with regression predictions."""
    out = features.copy()
    mask = out["year"] >= start_year
    out.loc[mask, "local production of veg"] = veg_regression_predict(out, coefs)[mask]
    return out


def forecast_protein_production(local_prod, protein_farms, n_years=3, egg_weight=config.EGG_WEIGHT_TONNES):
    """Seafood and egg production (tonnes) = average output per farm over the last `n_years`
    actual years × forecast number of farms."""
    hist = local_prod[["year", "local production of seafood", "local production of hen shell eggs"]].dropna().copy()
    hist["year"] = hist["year"].astype(int)
    hist["local production of eggs (tonnes)"] = hist["local production of hen shell eggs"] * egg_weight
    last_actual = hist["year"].max()

    df = protein_farms[["year", "Seafood Farms", "Egg Farms"]].copy()
    df["year"] = df["year"].astype(int)
    df = df.merge(hist, on="year", how="left")

    recent = df[df["year"] <= last_actual].dropna(subset=["local production of seafood"]).tail(n_years)
    seafood_per_farm = (recent["local production of seafood"] / recent["Seafood Farms"]).mean()
    eggs_per_farm = (recent["local production of eggs (tonnes)"] / recent["Egg Farms"]).mean()

    future = df["year"] > last_actual
    df.loc[future, "local production of seafood"] = seafood_per_farm * df.loc[future, "Seafood Farms"]
    df.loc[future, "local production of eggs (tonnes)"] = eggs_per_farm * df.loc[future, "Egg Farms"]
    df["local production of protein"] = df["local production of seafood"] + df["local production of eggs (tonnes)"]
    out = df[["year", "local production of seafood", "local production of eggs (tonnes)",
              "local production of protein"]]
    out.attrs.update(seafood_per_farm=seafood_per_farm, eggs_per_farm=eggs_per_farm, last_actual_year=last_actual)
    return out


def egg_productivity(local_prod_singstat, farm_sizes_ha=config.EGG_FARM_SIZES_HA, end_year=config.FORECAST_END):
    """Eggs produced per hectare of egg farm (million pcs/ha), with a linear trend forecast."""
    col = "Eggs Productivity (million pcs per ha)"
    df = local_prod_singstat[["year", "Local Production Of Hen Shell Eggs (Million Pieces)"]].copy()
    df[col] = df["Local Production Of Hen Shell Eggs (Million Pieces)"] / sum(farm_sizes_ha.values())
    df = df.dropna(thresh=2)
    years = np.arange(2025, end_year + 1)
    values = linear_trend_forecast(df["year"].astype(int), df[col].astype(float), years)
    return pd.concat([df, pd.DataFrame({"year": years, col: values})], ignore_index=True)
