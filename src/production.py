"""Local production forecasts: vegetables (regression fitted in R) and protein (per-farm output)."""

import numpy as np
import pandas as pd

from . import config
from .forecasting import linear_trend_forecast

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


def fill_veg_production(features, years, values):
    """Put forecast veg production (tonnes) for `years` into the feature table."""
    out = features.copy()
    fc = dict(zip(years, values))
    mask = out["year"].isin(years)
    out.loc[mask, "local production of veg"] = out.loc[mask, "year"].map(fc).values
    return out


def growth_factor(years, base_year, rate):
    """(1 + rate) ** (year − base_year), and 1 for years up to base_year."""
    k = np.maximum(np.asarray(years) - base_year, 0)
    return (1 + rate) ** k


def forecast_protein_production(local_prod, protein_farms, n_years=3, egg_weight=config.EGG_WEIGHT_TONNES,
                                seafood_farm_growth=0.0, seafood_yield_uplift=0.0, egg_output_growth=0.0):
    """Seafood and egg production (tonnes) = average output per farm over the last `n_years`
    actual years × forecast number of farms.

    Levers (yearly rates applied after the last actual year, default 0):
        seafood_farm_growth   extra growth in the number of seafood farms
        seafood_yield_uplift  extra growth in output per seafood farm
        egg_output_growth     growth in total egg output (more farms or higher output per farm)
    """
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
    yrs = df.loc[future, "year"]
    farms_f = df.loc[future, "Seafood Farms"] * growth_factor(yrs, last_actual, seafood_farm_growth)
    df.loc[future, "local production of seafood"] = (seafood_per_farm * farms_f
                                                     * growth_factor(yrs, last_actual, seafood_yield_uplift))
    df.loc[future, "local production of eggs (tonnes)"] = (eggs_per_farm * df.loc[future, "Egg Farms"]
                                                          * growth_factor(yrs, last_actual, egg_output_growth))
    df["local production of protein"] = df["local production of seafood"] + df["local production of eggs (tonnes)"]
    out = df[["year", "local production of seafood", "local production of eggs (tonnes)",
              "local production of protein"]]
    out.attrs.update(seafood_per_farm=seafood_per_farm, eggs_per_farm=eggs_per_farm, last_actual_year=last_actual,
                     seafood_farm_growth=seafood_farm_growth, seafood_yield_uplift=seafood_yield_uplift,
                     egg_output_growth=egg_output_growth)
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
