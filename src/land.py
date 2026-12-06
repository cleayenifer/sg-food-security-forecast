"""Total land, agricultural land, and the land available to protein and fibre farms."""

import numpy as np
import pandas as pd

from . import config


def forecast_land_area(land, target_2030=config.LAND_TARGET_2030, end_year=config.FORECAST_END):
    """Interpolate land area linearly to the 2030 target, then extend the same slope to end_year."""
    last_year = int(land["year"].max())
    last_value = land.loc[land["year"] == last_year, "land area"].values[0]
    slope = (target_2030 - last_value) / (2030 - last_year)
    target_end = target_2030 + slope * (end_year - 2030)

    years = list(range(last_year + 1, end_year + 1))
    values = np.interp(years, [last_year, 2030, end_year], [last_value, target_2030, target_end])
    return pd.concat([land, pd.DataFrame({"year": years, "land area": values})], ignore_index=True)


def forecast_agri_land_share(land_full, step=config.AGRI_LAND_PCT_STEP, end_year=config.FORECAST_END):
    """Raise '% of agricultural land' by `step` percentage points a year after the last observation."""
    col = "% of agricultural land"
    observed = land_full.dropna(subset=[col])
    value = observed[col].iloc[-1]
    years = list(range(int(observed["year"].iloc[-1]) + 1, end_year + 1))
    values = [value + step * (i + 1) for i in range(len(years))]

    out = land_full.copy()
    out.loc[out["year"].isin(years), col] = values
    out["agriland area"] = out["land area"] * out[col] / 100
    return out


def last_observed_agri_year(land):
    """Last year with an observed '% of agricultural land' (later years are assumptions)."""
    return int(land.dropna(subset=["% of agricultural land"])["year"].max())


def split_farm_land(land_full, farms):
    """Split agricultural land between protein and fibre farms using their average share of
    land-based farms (2019 onwards). `farms` must come from farms.prepare_farm_counts."""
    out = land_full.copy()
    out["land_proteinfarm_sqkm"] = out["agriland area"] * farms["ratio - land-based protein"].mean()
    out["land_fibrefarm_sqkm"] = out["agriland area"] * farms["ratio - fibre"].mean()
    return out


def build_land(land, farms):
    """Full land pipeline: land area forecast → agricultural share → split by farm type."""
    land_full = forecast_land_area(land)
    land_full = forecast_agri_land_share(land_full)
    return split_farm_land(land_full, farms)
