"""Production costs: land/rent, electricity, labour, and government funding."""

import numpy as np
import pandas as pd

from . import config
from .forecasting import compound_by_cpi, grow_at_rate, linear_trend_forecast, project_with_cpi


# ---------------------------------------------------------------- land / rent
def _yearly_tender_price(tenders, mask, col, first_year=2018, last_year=2025):
    """Mean tender price per m² by award year, linearly filled between tender years."""
    sub = tenders[mask]
    by_year = sub.groupby(sub["date of award"].dt.year)["price psm per land area"].mean()
    years = list(range(first_year, last_year + 1))
    return pd.DataFrame({"year": years, col: np.interp(years, list(by_year.index), list(by_year))})


def veg_land_cost(tenders, base=config.VEG_LAND_COST_BASE_2025,
                  annual_change=config.VEG_LAND_COST_ANNUAL_CHANGE, end_year=config.FORECAST_END):
    """Vegetable farm land cost ($/ha): tender history, then a linear decline from `base`."""
    col = "land cost (veg)"
    hist = _yearly_tender_price(tenders, tenders["permitted farm type"] == "Vegetable Farming", col)
    years = list(range(2026, end_year + 1))
    fc = pd.DataFrame({"year": years, col: [base + annual_change * (y - 2025) for y in years]})
    out = pd.concat([hist, fc], ignore_index=True)
    out[col] = out[col] * config.LAND_COST_SCALE
    return out


def seafood_land_cost(tenders, base=config.SEAFOOD_LAND_COST_BASE_2025,
                      value_2018=config.SEAFOOD_LAND_COST_2018, end_year=config.FORECAST_END):
    """Fish farm land cost ($/ha) from fixed-price tenders, extended with the 2018–2025 trend."""
    col = "land cost (seafood)"
    mask = ((tenders["permitted farm type"] == "Food Fish Farming")
            & (tenders["type of tender"] == "Fixed Price Tender"))
    hist = _yearly_tender_price(tenders, mask, col)
    annual_change = (base - value_2018) / (2025 - 2018)
    years = list(range(2026, end_year + 1))
    fc = pd.DataFrame({"year": years, col: [base + annual_change * (y - 2025) for y in years]})
    out = pd.concat([hist, fc], ignore_index=True)
    out[col] = out[col] * config.LAND_COST_SCALE
    return out


def egg_land_cost(veg_cost, cpi, base=config.EGG_LAND_COST_BASE, end_year=config.FORECAST_END):
    """Placeholder until egg farm land data is available: veg land cost history, plus a
    CPI-indexed egg land cost from 2025 (same construction as the original notebook)."""
    years = list(range(2025, end_year + 1))
    values = [float(v) for v in project_with_cpi(base, years, cpi)]
    return pd.concat([veg_cost, pd.DataFrame({"year": years, "land cost (egg)": values})], ignore_index=True)


# ---------------------------------------------------------------- electricity
def electricity_cost(tariffs, cpi, last_obs_year=2025, peak_share=config.HT_PEAK_SHARE):
    """Electricity tariffs (cents/kWh) indexed to CPI after `last_obs_year`.

    Returns year, LT (low tension) and 'HT - mix' (peak/off-peak weighted high tension).
    """
    cols = list(tariffs.columns[1:])
    df = compound_by_cpi(tariffs.merge(cpi, on="year", how="right"), cols, last_obs_year)
    df = df.dropna(thresh=3).drop(columns=["cpi"])
    df["HT - mix"] = df["HT peak"] * peak_share + df["HT offpeak"] * (1 - peak_share)
    return df[["year", "LT", "HT - mix"]]


# ---------------------------------------------------------------- labour
def labour_cost_per_worker(ulc, cpi, last_obs_year=2025):
    """Unit labour cost index (CPI-indexed after last_obs_year) converted to $ per worker,
    using the 2015 wage interpolated between the 2013 and 2017 wages."""
    df = ulc.merge(cpi, on="year", how="right")
    df = compound_by_cpi(df, ["unit labour cost including agriculture"], last_obs_year)
    df = df.iloc[:, [0, 1]].copy()
    df.columns = ["year", "ULC"]
    wage_2015 = config.WAGE_2013 + (2015 - 2013) / (2017 - 2013) * (config.WAGE_2017 - config.WAGE_2013)
    df["Labour Cost ($/worker)"] = df["ULC"] / 100 * wage_2015
    return df


def forecast_agri_employment_share(share, n_years=10, end_year=config.FORECAST_END):
    """Extend '% of employment in agriculture' with its compound annual rate over the last n years."""
    col = "agriculture % of employment"
    last_year = int(share["year"].max())
    sub = share[(share["year"] >= last_year - n_years) & (share["year"] <= last_year)]
    start, end = sub[col].iloc[0], sub[col].iloc[-1]
    rate = (end / start) ** (1 / n_years) - 1
    years = np.arange(last_year + 1, end_year + 1)
    values = end * (1 + rate) ** np.arange(1, len(years) + 1)
    return pd.concat([share, pd.DataFrame({"year": years, col: values})], ignore_index=True)


def forecast_total_employment(employment, end_year=config.FORECAST_END):
    """Linear trend forecast of total employment."""
    years = np.arange(employment["year"].max() + 1, end_year + 1)
    values = linear_trend_forecast(employment["year"], employment["total employment"], years)
    fc = pd.DataFrame({"year": years, "total employment": values.astype(int)})
    return pd.concat([employment, fc], ignore_index=True)


def labour_cost(ulc, share, employment, cpi, shares=config.EMPLOYMENT_SHARE):
    """Total labour cost per category = $ per worker × workers in that category."""
    per_worker = labour_cost_per_worker(ulc, cpi)
    emp = (forecast_total_employment(employment)
           .merge(forecast_agri_employment_share(share), on="year", how="outer")
           .dropna())
    emp["agriculture employment"] = emp["total employment"] * emp["agriculture % of employment"] / 100
    emp = emp[["year", "agriculture employment"]].copy()
    for cat, s in shares.items():
        emp[f"{cat} employment"] = emp["agriculture employment"] * s

    df = per_worker.merge(emp, on="year", how="outer")
    for cat in ["veg", "seafood", "egg"]:
        df[f"labour cost ({cat})"] = df["Labour Cost ($/worker)"] * df[f"{cat} employment"]
    return df[["year", "labour cost (egg)", "labour cost (seafood)", "labour cost (veg)"]].dropna()


# ---------------------------------------------------------------- government funding
def government_funding(grants, base_year=2025, rate=config.GRANT_GROWTH_RATE):
    """Total funding and R&D funding per year, growing at `rate` after base_year."""
    total = grow_at_rate(grants[["year", "total funding"]].copy(), "total funding", base_year, rate)
    rnd = grow_at_rate(grants[["year", "total funding (r&d)"]].copy(), "total funding (r&d)", base_year, rate)
    return total, rnd
