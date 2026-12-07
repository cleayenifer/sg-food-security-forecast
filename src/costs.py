"""Production costs: land/rent, electricity, labour. Also committed government funding,
kept as context only."""

import numpy as np
import pandas as pd

from . import config
from .forecasting import compound_by_cpi, project_with_cpi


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


def labour_cost(ulc, share_full, employment_full, cpi, shares=config.EMPLOYMENT_SHARE):
    """Total labour cost per category = $ per worker × workers in that category.

    `share_full` and `employment_full` are the agriculture employment share and total
    employment, history plus forecast (see series.py)."""
    per_worker = labour_cost_per_worker(ulc, cpi)
    emp = employment_full.merge(share_full, on="year", how="outer").dropna()
    emp["agriculture employment"] = emp["total employment"] * emp["agriculture % of employment"] / 100
    emp = emp[["year", "agriculture employment"]].copy()
    for cat, s in shares.items():
        emp[f"{cat} employment"] = emp["agriculture employment"] * s

    df = per_worker.merge(emp, on="year", how="outer")
    for cat in ["veg", "seafood", "egg"]:
        df[f"labour cost ({cat})"] = df["Labour Cost ($/worker)"] * df[f"{cat} employment"]
    return df[["year", "labour cost (egg)", "labour cost (seafood)", "labour cost (veg)"]].dropna()


# ---------------------------------------------------------------- committed funding (context)
def committed_funding(grants):
    """Committed government budget per year (each programme's announced budget spread evenly
    over its dates), split into farm grants and R&D. History only.

    Context for the results, not a model input: it does not affect any forecast."""
    df = grants[["year", "total funding", "total funding (r&d)"]].copy()
    df = df.rename(columns={"total funding": "farm grants", "total funding (r&d)": "R&D"})
    for c in ["farm grants", "R&D"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["total"] = df["farm grants"] + df["R&D"]
    return df.dropna().reset_index(drop=True)


# ---------------------------------------------------------------- investment per tonne
def investment_per_tonne(benchmarks, cpi, base_year=config.PRICE_BASE_YEAR,
                         exclude=config.INVESTMENT_BENCHMARK_EXCLUDE):
    """Investment per tonne/yr of new capacity for each project, in base_year dollars
    (inflated with CPI; projects dated after base_year are taken as base_year dollars)."""
    b = benchmarks[~benchmarks["project"].isin(exclude)].copy()
    c = cpi.sort_values("year").set_index("year")["cpi"]
    level = (1 + c / 100).cumprod()
    to_base = lambda y: level.loc[base_year] / level.loc[min(y, base_year)]
    b["investment (base $)"] = b["investment"] * b["year"].map(to_base)
    b["$ per t/yr"] = b["investment (base $)"] / b["capacity (t/yr)"]
    return b.reset_index(drop=True)


def investment_range(per_tonne):
    """Low / central (median) / high $ per t/yr by category."""
    g = per_tonne.groupby("category")["$ per t/yr"]
    return pd.DataFrame({"projects": g.size(), "low": g.min(), "central": g.median(), "high": g.max()})
