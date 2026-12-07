"""Load raw inputs: the Excel tables in dataset_feeder.xlsx, the SingStat CSV, and small series
that were compiled by hand from reports (kept here so every input lives in one module)."""

from functools import lru_cache

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from . import config


# ---------------------------------------------------------------- Excel tables
@lru_cache(maxsize=None)
def _workbook(path=config.FEEDER_XLSX):
    return load_workbook(path, data_only=True)


def read_table(sheet, table, path=config.FEEDER_XLSX):
    """Read a named Excel table into a DataFrame (first row is the header)."""
    ws = _workbook(path)[sheet]
    rows = [[cell.value for cell in row] for row in ws[ws.tables[table].ref]]
    return pd.DataFrame(rows[1:], columns=rows[0])


def load_cpi():
    return read_table("CPI", "cpi")


def load_land():
    return read_table("land", "land")


def load_farms():
    return read_table("farms", "farms")


def load_land_tenders():
    df = read_table("land_cost", "land_cost")
    df["permitted farm type"] = df["permitted farm type"].str.strip()
    return df


def load_electricity_tariffs():
    df = read_table("electricity_cost", "elec_cost")
    df.columns = ["year", "LT", "HT contracted cap", "HT uncontracted cap",
                  "HT peak", "HT offpeak", "HT reactivecharge"]
    return df


def load_unit_labour_cost():
    return read_table("labour_cost", "ulc")


def load_agri_employment_share():
    return read_table("labour_cost", "agri_percent_employment")


def load_total_employment():
    return read_table("labour_cost", "employment")


def load_grants():
    return read_table("gov_grants", "gov_grants")


def load_investment_benchmarks(path=config.FEEDER_XLSX):
    """Farm projects with their investment and annual production capacity (sheet "funding").
    The header row is the one starting with "category"; columns are found by name."""
    ws = _workbook(path)["funding"]
    rows = [[c.value for c in row] for row in ws.iter_rows()]
    h = next(i for i, r in enumerate(rows) if r and str(r[0]).strip().lower() == "category")
    header = [str(v).strip() if v is not None else "" for v in rows[h]]
    col = lambda word: next(i for i, v in enumerate(header) if word in v.lower())
    i_cat, i_proj, i_year, i_fund, i_cap = col("category"), col("project"), col("year"), col("funding"), col("capacity")
    out = []
    for r in rows[h + 1:]:
        if not r or r[i_cat] is None or r[i_fund] is None:
            continue
        source = next((v for v in r if isinstance(v, str) and v.startswith("http")), None)
        out.append({"category": str(r[i_cat]).strip(), "project": str(r[i_proj]).replace(" ", " ").strip(),
                    "year": int(r[i_year]), "investment": float(r[i_fund]),
                    "capacity (t/yr)": float(r[i_cap]), "source": source})
    return pd.DataFrame(out)


def load_local_production():
    """Local production volumes and values by category (SFA / SingStat, 1976 onwards)."""
    return read_table("local_prod", "local_prod")


def load_import_costs():
    return read_table("import_cost", "import_cost")


def load_fibre_exports_monthly():
    """Monthly 'Vegetables & Fruit' exports, indexed by month."""
    df = read_table("exports", "exports")
    df["Date"] = pd.to_datetime(df["year"], format="%Y%b")
    df["Vegetables & Fruit"] = pd.to_numeric(df["Vegetables & Fruit"], errors="coerce")
    return df.sort_values("Date").reset_index(drop=True).set_index("Date")


def load_seafood_exports():
    return read_table("exports", "seafood_exp")


# ---------------------------------------------------------------- SingStat CSV
def load_local_production_singstat(path=config.LOCAL_PROD_CSV):
    """Clean the SingStat local production download (wide, one column per year) into
    one row per year, and add total protein in tonnes (seafood + eggs)."""
    raw = pd.read_csv(path)
    df = raw.iloc[8:16, :].T
    df.columns = df.iloc[0]
    df = df.sort_values(by="Data Series")[:49]
    df = df.replace("na", np.nan).rename(columns={"Data Series": "year"})
    df = df.apply(pd.to_numeric, errors="coerce").astype("Int64")
    df["Local Production of Protein (Tonnes)"] = (
        df["Local Production Of Seafood (Tonnes)"]
        + df["Local Production Of Hen Shell Eggs (Million Pieces)"] * 1_000_000 * config.EGG_WEIGHT_TONNES
    ).astype("Int64")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------- series compiled by hand
def food_waste_history():
    """Total food waste in tonnes (NEA)."""
    return pd.DataFrame({
        "year": list(range(2017, 2025)),
        "Total Food Waste (Tonnes)": [809800, 763100, 744000, 665000, 817000, 813000, 755000, 784000],
    })


def protein_imports_history():
    """Egg and seafood imports (Singapore Food Statistics)."""
    df = pd.DataFrame({
        "year": list(range(2019, 2024)),
        "Egg - Import (million pcs)": [1538.9, 1607.1, 1494.3, 1507.5, 1476.1],
        "Seafood Imports (thousand tonnes)": [130.4, 134.3, 128.2, 124.5, 122.2],
    })
    df["Seafood - Import (tonnes)"] = df["Seafood Imports (thousand tonnes)"] * 1000
    return df


def veg_fruit_imports_history():
    """Vegetable and fruit imports in thousand tonnes (Singapore Food Statistics)."""
    return pd.DataFrame({
        "year": list(range(2019, 2024)),
        "Veg Imports (thousand tonnes)": [535.3, 559.1, 544.4, 518.0, 530.5],
        "Fruit Imports (thousand tonnes)": [428.8, 427.7, 433.1, 412.3, 404.8],
    })


def egg_exports_history():
    """Hen shell egg exports in pieces (UN Comtrade, HS 040721)."""
    return pd.DataFrame({
        "year": list(range(2019, 2025)),
        "Egg - Export (pcs)": [12913792, 28209864, 25809640, 10570602, 13879845, 9357092],
    })
