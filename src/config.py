"""Paths and model assumptions, kept in one place so they are easy to find and change."""

from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

FEEDER_XLSX = RAW_DIR / "dataset_feeder.xlsx"        # compiled workbook, one Excel table per dataset
LOCAL_PROD_CSV = RAW_DIR / "local production.csv"    # SingStat M890721 download

# ---------------------------------------------------------------- horizon
FORECAST_END = 2035
RANDOM_SEED = 42

# ---------------------------------------------------------------- targets (SFA, 2025)
TARGET_FIBRE_PCT = 20
TARGET_PROTEIN_PCT = 30

# ---------------------------------------------------------------- land
LAND_TARGET_2030 = 766            # km², government land area target for 2030
AGRI_LAND_PCT_STEP = 0.05         # percentage points added to "% of agricultural land" each forecast year

# ---------------------------------------------------------------- units
EGG_WEIGHT_TONNES = 0.000065      # tonnes per hen shell egg (65 g)

# ---------------------------------------------------------------- farms
EGG_FARMS = 3                     # number of egg farms, held constant
EGG_FARM_SIZES_HA = {"N&N": 11.6, "Chew": 20, "Seng Choon": 14.57}

# ---------------------------------------------------------------- costs
VEG_LAND_COST_BASE_2025 = 17.215332       # $/m², starting point of the veg land cost forecast
VEG_LAND_COST_ANNUAL_CHANGE = -0.5        # $/m² per year
SEAFOOD_LAND_COST_BASE_2025 = 23.074074   # $/m²
SEAFOOD_LAND_COST_2018 = 24.346667        # $/m², used to get the seafood annual change
EGG_LAND_COST_BASE = 300050.0             # placeholder base for the egg land cost (CPI-indexed)
LAND_COST_SCALE = 10000                   # $/m² -> $/ha

HT_PEAK_SHARE = 0.67                      # share of high-tension usage at peak tariff

WAGE_2013 = 38480                         # annual wage per agriculture employee
WAGE_2017 = 42122
EMPLOYMENT_SHARE = {"veg": 0.35, "seafood": 0.20, "egg": 0.20}   # share of agriculture workers by category

GRANT_GROWTH_RATE = 0.02                  # yearly growth of government funding from 2026

# ---------------------------------------------------------------- prices
MARKUP = 0.50                             # sale price = (1 + MARKUP) × cost price

# ---------------------------------------------------------------- waste and consumption
PROTEIN_WASTE_SHARE = 30.5 / 393          # 2019 shares of total food waste
FIBRE_WASTE_SHARE = 167 / 2 / 393
# Applied as: locally produced food consumed = AVG_LEFTOVER × local production
# (this is how the original notebook used it).
AVG_LEFTOVER = 0.4

# ---------------------------------------------------------------- stochastic growth model (imports, egg exports)
VOLATILITY_SCALE = 0.6                    # dampens the historical volatility of growth rates
TREND_REVERSION = 0.15                    # pull towards the long-run linear trend each year
