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

# Investment benchmarks (sheet "funding"): rows left out of the $ per tonne range, e.g. a
# second measure of a project that is already listed
INVESTMENT_BENCHMARK_EXCLUDE = ["Chew's Agriculture (net new priv investment only)"]
PRICE_BASE_YEAR = 2025                    # investment figures are converted to this year's dollars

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


# ---------------------------------------------------------------- prices
MARKUP = 0.50                             # sale price = (1 + MARKUP) × cost price

# ---------------------------------------------------------------- waste and consumption
PROTEIN_WASTE_SHARE = 30.5 / 393          # 2019 shares of total food waste
FIBRE_WASTE_SHARE = 167 / 2 / 393
# How the local share is measured:
#   "sfa":    local production ÷ (local production + net imports − waste). All local production
#             counts as consumed; this is SFA's measure (it reproduces SFA's 2024 shares) and the
#             one the 2035 targets are set on.
#   "strict": local food is wasted at the same rate as imported food, so waste cancels out:
#             local production ÷ (local production + net imports). Used as a sensitivity.
SHARE_BASIS = "sfa"

# ---------------------------------------------------------------- stochastic growth model (imports, egg exports)
VOLATILITY_SCALE = 0.6                    # dampens the historical volatility of growth rates
TREND_REVERSION = 0.15                    # pull towards the long-run linear trend each year

# ---------------------------------------------------------------- forecasting models
# Model used for each statistically forecast series (see src/series.py), chosen by the
# rolling-origin backtest (lowest MASE). Re-check with evaluation.select_models() when data change.
MODEL_CHOICE = {                                  # original notebook's model in brackets
    "protein_farms": "Naive",                     # (ARIMA(1,0,0))
    "fibre_farms": "Naive",                       # (Prophet) - not used in the final share
    "food_waste": "Mean",                         # (LinearTrend)
    "seafood_exports": "AutoARIMA(log)",          # (AutoARIMA(log))
    "veg_fruit_exports": "AutoARIMA",             # (SARIMA(monthly))
    "egg_imports": "LinearTrend",                 # (StochasticGrowth)
    "seafood_imports": "Drift",                   # (StochasticGrowth)
    "veg_imports": "Mean",                        # (StochasticGrowth)
    "egg_exports": "Naive",                       # (StochasticGrowth)
    "veg_production": "DampedTrend",              # (cost regression)
    "total_employment": "Drift",                  # (LinearTrend)
    "agri_employment_share": "CAGR(10)",          # (CAGR(10))
}
# Orders found by auto-ARIMA on the full monthly veg & fruit export series (fixed so that
# backtest refits are fast).
SARIMA_ORDER = (3, 1, 2)
SARIMA_SEASONAL_ORDER = (1, 0, 1, 12)

# ---------------------------------------------------------------- uncertainty
N_SIMULATIONS = 1000

# ---------------------------------------------------------------- veg production
# "regression": production from the regression spec VEG_REGRESSION_SPEC (veg_regression.py)
# "series":     production from the univariate model in MODEL_CHOICE["veg_production"]
VEG_PRODUCTION_METHOD = "regression"
VEG_REGRESSION_SPEC = "Log partial adjustment"   # chosen by backtest, see veg_regression.py
VEG_REGRESSION_T0 = 1976                  # t = year − T0 (first year of the production series)


def default_params():
    """Scenario assumptions and decision levers (varied by sensitivity.py and solver.py)."""
    return {
        "land_target_2030": LAND_TARGET_2030,
        "agri_land_pct_step": AGRI_LAND_PCT_STEP,
        "share_basis": SHARE_BASIS,
        "protein_waste_share": PROTEIN_WASTE_SHARE,
        "fibre_waste_share": FIBRE_WASTE_SHARE,
        "cpi_shift_pp": 0.0,                  # percentage points added to CPI after 2025
        "protein_per_farm_years": 3,
        "markup": MARKUP,
        "veg_land_cost_change": VEG_LAND_COST_ANNUAL_CHANGE,
        "veg_production_method": VEG_PRODUCTION_METHOD,
        # How veg output responds to farmland that differs from the default land path:
        #   "proportional": output scales 1:1 with land (new land at the forecast yield)
        #   "estimated":    through the regression's land coefficient (weakly estimated)
        "land_response": "proportional",
        # decision levers (yearly rates from 2026; 0 = current trends)
        "veg_labour_growth": 0.0,             # extra growth in veg farm labour input
        "veg_yield_uplift": 0.0,              # extra growth in veg output (technology / productivity)
        "seafood_farm_growth": 0.0,           # extra growth in the number of seafood farms
        "seafood_yield_uplift": 0.0,          # extra growth in output per seafood farm
        "egg_output_growth": 0.0,             # growth in total egg output
    }
