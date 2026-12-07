"""Run the full model end to end.

    python -m src.pipeline            # run and write outputs to data/processed/
    python -m src.pipeline --no-save  # run only

The run has three stages, so the slow statistical fits can be reused across scenarios:
    load_inputs()                      read all raw data
    fit_series(inputs)                 fit the chosen model for every statistical series
    assemble(inputs, forecasts, params) apply the scenario assumptions and build every table
"""

import argparse

import numpy as np
import pandas as pd

from . import config, consumption, costs, data_loading as dl, farms, land, prices, production, trade
from . import veg_regression as vr
from .models import make_model
from .series import SERIES, history


def load_inputs():
    """Every raw input, cleaned, in one dict."""
    return {
        "cpi": dl.load_cpi(),
        "land": dl.load_land(),
        "farms": farms.prepare_farm_counts(dl.load_farms()),
        "tenders": dl.load_land_tenders(),
        "tariffs": dl.load_electricity_tariffs(),
        "ulc": dl.load_unit_labour_cost(),
        "agri_share_hist": dl.load_agri_employment_share(),
        "employment_hist": dl.load_total_employment(),
        "grants": dl.load_grants(),
        "investment_benchmarks": dl.load_investment_benchmarks(),
        "local_prod": dl.load_local_production(),
        "local_prod_singstat": dl.load_local_production_singstat(),
        "import_cost": dl.load_import_costs(),
        "fibre_exports_monthly": dl.load_fibre_exports_monthly(),
        "seafood_exports_hist": dl.load_seafood_exports(),
        "food_waste_hist": dl.food_waste_history(),
        "protein_imports_hist": dl.protein_imports_history(),
        "veg_fruit_imports_hist": dl.veg_fruit_imports_history(),
        "egg_exports_hist": dl.egg_exports_history(),
    }


def fit_series(inputs, model_choice=None, end_year=config.FORECAST_END):
    """Fit the chosen model to each series and forecast to end_year.

    Returns {name: {"model", "model_name", "years", "values", "forecast", "frame"}}, where
    frame has columns year, value, forecast (bool).
    """
    choice = {**config.MODEL_CHOICE, **(model_choice or {})}
    monthly = inputs["fibre_exports_monthly"]["Vegetables & Fruit"]
    out = {}
    for name, spec in SERIES.items():
        years, values = history(name, inputs)
        model = make_model(choice[name], monthly=monthly).fit(years, values)
        h = end_year - int(years[-1])
        fc = model.forecast(h)
        if spec.integer:
            fc = np.round(fc)
        frame = pd.DataFrame({
            "year": np.concatenate([years, years[-1] + np.arange(1, h + 1)]).astype(int),
            "value": np.concatenate([values, fc]),
            "forecast": [False] * len(years) + [True] * h,
        })
        out[name] = {"model": model, "model_name": choice[name], "years": years, "values": values,
                     "forecast": fc, "frame": frame}
    return out


def _frame(forecasts, name, col):
    return forecasts[name]["frame"].rename(columns={"value": col})[["year", col]]


def assemble(inputs, forecasts, params=None):
    """Build every table from the inputs, the series forecasts and the scenario assumptions."""
    p = {**config.default_params(), **(params or {})}
    r = {"params": p, "forecasts": forecasts, "inputs": inputs, "farms": inputs["farms"]}

    cpi = inputs["cpi"].copy()
    cpi.loc[cpi["year"] > 2025, "cpi"] += p["cpi_shift_pp"]

    # supply side: land and farms
    land_full = land.forecast_land_area(inputs["land"], target_2030=p["land_target_2030"])
    land_full = land.forecast_agri_land_share(land_full, step=p["agri_land_pct_step"])
    r["land"] = land.split_farm_land(land_full, inputs["farms"])
    ref = land.forecast_agri_land_share(land.forecast_land_area(inputs["land"]))   # default land path
    r["land_reference"] = land.split_farm_land(ref, inputs["farms"])
    r["protein_farms"] = farms.split_protein_farms(forecasts["protein_farms"]["frame"])
    r["fibre_farms"] = farms.fibre_farms_frame(forecasts["fibre_farms"]["frame"])

    # costs
    r["veg_land_cost"] = costs.veg_land_cost(inputs["tenders"], annual_change=p["veg_land_cost_change"])
    r["seafood_land_cost"] = costs.seafood_land_cost(inputs["tenders"])
    r["egg_land_cost"] = costs.egg_land_cost(r["veg_land_cost"], cpi)
    r["elec_cost"] = costs.electricity_cost(inputs["tariffs"], cpi)
    r["employment"] = _frame(forecasts, "total_employment", "total employment")
    r["agri_share"] = _frame(forecasts, "agri_employment_share", "agriculture % of employment")
    labour = costs.labour_cost(inputs["ulc"], r["agri_share"], r["employment"], cpi)
    labour["labour cost (veg)"] *= production.growth_factor(labour["year"], 2025, p["veg_labour_growth"])
    r["labour_cost"] = labour
    r["committed_funding"] = costs.committed_funding(inputs["grants"])   # context only, not a model input
    r["investment_per_tonne"] = costs.investment_per_tonne(inputs["investment_benchmarks"], inputs["cpi"])

    # prices
    local_prod = inputs["local_prod"]
    r["sale_price"] = prices.sale_prices(local_prod, cpi, markup=p["markup"])
    r["import_cost"] = prices.import_costs_annual(inputs["import_cost"], cpi)
    r["price_table"] = prices.price_table(r["import_cost"], local_prod)

    # local production
    r["veg_features"] = production.build_veg_features(
        local_prod, r["elec_cost"], r["labour_cost"], r["veg_land_cost"], r["land"],
        r["price_table"])
    r["veg_train_end"] = min(2025, land.last_observed_agri_year(inputs["land"]))
    r["veg_method"] = p["veg_production_method"]
    r["veg_years"] = list(range(2026, config.FORECAST_END + 1))
    r["veg_data"] = vr.prepare(r["veg_features"])
    r["veg_spec"] = vr.SPECS[config.VEG_REGRESSION_SPEC]
    r["veg_fit"] = vr.fit(r["veg_spec"], r["veg_data"], r["veg_train_end"])

    # Farmland response: with "proportional", forecast on the default land path and scale
    # output by (land / default land); with "estimated", feed the scenario land to the model.
    land_now = r["land"].set_index("year")["land_fibrefarm_sqkm"].loc[r["veg_years"]].values
    land_ref = r["land_reference"].set_index("year")["land_fibrefarm_sqkm"].loc[r["veg_years"]].values
    proportional = p["land_response"] == "proportional"
    r["veg_forecast_data"] = r["veg_data"]
    if proportional and r["veg_method"] == "regression":
        ref_feats = r["veg_features"].drop(columns=["land_fibrefarm_sqkm"]).merge(
            r["land_reference"][["year", "land_fibrefarm_sqkm"]], on="year", how="left")
        r["veg_forecast_data"] = vr.prepare(ref_feats)
    r["veg_multiplier"] = (production.growth_factor(r["veg_years"], 2025, p["veg_yield_uplift"])
                           * (land_now / land_ref if proportional else 1.0))

    if r["veg_method"] == "regression":
        veg_fc = vr.forecast(r["veg_spec"], r["veg_fit"], r["veg_forecast_data"], 2025, r["veg_years"])
    else:
        frame = forecasts["veg_production"]["frame"].set_index("year")["value"]
        veg_fc = frame.loc[r["veg_years"]].values
    r["veg_prod"] = production.fill_veg_production(r["veg_features"], r["veg_years"], veg_fc * r["veg_multiplier"])
    r["protein_prod"] = production.forecast_protein_production(
        local_prod, r["protein_farms"], n_years=p["protein_per_farm_years"],
        seafood_farm_growth=p["seafood_farm_growth"], seafood_yield_uplift=p["seafood_yield_uplift"],
        egg_output_growth=p["egg_output_growth"])
    r["egg_productivity"] = production.egg_productivity(inputs["local_prod_singstat"])

    # demand side: waste and trade
    r["food_waste"] = trade.split_food_waste(forecasts["food_waste"]["frame"],
                                             p["protein_waste_share"], p["fibre_waste_share"])
    r["protein_imports"] = trade.protein_imports(forecasts["egg_imports"]["frame"],
                                                 forecasts["seafood_imports"]["frame"])
    r["veg_share_of_imports"] = trade.veg_share_of_veg_fruit_imports(inputs["veg_fruit_imports_hist"])
    r["fibre_imports"] = _frame(forecasts, "veg_imports", "Fibre - Import (tonnes)")
    r["fibre_exports"] = trade.fibre_exports(forecasts["veg_fruit_exports"]["frame"], r["veg_share_of_imports"])
    r["protein_exports"] = trade.protein_exports(forecasts["seafood_exports"]["frame"],
                                                 forecasts["egg_exports"]["frame"])

    # result
    r["net_imports"] = consumption.net_imports(r["protein_imports"], r["fibre_imports"],
                                               r["protein_exports"], r["fibre_exports"])
    r["consumption"] = consumption.consumption(r["net_imports"], r["veg_prod"], r["food_waste"],
                                               r["protein_prod"], basis=p["share_basis"])
    r["final_percentage"] = consumption.final_percentages(r["consumption"])
    return r


def run_pipeline(save=True, params=None, model_choice=None):
    """Load, fit and assemble. Returns a dict of DataFrames (plus fitted models)."""
    inputs = load_inputs()
    r = assemble(inputs, fit_series(inputs, model_choice), params)
    if save:
        save_outputs(r)
    return r


def save_outputs(r, out_dir=config.PROCESSED_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    r["veg_features"].to_csv(out_dir / "veg_local_prod.csv", index=False)  # regression input table
    r["final_percentage"].to_csv(out_dir / "final_percentage.csv", index=False)
    r["consumption"].to_csv(out_dir / "consumption.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-save", action="store_true", help="do not write CSVs to data/processed/")
    args = parser.parse_args()
    r = run_pipeline(save=not args.no_save)
    with pd.option_context("display.float_format", "{:.2f}".format):
        print(r["final_percentage"].dropna().to_string(index=False))
    if not args.no_save:
        print(f"\nOutputs written to {config.PROCESSED_DIR}")


if __name__ == "__main__":
    main()
