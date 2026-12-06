"""Run the full model end to end.

    python -m src.pipeline            # run and write outputs to data/processed/
    python -m src.pipeline --no-save  # run only
"""

import argparse

import pandas as pd

from . import config, consumption, costs, data_loading as dl, farms, land, prices, production, trade


def run_pipeline(save=True):
    """Build every intermediate table and the final local share. Returns a dict of DataFrames."""
    r = {}
    cpi = dl.load_cpi()

    # supply side: land and farms
    r["farms"] = farms.prepare_farm_counts(dl.load_farms())
    r["land"] = land.build_land(dl.load_land(), r["farms"])
    r["protein_farms"] = farms.forecast_protein_farms(r["farms"])
    r["fibre_farms"] = farms.forecast_fibre_farms_prophet(r["farms"])

    # costs
    tenders = dl.load_land_tenders()
    r["veg_land_cost"] = costs.veg_land_cost(tenders)
    r["seafood_land_cost"] = costs.seafood_land_cost(tenders)
    r["egg_land_cost"] = costs.egg_land_cost(r["veg_land_cost"], cpi)
    r["elec_cost"] = costs.electricity_cost(dl.load_electricity_tariffs(), cpi)
    r["labour_cost"] = costs.labour_cost(dl.load_unit_labour_cost(), dl.load_agri_employment_share(),
                                         dl.load_total_employment(), cpi)
    r["total_funding"], r["total_funding_rnd"] = costs.government_funding(dl.load_grants())

    # prices
    local_prod = dl.load_local_production()
    r["local_prod"] = local_prod
    r["sale_price"] = prices.sale_prices(local_prod, cpi)
    r["import_cost"] = prices.import_costs_annual(dl.load_import_costs(), cpi)
    r["price_table"] = prices.price_table(r["import_cost"], local_prod)

    # local production
    r["veg_features"] = production.build_veg_features(
        local_prod, r["elec_cost"], r["labour_cost"], r["veg_land_cost"], r["land"],
        r["total_funding"], r["total_funding_rnd"], r["price_table"])
    r["veg_prod"] = production.forecast_veg_production(r["veg_features"])
    r["protein_prod"] = production.forecast_protein_production(local_prod, r["protein_farms"])
    r["local_prod_singstat"] = dl.load_local_production_singstat()
    r["egg_productivity"] = production.egg_productivity(r["local_prod_singstat"])

    # demand side: waste and trade
    r["food_waste"] = trade.forecast_food_waste(dl.food_waste_history())
    r["protein_imports"] = trade.forecast_protein_imports(dl.protein_imports_history())
    veg_fruit = dl.veg_fruit_imports_history()
    r["veg_share_of_imports"] = trade.veg_share_of_veg_fruit_imports(veg_fruit)
    r["fibre_imports"] = trade.forecast_fibre_imports(veg_fruit)
    r["fibre_exports_monthly"] = dl.load_fibre_exports_monthly()
    r["fibre_exports"], r["fibre_exports_monthly_fc"] = trade.forecast_fibre_exports(
        r["fibre_exports_monthly"], r["veg_share_of_imports"])
    r["seafood_exports"], r["seafood_exports_fc"] = trade.forecast_seafood_exports(dl.load_seafood_exports())
    r["egg_exports"] = trade.forecast_egg_exports(dl.egg_exports_history())
    r["protein_exports"] = trade.protein_exports(r["seafood_exports"], r["egg_exports"])

    # result
    r["net_imports"] = consumption.net_imports(r["protein_imports"], r["fibre_imports"],
                                               r["protein_exports"], r["fibre_exports"])
    r["consumption"] = consumption.consumption(r["net_imports"], r["veg_prod"], r["food_waste"], r["protein_prod"])
    r["final_percentage"] = consumption.final_percentages(r["consumption"])

    if save:
        save_outputs(r)
    return r


def save_outputs(r, out_dir=config.PROCESSED_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    r["veg_features"].to_csv(out_dir / "veg_local_prod.csv", index=False)  # input for the R regression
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
