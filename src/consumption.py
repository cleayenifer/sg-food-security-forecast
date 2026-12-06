"""Net imports, total consumption, and the final local share of fibre and protein."""

from . import config


def net_imports(protein_imp, fibre_imp, protein_exp, fibre_exp, egg_weight=config.EGG_WEIGHT_TONNES):
    """Imports minus exports, in tonnes, for protein and fibre."""
    df = (protein_imp[["year", "Protein - Import (tonnes)"]]
          .merge(fibre_imp, on="year", how="outer")
          .merge(protein_exp[["year", "Seafood Export Volume", "Egg - Export (pcs)"]], on="year", how="outer")
          .merge(fibre_exp[["year", "Fibre - Export (tonnes)"]], on="year", how="left"))
    df["Protein - Net Import (tonnes)"] = (df["Protein - Import (tonnes)"] - df["Seafood Export Volume"]
                                           - df["Egg - Export (pcs)"] * egg_weight)
    df["Fibre - Net Import (tonnes)"] = df["Fibre - Import (tonnes)"] - df["Fibre - Export (tonnes)"]
    return df


def consumption(net_imp, veg_prod, food_waste, protein_prod, avg_leftover=config.AVG_LEFTOVER):
    """Total consumption = local production + net imports − waste, and the local share (%):

        local share = ((1 − avg_leftover) × local production) / total consumption × 100
    """
    df = (net_imp[["year", "Fibre - Net Import (tonnes)", "Protein - Net Import (tonnes)"]]
          .merge(veg_prod[["year", "local production of veg"]], on="year", how="outer")
          .merge(food_waste, on="year", how="outer")
          .merge(protein_prod[["year", "local production of protein"]], on="year", how="left"))

    df["Amount of Locally Produced Fibre Consumed (tonnes)"] = (1 - avg_leftover) * df["local production of veg"]
    df["Amount of Locally Produced Protein Consumed (tonnes)"] = (1 - avg_leftover) * df["local production of protein"]
    df["Fibre - Total Consumption (tonnes)"] = (df["local production of veg"] + df["Fibre - Net Import (tonnes)"]
                                                - df["Fibre Waste (Tonnes)"])
    df["Protein - Total Consumption (tonnes)"] = (df["local production of protein"]
                                                  + df["Protein - Net Import (tonnes)"]
                                                  - df["Protein Waste (Tonnes)"])
    df["Final Percentage"] = (df["Amount of Locally Produced Fibre Consumed (tonnes)"]
                              / df["Fibre - Total Consumption (tonnes)"] * 100)
    df["Final Percentage - Protein"] = (df["Amount of Locally Produced Protein Consumed (tonnes)"]
                                        / df["Protein - Total Consumption (tonnes)"] * 100)
    return df


def final_percentages(cons):
    """Year, fibre and protein local share (%), for the years where both can be computed."""
    return cons[["year", "Final Percentage", "Final Percentage - Protein"]]
