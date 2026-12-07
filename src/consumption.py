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


def local_share(local, net_imports, waste, basis=config.SHARE_BASIS):
    """Local share of consumption (%). Works on numbers or arrays.

    basis "sfa":    local / (local + net imports − waste)   (SFA's measure; targets use it)
    basis "strict": local / (local + net imports)           (local and imported food wasted
                    at the same rate, so local consumed = local × consumption / supply)"""
    if basis == "sfa":
        return local / (local + net_imports - waste) * 100
    if basis == "strict":
        return local / (local + net_imports) * 100
    raise ValueError(f"unknown share basis {basis!r}")


def consumption(net_imp, veg_prod, food_waste, protein_prod, basis=config.SHARE_BASIS):
    """Total consumption = local production + net imports − waste, and the local share (%)
    on the chosen basis (see local_share)."""
    df = (net_imp[["year", "Fibre - Net Import (tonnes)", "Protein - Net Import (tonnes)"]]
          .merge(veg_prod[["year", "local production of veg"]], on="year", how="outer")
          .merge(food_waste, on="year", how="outer")
          .merge(protein_prod[["year", "local production of protein"]], on="year", how="left"))

    for cat, prod, net, waste in [("Fibre", "local production of veg", "Fibre - Net Import (tonnes)", "Fibre Waste (Tonnes)"),
                                  ("Protein", "local production of protein", "Protein - Net Import (tonnes)", "Protein Waste (Tonnes)")]:
        total = df[prod] + df[net] - df[waste]
        df[f"{cat} - Total Consumption (tonnes)"] = total
        share = local_share(df[prod], df[net], df[waste], basis)
        df[f"Amount of Locally Produced {cat} Consumed (tonnes)"] = share / 100 * total
    df["Final Percentage"] = local_share(df["local production of veg"], df["Fibre - Net Import (tonnes)"],
                                         df["Fibre Waste (Tonnes)"], basis)
    df["Final Percentage - Protein"] = local_share(df["local production of protein"], df["Protein - Net Import (tonnes)"],
                                                   df["Protein Waste (Tonnes)"], basis)
    return df


def final_percentages(cons):
    """Year, fibre and protein local share (%), for the years where both can be computed."""
    return cons[["year", "Final Percentage", "Final Percentage - Protein"]]
