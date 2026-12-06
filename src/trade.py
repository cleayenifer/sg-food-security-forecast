"""Food waste, imports and exports: turning the forecast series into the quantities used in
the consumption calculation. The series themselves are forecast in pipeline.py."""

import pandas as pd

from . import config


def split_food_waste(total_full, protein_share=config.PROTEIN_WASTE_SHARE, fibre_share=config.FIBRE_WASTE_SHARE):
    """Total food waste (history + forecast) split into protein and fibre waste by fixed shares."""
    out = total_full.rename(columns={"value": "Total Food Waste (Tonnes)"})[["year", "Total Food Waste (Tonnes)"]].copy()
    out["Protein Waste (Tonnes)"] = out["Total Food Waste (Tonnes)"] * protein_share
    out["Fibre Waste (Tonnes)"] = out["Total Food Waste (Tonnes)"] * fibre_share
    return out


def protein_imports(egg_full, seafood_full, egg_weight=config.EGG_WEIGHT_TONNES):
    """Egg (million pcs) and seafood (tonnes) imports, and total protein imports in tonnes."""
    df = (egg_full.rename(columns={"value": "Egg - Import (million pcs)"})[["year", "Egg - Import (million pcs)"]]
          .merge(seafood_full.rename(columns={"value": "Seafood - Import (tonnes)"})[["year", "Seafood - Import (tonnes)"]],
                 on="year"))
    df["Protein - Import (tonnes)"] = (df["Egg - Import (million pcs)"] * 1_000_000 * egg_weight
                                       + df["Seafood - Import (tonnes)"])
    return df


def veg_share_of_veg_fruit_imports(veg_fruit):
    """Average share of vegetables in combined vegetable + fruit imports."""
    veg = veg_fruit["Veg Imports (thousand tonnes)"]
    return (veg / (veg + veg_fruit["Fruit Imports (thousand tonnes)"])).mean()


def fibre_exports(veg_fruit_full, veg_share):
    """Vegetable exports = combined veg & fruit exports × vegetable share of imports."""
    df = veg_fruit_full.rename(columns={"value": "Vegetables & Fruit"})[["year", "Vegetables & Fruit"]].copy()
    df["Fibre - Export (tonnes)"] = veg_share * df["Vegetables & Fruit"]
    return df


def protein_exports(seafood_full, egg_full):
    """Seafood exports (tonnes) and egg exports (pcs), for the years covered by egg exports."""
    return (seafood_full.rename(columns={"value": "Seafood Export Volume"})[["year", "Seafood Export Volume"]]
            .merge(egg_full.rename(columns={"value": "Egg - Export (pcs)"})[["year", "Egg - Export (pcs)"]],
                   on="year", how="right"))
