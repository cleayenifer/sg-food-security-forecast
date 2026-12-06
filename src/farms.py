"""Number of protein and fibre farms. The counts themselves are forecast in pipeline.py with
the model chosen for each series (see series.py and models.py)."""

import pandas as pd

from . import config


def prepare_farm_counts(farms):
    """Add protein/fibre farm counts and their share of land-based farms."""
    df = farms.copy()
    df["protein farms"] = df["sea-based seafood"] + df["land-based seafood"] + df["hen shell eggs"]
    df["land protein farms"] = df["land-based seafood"] + df["hen shell eggs"]
    df["fibre farms"] = df["vegetables"]
    land_based = df["number of licensed local food farms"] - df["sea-based seafood"]
    df["ratio - land-based protein"] = df["land protein farms"] / land_based
    df["ratio - fibre"] = df["fibre farms"] / land_based
    return df


def split_protein_farms(protein_full, egg_farms=config.EGG_FARMS):
    """Protein farm counts (history + forecast) split into seafood farms and a fixed number
    of egg farms."""
    out = protein_full.rename(columns={"value": "Number of Protein Farms"})[["year", "Number of Protein Farms"]].copy()
    out["Seafood Farms"] = out["Number of Protein Farms"] - egg_farms
    out["Egg Farms"] = egg_farms
    return out.reset_index(drop=True)


def fibre_farms_frame(fibre_full):
    return fibre_full.rename(columns={"value": "Number of Fibre Farms"})[["year", "Number of Fibre Farms"]]
