"""One-at-a-time sensitivity analysis of the scenario assumptions.

Each assumption is set to a low and a high value while everything else stays at its default,
and the 2035 local shares are recomputed. The statistical forecasts are fitted once and reused.
A swing of 0 means the assumption does not reach the final share at all.
"""

import pandas as pd

from . import config
from .pipeline import assemble

# (label, parameter, low, high)
RANGES = [
    ("Leftover share of local production", "avg_leftover", 0.3, 0.5),
    ("Fibre share of food waste (±25%)", "fibre_waste_share", config.FIBRE_WASTE_SHARE * 0.75, config.FIBRE_WASTE_SHARE * 1.25),
    ("Protein share of food waste (±25%)", "protein_waste_share", config.PROTEIN_WASTE_SHARE * 0.75, config.PROTEIN_WASTE_SHARE * 1.25),
    ("Years averaged for output per protein farm", "protein_per_farm_years", 2, 5),
    ("Land area target 2030 (km²)", "land_target_2030", 755, 780),
    ("Farming share of land, growth (pp/yr)", "agri_land_pct_step", 0.0, 0.10),
    ("Veg farm labour, extra growth (%/yr)", "veg_labour_growth", -0.02, 0.02),
    ("CPI after 2025 (pp shift)", "cpi_shift_pp", -1.0, 1.0),
    ("Grant growth from 2026", "grant_growth_rate", 0.0, 0.05),
    ("Sale price markup", "markup", 0.3, 0.7),
    ("Veg land cost change ($/m² per yr)", "veg_land_cost_change", -1.0, 0.0),
]


def _shares(r, year):
    fp = r["final_percentage"].set_index("year").loc[year]
    return fp["Final Percentage"], fp["Final Percentage - Protein"]


def one_at_a_time(base, ranges=RANGES, year=config.FORECAST_END, params=None):
    """Tornado table for the 2035 shares. `base` is a run_pipeline() result; `params`
    overrides apply to every run (e.g. {"veg_production_method": "regression"})."""
    inputs, forecasts = base["inputs"], base["forecasts"]
    common = {**base["params"], **(params or {})}
    f0, p0 = _shares(assemble(inputs, forecasts, common), year)
    rows = []
    for label, key, lo, hi in ranges:
        f_lo, p_lo = _shares(assemble(inputs, forecasts, {**common, key: lo}), year)
        f_hi, p_hi = _shares(assemble(inputs, forecasts, {**common, key: hi}), year)
        rows.append({"assumption": label, "default": common[key], "low": lo, "high": hi,
                     "fibre @low": f_lo, "fibre @high": f_hi, "fibre swing": abs(f_hi - f_lo),
                     "protein @low": p_lo, "protein @high": p_hi, "protein swing": abs(p_hi - p_lo)})
    out = pd.DataFrame(rows)
    out.attrs.update(fibre_base=f0, protein_base=p0, year=year)
    return out.sort_values(["fibre swing", "protein swing"], ascending=False).reset_index(drop=True)
