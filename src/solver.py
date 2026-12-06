"""What would it take? Solve for the decision levers that reach the 2035 targets.

Two questions, answered for fibre and protein separately:

1. Single lever: how far must one lever move, everything else at default, for the 2035
   share to reach the target? (Root finding on the point forecast; optionally on a Monte
   Carlo percentile, e.g. "reach the target with 80% probability".)
2. Trade-off: for each value of one lever, how much of another is needed (a curve of
   combinations that just reach the target).
3. Combination: the smallest combined change across several levers that reaches the
   target(s), where "smallest" = sum of squared changes, each measured in units of the
   lever's `scale`. The answer depends on those scales, which are a judgement: treat it
   as one illustrative combination, and use the trade-off curves for the full picture.

Only levers that reach the final share through the model can be solved for. Government
grants and the sale price markup have no measurable effect on production in the data
(see veg_regression.py), so they are not levers here.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize

from . import config, uncertainty
from .pipeline import assemble


@dataclass
class Lever:
    key: str            # parameter name in config.default_params()
    label: str
    lo: float           # search bounds
    hi: float
    scale: float        # "one unit of effort" for the combined solve
    unit: str = ""


FIBRE_LEVERS = [
    Lever("agri_land_pct_step", "Farmland: growth in farming share of land", 0.0, 1.0, 0.05, "pp/yr"),
    Lever("veg_yield_uplift", "Veg output per hectare: extra growth", 0.0, 0.30, 0.01, "/yr"),
    Lever("avg_leftover", "Leftover share of local food", 0.0, config.AVG_LEFTOVER, 0.10, "share"),
]
PROTEIN_LEVERS = [
    # more seafood farms and more output per farm act identically in the model (both scale
    # seafood output), so one lever covers both
    Lever("seafood_farm_growth", "Seafood output: extra growth (farms or output per farm)", 0.0, 0.60, 0.01, "/yr"),
    Lever("egg_output_growth", "Egg output: growth", 0.0, 0.30, 0.01, "/yr"),
    Lever("avg_leftover", "Leftover share of local food", 0.0, config.AVG_LEFTOVER, 0.10, "share"),
]
TARGETS = {"fibre": ("Final Percentage", config.TARGET_FIBRE_PCT),
           "protein": ("Final Percentage - Protein", config.TARGET_PROTEIN_PCT)}


class Solver:
    """Wraps a pipeline run (inputs + fitted forecasts) so scenarios can be re-assembled fast."""

    def __init__(self, base, year=config.FORECAST_END, params=None):
        self.inputs, self.forecasts = base["inputs"], base["forecasts"]
        self.params = {**base["params"], **(params or {})}
        self.year = year

    def run(self, overrides=None):
        return assemble(self.inputs, self.forecasts, {**self.params, **(overrides or {})})

    def share(self, which, overrides=None):
        col, _ = TARGETS[which]
        return float(self.run(overrides)["final_percentage"].set_index("year").loc[self.year, col])

    def mc_share(self, which, overrides=None, q=50, n=500):
        """Monte Carlo percentile q of the share in `year` (common random numbers via fixed seed)."""
        r = self.run(overrides)
        years, fib, pro = uncertainty.simulate_final_shares(r, n=n, seed=config.RANDOM_SEED)
        j = int(np.where(years == self.year)[0][0])
        return float(np.percentile((fib if which == "fibre" else pro)[:, j], q))

    def probability(self, which, overrides=None, n=1000):
        r = self.run(overrides)
        years, fib, pro = uncertainty.simulate_final_shares(r, n=n, seed=config.RANDOM_SEED)
        return uncertainty.target_probability(years, fib, pro, self.year)[which]

    # ------------------------------------------------------------ single lever
    def solve_single(self, which, lever, confidence=None):
        """Lever value at which the 2035 share hits the target (others at default).

        confidence=None solves on the point forecast; e.g. 0.8 solves for the value where 80%
        of simulated paths reach the target. Returns a dict; value is None if the target
        can't be reached within the lever's bounds.
        """
        _, target = TARGETS[which]
        f = ((lambda x: self.share(which, {lever.key: x}) - target) if confidence is None else
             (lambda x: self.mc_share(which, {lever.key: x}, q=100 * (1 - confidence)) - target))
        default = self.params[lever.key]
        at_lo, at_hi = f(lever.lo) + target, f(lever.hi) + target
        out = {"lever": lever.label, "key": lever.key, "unit": lever.unit, "default": default,
               "bounds": (lever.lo, lever.hi), "share at bounds": (at_lo, at_hi), "value": None}
        if f(default) >= 0:
            out.update(value=default, note="already reached at default")
        elif (at_lo - target) * (at_hi - target) > 0:
            out["note"] = "not reachable within bounds"
        else:
            out.update(value=brentq(f, lever.lo, lever.hi, xtol=1e-5), note="")
        return out

    def single_lever_table(self, which, levers=None, confidence=None):
        levers = levers or (FIBRE_LEVERS if which == "fibre" else PROTEIN_LEVERS)
        rows = []
        for lv in levers:
            s = self.solve_single(which, lv, confidence)
            rows.append({"lever": s["lever"], "unit": s["unit"], "default": s["default"], "needed": s["value"],
                         f"2035 share at {lv.lo:g}": s["share at bounds"][0],
                         "2035 share at bound max": s["share at bounds"][1], "note": s["note"]})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ trade-off
    def tradeoff(self, which, lever_x, lever_y, xs):
        """For each value of lever_x, the value of lever_y needed to reach the target."""
        rows = []
        for x in xs:
            sub = Solver.__new__(Solver)
            sub.inputs, sub.forecasts, sub.year = self.inputs, self.forecasts, self.year
            sub.params = {**self.params, lever_x.key: x}
            rows.append({lever_x.key: x, lever_y.key: sub.solve_single(which, lever_y)["value"]})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ combination
    def solve_combined(self, which, levers=None):
        """Least-effort combination of levers on the point forecast. `which` is "fibre",
        "protein" or "both" (both targets at once, sharing the leftover lever)."""
        if levers is None:
            levers = {"fibre": FIBRE_LEVERS, "protein": PROTEIN_LEVERS,
                      "both": FIBRE_LEVERS[:-1] + PROTEIN_LEVERS}[which]
        goals = ["fibre", "protein"] if which == "both" else [which]
        x0 = np.array([self.params[lv.key] for lv in levers], dtype=float)
        scales = np.array([lv.scale for lv in levers])
        bounds = [(lv.lo, lv.hi) for lv in levers]
        to_params = lambda x: {lv.key: float(v) for lv, v in zip(levers, x)}
        cons = [{"type": "ineq", "fun": (lambda x, g=g: self.share(g, to_params(x)) - TARGETS[g][1])} for g in goals]
        if all(c["fun"](x0) >= 0 for c in cons):
            x = x0
        else:
            best = np.array([b[0] if lv.key == "avg_leftover" else b[1] for lv, b in zip(levers, bounds)])
            res = minimize(lambda x: np.sum(((x - x0) / scales) ** 2), x0 + 0.5 * (best - x0), method="SLSQP",
                           bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-6})
            x = res.x
        shares = {g: self.share(g, to_params(x)) for g in goals}
        table = pd.DataFrame({"lever": [lv.label for lv in levers], "unit": [lv.unit for lv in levers],
                              "effort unit": scales, "default": x0, "combined solution": x})
        table.attrs.update(shares=shares, feasible=all(shares[g] >= TARGETS[g][1] - 1e-3 for g in goals),
                           params=to_params(x))
        return table


def describe_farmland(solver, step):
    """Translate a farmland growth rate into land for fibre farms and farming share in 2035."""
    r = solver.run({"agri_land_pct_step": step})
    row = r["land"].set_index("year").loc[solver.year]
    base = solver.run()["land"].set_index("year").loc[2025]
    return {"farming share of land 2035 (%)": row["% of agricultural land"],
            "fibre farm land 2035 (km²)": row["land_fibrefarm_sqkm"],
            "vs 2025 (×)": row["land_fibrefarm_sqkm"] / base["land_fibrefarm_sqkm"]}
