"""Figures for the summary notebook. Each function returns a matplotlib Figure."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from . import config
from .series import SERIES

HIST = "#2a6f97"      # observed data
FC = "#e07a5f"        # forecast
ALT = "#81b29a"       # alternative model
TARGET = "#6c757d"    # policy target lines


def _finish(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=11)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def _split(ax, df, col, last_obs, label, color=FC, marker="o"):
    hist, fc = df[df["year"] <= last_obs], df[df["year"] >= last_obs]
    ax.plot(hist["year"], hist[col], marker=marker, ms=3, color=HIST, label=f"{label} (actual)")
    ax.plot(fc["year"], fc[col], marker=marker, ms=3, ls="--", color=color, label=f"{label} (forecast)")


def save(fig, name):
    """Save a figure to figures/<name>.png."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


# ---------------------------------------------------------------- headline
def plot_final_percentage(r, mc=None, title_suffix="", band=(25, 75)):
    """Local share of fibre and protein vs the 2035 targets, with a Monte Carlo band
    (default the middle 50% of simulations; the 90% range is in the tables)."""
    fp = r["final_percentage"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, col, key, target, name in [
            (axes[0], "Final Percentage", "fibre", config.TARGET_FIBRE_PCT, "Fibre"),
            (axes[1], "Final Percentage - Protein", "protein", config.TARGET_PROTEIN_PCT, "Protein")]:
        if mc is not None:
            lo, hi = band
            b = mc[mc["year"] >= 2025]
            ax.fill_between(b["year"], b[f"{key} p{lo}"], b[f"{key} p{hi}"], color=FC, alpha=0.18,
                            lw=0, label=f"middle {hi - lo}% of simulations")
        _split(ax, fp, col, 2025, name)
        ax.axhline(target, color=TARGET, ls=":", lw=1.5)
        ax.annotate(f"2035 target: {target}%", (fp["year"].min(), target), xytext=(0, 4),
                    textcoords="offset points", color=TARGET, fontsize=9)
        last = fp.iloc[-1]
        ax.annotate(f"{last[col]:.1f}%", (last["year"], last[col]), xytext=(4, 0),
                    textcoords="offset points", color=FC, fontsize=9, va="center")
        top = max(target * 1.25, fp[col].max() * 1.15, (mc[f"{key} p{band[1]}"].max() * 1.1) if mc is not None else 0)
        ax.set_ylim(0, top)
        _finish(ax, f"{name}: local share of consumption{title_suffix}", "%")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- model selection
def plot_backtest(bt, selected):
    """MASE of every candidate model for each series; the selected model is filled."""
    series = list(dict.fromkeys(bt["series"]))
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(series) + 1.2))
    for i, s in enumerate(series):
        g = bt[(bt["series"] == s) & (bt["status"] == "ok")]
        for _, row in g.iterrows():
            chosen = row["model"] == selected[s]
            ax.scatter(row["MASE"], i, s=60 if chosen else 28, zorder=3 if chosen else 2,
                       color=FC if chosen else "white", edgecolor=FC if chosen else HIST, lw=1.2)
        ax.annotate(selected[s], (g["MASE"].max(), i), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=8, color=FC)
    ax.axvline(1, color=TARGET, ls=":", lw=1)
    ax.set_yticks(range(len(series)))
    ax.set_yticklabels([SERIES[s].label for s in series])
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(right=bt["MASE"].max() * 4)
    ax.set_xlabel("MASE, rolling-origin backtest (log scale; lower is better, 1 = one-step naive error)")
    _finish(ax, "Backtest error of each candidate model (filled = selected)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_series_forecasts(r, n=500, seed=config.RANDOM_SEED):
    """Every statistically forecast series: history, forecast, and 90% simulated band."""
    names = [n_ for n_, s in SERIES.items() if s.used_in_final]
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.3 * rows))
    rng = np.random.RandomState(seed)
    for ax, name in zip(axes.flat, names):
        f = r["forecasts"][name]
        years, values = f["years"], f["values"]
        start = max(years[0], years[-1] - 25)
        keep = years >= start
        ax.plot(years[keep], values[keep], "o-", ms=2.5, color=HIST, label="actual")
        fy = f["frame"].loc[f["frame"]["forecast"], "year"].values
        sims = np.maximum(f["model"].simulate(len(fy), n, rng), 0)
        ax.fill_between(fy, np.percentile(sims, 5, axis=0), np.percentile(sims, 95, axis=0),
                        color=FC, alpha=0.18, lw=0, label="90% band")
        ax.plot(np.r_[years[-1], fy], np.r_[values[-1], f["forecast"]], "o--", ms=2.5, color=FC, label="forecast")
        _finish(ax, f"{SERIES[name].label}: {f['model_name']}", SERIES[name].unit)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- veg regression
def plot_veg_specs(summary, selected):
    """Backtest MASE of each regression spec and the two benchmarks."""
    t = summary.sort_values("MASE", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(t) + 1.2))
    colors = [FC if m == selected else (ALT if m in ("Naive", "DampedTrend") else HIST) for m in t.index]
    ax.barh(range(len(t)), t["MASE"], color=colors, alpha=0.85)
    for i, (m, row) in enumerate(t.iterrows()):
        note = f"  {row['MASE']:.2f}" + ("" if row["origins"] >= 10 else f"  (only {int(row['origins'])} origins)")
        ax.annotate(note, (row["MASE"], i), va="center", fontsize=8)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t.index, fontsize=9)
    ax.axvline(1, color=TARGET, ls=":", lw=1)
    ax.set_xlabel("MASE, rolling-origin backtest 2005–2022, 1–3 years ahead (lower is better)")
    _finish(ax, "Veg production: regression specs vs benchmarks (orange = selected, green = benchmarks)")
    ax.margins(x=0.25)
    fig.tight_layout()
    return fig


def plot_veg_methods(runs):
    """Veg production forecasts from several runs: list of (result, label)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    r0 = runs[0][0]
    hist = r0["veg_prod"][(r0["veg_prod"]["year"] >= 1991) & (r0["veg_prod"]["year"] <= 2025)]
    ax.plot(hist["year"], hist["local production of veg"], "o-", ms=3, color=HIST, label="Actual")
    for (r, label), color in zip(runs, [FC, ALT, TARGET, "#b5838d"]):
        fc = r["veg_prod"][r["veg_prod"]["year"] >= 2025]
        ax.plot(fc["year"], fc["local production of veg"], "o--", ms=3, color=color, label=label)
    _finish(ax, "Local vegetable production forecasts", "tonnes")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- solver
def plot_tradeoff(df, xkey, ykey, xlabel, ylabel, title, x_pct=False, y_pct=False, default=None):
    """Combinations of two levers that just reach a target (above the line = target met)."""
    d = df.dropna()
    fx = 100 if x_pct else 1
    fy = 100 if y_pct else 1
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(d[xkey] * fx, d[ykey] * fy, "o-", color=FC, label="just reaches the target")
    if default is not None:
        ax.scatter([default[0] * fx], [default[1] * fy], color=HIST, zorder=3, label="current assumptions")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    _finish(ax, title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- sensitivity
def plot_tornado(table, key="fibre", title=""):
    """Horizontal bars from the low to the high value of each assumption (2035 share)."""
    t = table[table[f"{key} swing"] > 1e-9].sort_values(f"{key} swing")
    base = table.attrs[f"{key}_base"]
    fig, ax = plt.subplots(figsize=(9, 0.5 * max(len(t), 1) + 1.2))
    for i, (_, row) in enumerate(t.iterrows()):
        lo, hi = row[f"{key} @low"], row[f"{key} @high"]
        ax.barh(i, hi - base, left=base, color=FC, alpha=0.8)
        ax.barh(i, lo - base, left=base, color=HIST, alpha=0.8)
        ax.annotate(f"{row['low']:.3g} → {lo:.1f}%", (min(lo, hi), i), xytext=(-4, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8)
        ax.annotate(f"{row['high']:.3g} → {hi:.1f}%", (max(lo, hi), i), xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8)
    ax.axvline(base, color="black", lw=1)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels(t["assumption"], fontsize=9)
    ax.set_xlabel(f"2035 {key} local share (%)   blue = low value, orange = high value")
    _finish(ax, title or f"Sensitivity of 2035 {key} share (base {base:.1f}%)")
    ax.margins(x=0.35)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------- context
def plot_land(r):
    land = r["land"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    _split(axes[0], land.dropna(subset=["land area"]), "land area", 2025, "Land area")
    _finish(axes[0], "Total land area (interpolated to the 2030 target)", "km²")
    axes[0].legend(frameon=False, fontsize=8)
    sub = land[land["year"] >= 2000]
    axes[1].plot(sub["year"], sub["land_fibrefarm_sqkm"], color=HIST, label="Fibre farms")
    axes[1].plot(sub["year"], sub["land_proteinfarm_sqkm"], color=FC, label="Land-based protein farms")
    axes[1].axvline(r["veg_train_end"] + 0.5, color=TARGET, ls=":", lw=1)
    _finish(axes[1], "Agricultural land by farm type (assumed after the dotted line)", "km²")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_farms_vs_production(r):
    """Observed farm counts vs local production (2019–2025 only)."""
    lp = r["inputs"]["local_prod_singstat"]
    farms = r["farms"][["year", "protein farms", "fibre farms"]].astype({"year": int})
    d = farms.merge(lp[["year", "Local Production of Protein (Tonnes)", "Local Production Of Vegetables (Tonnes)"]]
                    .astype({"year": int}), on="year").dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, x, y, name in [(axes[0], "protein farms", "Local Production of Protein (Tonnes)", "Protein"),
                           (axes[1], "fibre farms", "Local Production Of Vegetables (Tonnes)", "Fibre")]:
        ax.scatter(d[x], d[y].astype(float), color=HIST)
        for _, row in d.iterrows():
            ax.annotate(str(row["year"]), (row[x], float(row[y])), xytext=(3, 3), textcoords="offset points", fontsize=7)
        _finish(ax, f"{name} farms vs production (observed)", "tonnes")
        ax.set_xlabel(f"number of {name.lower()} farms")
    fig.tight_layout()
    return fig


def plot_costs(r):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    _split(axes[0], r["veg_land_cost"], "land cost (veg)", 2025, "Veg")
    _finish(axes[0], "Veg farm land cost", "$ per ha")
    _split(axes[1], r["elec_cost"], "LT", 2025, "Low tension")
    _finish(axes[1], "Electricity tariff", "cents/kWh")
    lc = r["labour_cost"][r["labour_cost"]["year"] >= 2000]
    _split(axes[2], lc, "labour cost (veg)", 2025, "Veg")
    _finish(axes[2], "Labour cost, veg farms", "$")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_committed_funding(r):
    """Committed government budget per year (context only; not a model input)."""
    f = r["committed_funding"]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(f["year"], f["farm grants"] / 1e6, color=HIST, label="Farm grants")
    ax.bar(f["year"], f["R&D"] / 1e6, bottom=f["farm grants"] / 1e6, color=ALT, label="R&D")
    _finish(ax, "Committed government budget for agri-food (budget spread over programme dates)", "$ million")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_consumption(r):
    c = r["consumption"].dropna(subset=["Final Percentage"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, cat in [(axes[0], "Fibre"), (axes[1], "Protein")]:
        ax.plot(c["year"], c[f"{cat} - Total Consumption (tonnes)"], color=HIST, label="Total consumption")
        ax.plot(c["year"], c[f"Amount of Locally Produced {cat} Consumed (tonnes)"], color=FC,
                label="Locally produced, consumed")
        ax.axvline(2025.5, color=TARGET, ls=":", lw=1)
        _finish(ax, f"{cat}: consumption", "tonnes")
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig
