"""Figures for the summary notebook. Each function takes pipeline outputs and returns a Figure."""

import matplotlib.pyplot as plt

from . import config

HIST = "#2a6f97"      # observed data
FC = "#e07a5f"        # forecast
TARGET = "#6c757d"    # policy target lines


def _split(ax, df, col, last_obs, label, marker="o"):
    hist, fc = df[df["year"] <= last_obs], df[df["year"] >= last_obs]
    ax.plot(hist["year"], hist[col], marker=marker, ms=3, color=HIST, label=f"{label} (actual)")
    ax.plot(fc["year"], fc[col], marker=marker, ms=3, ls="--", color=FC, label=f"{label} (forecast)")


def _finish(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3)


def save(fig, name):
    """Save a figure to figures/<name>.png."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


def plot_final_percentage(r):
    """Local share of fibre and protein against the 2035 targets (the headline result)."""
    fp = r["final_percentage"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharex=True)
    for ax, col, target, name in [(axes[0], "Final Percentage", config.TARGET_FIBRE_PCT, "Fibre"),
                                  (axes[1], "Final Percentage - Protein", config.TARGET_PROTEIN_PCT, "Protein")]:
        _split(ax, fp, col, 2025, name)
        ax.axhline(target, color=TARGET, ls=":", lw=1.5)
        ax.annotate(f"2035 target: {target}%", (fp["year"].min(), target), xytext=(0, 4),
                    textcoords="offset points", color=TARGET, fontsize=9)
        last = fp.iloc[-1]
        ax.annotate(f"{last[col]:.1f}%", (last["year"], last[col]), xytext=(4, 0),
                    textcoords="offset points", color=FC, fontsize=9, va="center")
        ax.set_ylim(0, target * 1.2)
        _finish(ax, f"{name}: local share of consumption", "%")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    return fig


def plot_land(r):
    land = r["land"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    _split(axes[0], land.dropna(subset=["land area"]), "land area", 2025, "Land area")
    _finish(axes[0], "Total land area", "km²")
    axes[0].legend(frameon=False, fontsize=8)
    sub = land[land["year"] >= 2000]
    axes[1].plot(sub["year"], sub["land_fibrefarm_sqkm"], color=HIST, label="Fibre farms")
    axes[1].plot(sub["year"], sub["land_proteinfarm_sqkm"], color=FC, label="Land-based protein farms")
    axes[1].axvline(2025.5, color=TARGET, ls=":", lw=1)
    _finish(axes[1], "Agricultural land by farm type", "km²")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_farms(r):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    pf = r["protein_farms"][r["protein_farms"]["year"] >= 2019]
    _split(axes[0], pf, "Number of Protein Farms", 2025, "Protein farms")
    _finish(axes[0], "Protein farms (ARIMA)", "farms")
    ff = r["fibre_farms"][r["fibre_farms"]["year"] >= 2019]
    _split(axes[1], ff, "Number of Fibre Farms", 2025, "Fibre farms")
    _finish(axes[1], "Fibre farms (Prophet)", "farms")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_farms_vs_production(r):
    """Number of farms vs local production: the negative relationship that motivated
    modelling production from costs instead of farm counts."""
    lp = r["local_prod_singstat"]
    protein = r["protein_farms"].merge(lp[["year", "Local Production of Protein (Tonnes)"]], on="year").dropna()
    fibre = r["fibre_farms"].merge(lp[["year", "Local Production Of Vegetables (Tonnes)"]], on="year").dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(protein["Number of Protein Farms"], protein["Local Production of Protein (Tonnes)"], color=HIST)
    _finish(axes[0], "Protein farms vs production", "tonnes")
    axes[0].set_xlabel("number of protein farms")
    axes[1].scatter(fibre["Number of Fibre Farms"], fibre["Local Production Of Vegetables (Tonnes)"], color=HIST)
    _finish(axes[1], "Fibre farms vs production", "tonnes")
    axes[1].set_xlabel("number of fibre farms")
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


def plot_production(r):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    veg = r["veg_prod"][r["veg_prod"]["year"] >= 2000]
    _split(axes[0], veg, "local production of veg", 2025, "Vegetables")
    _finish(axes[0], "Local vegetable production (regression)", "tonnes")
    _split(axes[1], r["protein_prod"][r["protein_prod"]["year"] >= 2014], "local production of protein", 2025, "Protein")
    _finish(axes[1], "Local protein production (per-farm output)", "tonnes")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_veg_fit(fit_df):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(fit_df["year"], fit_df["actual"], "o-", ms=3, color=HIST, label="Actual")
    ax.plot(fit_df["year"], fit_df["fitted"], "o--", ms=3, color=FC, label="Fitted (regression)")
    _finish(ax, "Veg production regression: in-sample fit", "tonnes")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_trade(r):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    _split(axes[0, 0], r["fibre_imports"], "Fibre - Import (tonnes)", 2023, "Veg imports")
    _finish(axes[0, 0], "Vegetable imports (stochastic growth)", "tonnes")
    _split(axes[0, 1], r["protein_imports"], "Protein - Import (tonnes)", 2023, "Protein imports")
    _finish(axes[0, 1], "Protein imports (stochastic growth)", "tonnes")
    fe = r["fibre_exports"][r["fibre_exports"]["year"] >= 2000]
    _split(axes[1, 0], fe, "Fibre - Export (tonnes)", 2025, "Veg exports")
    _finish(axes[1, 0], "Vegetable exports (SARIMA)", "tonnes")
    _split(axes[1, 1], r["seafood_exports"], "Seafood Export Volume", 2021, "Seafood exports")
    _finish(axes[1, 1], "Seafood exports (ARIMA)", "tonnes")
    for ax in axes.flat:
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
