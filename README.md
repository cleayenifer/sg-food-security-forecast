# Can Singapore Feed Itself?

**Forecasting Singapore's progress toward its food security targets, from "30 by 30" to the revised 2035 goals.**

> This project grew out of a topic first explored in a group course project (Excel-based). This version is my own independent rebuild in Python and R, updated for the revised 2035 targets, and was presented at the Singapore Rising Scholars Conference.

<!-- Swap in your best chart here once it's in /figures -->
<!-- ![Forecast vs target](figures/main_forecast.png) -->

## The question

In 2019, Singapore launched **"30 by 30"**: a goal to produce 30% of its food locally by 2030. In 2025 it was replaced by two narrower targets for **2035**:

| Category | What counts | Local share (2024) | 2035 target |
|---|---|---|---|
| **Fibre** | Fresh leafy and fruited vegetables, bean sprouts, mushrooms | ~8% | **20%** |
| **Protein** | Hen shell eggs, seafood (fish and crustaceans) | ~26% | **30%** |

*2024 shares from the Singapore Food Agency (SFA).*

On paper the new targets look easier: five more years, and a lower bar for fibre. But land is still scarce and production costs keep rising. **So can Singapore actually hit them, and if not, what would it take?** The revised plan is recent and has barely been studied quantitatively, so this project builds a model to find out.

## Key findings

<!-- Lead with numbers. Example shape: "At current trends, local production of X reaches Y% by 2035, short of the Z% target." -->

- Finding 1
- Finding 2
- Finding 3

## Data

All data is publicly available.

| Dataset | Source |
|---|---|
| Local production, consumption and trade (*Singapore Food Statistics*, 2021–2024) | SFA |
| Local production series | SingStat |
| Total land area | SingStat, data.gov.sg |
| Agricultural land (% of land, km²) | World Bank |
| Number and size of land- and sea-based farms | SFA farm listings, news reports |
| Government grants to farms (R&D and operations) | Compiled by hand from public announcements |
| Unit labour cost index | SingStat |
| Inflation (CPI) | IMF |
| Electricity tariffs | SP Group, data.gov.sg |
| Energy use by food category | Ecosperity (2019) |
| Food waste | NEA |
| Egg exports (HS 040721) | UN Comtrade |
| Seafood exports | Statista |
| Policy targets and definitions | SFA (Minister Grace Fu's 2025 speech), CNA, The Straits Times |

See [`data/README.md`](data/README.md) for download links and notes.

## Method

<!-- Optional: add the influence diagram from the paper here, e.g. ![Influence diagram](figures/influence_diagram.png) -->

The whole model works towards one number for each category:

```
local share = locally produced food consumed / total consumption
```

### 1. Supply: how much can local farms produce?

- **Farmland.** Total land area is forecast with ARIMA, then multiplied by the share of land set aside for farming. That share grows at a fixed annual rate, which is one of the levers the model can adjust.

  ```
  agricultural land = total land area × % of land for farming
  ```

- **Revenue per hectare.** Sale price × productivity. The sale price is the cost price plus a 50% markup, adjusted for inflation.

  ```
  revenue per ha = sale price × productivity (tonnes/ha)
  ```

- **Productivity.** Local production divided by the farm area in use (number of farms × average farm size). Average farm size is regressed on average government funding per farm, built from a hand-compiled list of grants.
- **Local production.** A separate regression model each for fibre, seafood and eggs. The final specifications were chosen by adjusted R² and coefficient significance.
- **What actually gets eaten.** Local production minus the share that goes to waste:

  ```
  locally produced food consumed = (1 − average % leftover) × local production
  ```

### 2. Demand: how much does Singapore consume?

Total consumption is imported plus locally produced food, minus exports and food waste.

Each trade series is forecast with the method that fits how it behaves:

| Series | Method | Why |
|---|---|---|
| Fibre exports | SARIMA | Clear seasonal pattern |
| Seafood exports | ARIMA | Trend and autocorrelation, but no strong seasonality |
| Egg exports and all imports | Stochastic growth model | Short, volatile series (only 5 years of egg exports), so ARIMA is unreliable. The model uses average past growth plus random shocks, partly anchored to a long-run linear trend. |

Two extra steps:

- **Isolating vegetable exports.** Export data lumps vegetables and fruits together, so vegetable exports are estimated using the historical share of vegetables in combined vegetable-and-fruit imports.
- **Food waste.** Total food waste × each category's share of waste, using 2019 shares.

### 3. What would it take?

Beyond asking whether the targets will be met, the model solves for the values of three levers needed to reach them:

1. Percentage increase in government subsidies from 2026
2. Percentage of land allocated to food production
3. Sale price markup on locally produced food

## Repo structure

```
├── data/
│   ├── raw/                 # input files (git-ignored, see "Data files" below)
│   └── processed/           # outputs written by the pipeline (git-ignored)
├── notebooks/
│   ├── summary.ipynb        # runs the model, shows results, plots and evaluation
│   └── archive/             # the original all-in-one exploration notebook, for reference
├── src/
│   ├── config.py            # file paths and every model assumption in one place
│   ├── data_loading.py      # reads the Excel tables, the SingStat CSV and hand-compiled series
│   ├── forecasting.py       # shared helpers: CPI indexing, linear trend, stochastic growth model
│   ├── land.py              # total land, agricultural land, land for protein / fibre farms
│   ├── farms.py             # farm counts and their forecasts (ARIMA, Prophet)
│   ├── costs.py             # land/rent, electricity, labour, government funding
│   ├── prices.py            # cost and sale prices, import costs
│   ├── production.py        # local production forecasts (veg regression, protein per farm)
│   ├── trade.py             # food waste, imports, exports
│   ├── consumption.py       # net imports, total consumption, final local share
│   ├── evaluation.py        # metrics (MAE, RMSE, MAPE, bias, R²) and holdout backtests
│   ├── plotting.py          # figures used in the notebook and saved to figures/
│   └── pipeline.py          # runs everything end to end
├── figures/                 # charts produced by the summary notebook
└── requirements.txt
```

## How to run

**1. Get the code and install the dependencies** (Python 3.12 recommended; a virtual environment or conda env is a good idea):

```bash
git clone https://github.com/cleayenifer/sg-food-security-forecast.git
cd sg-food-security-forecast
pip install -r requirements.txt
```

> `prophet` and `pmdarima` are the heaviest installs. If `pip` has trouble with them on Windows, `conda install -c conda-forge prophet pmdarima` usually works.

**2. Add the data files.** Data files are not committed to the repo. Put these in `data/raw/`:

| File | Contents |
|---|---|
| `dataset_feeder.xlsx` | Compiled workbook. Each dataset is a named Excel table (`land`, `farms`, `CPI`, `land_cost`, `elec_cost`, `ulc`, `agri_percent_employment`, `employment`, `gov_grants`, `local_prod`, `import_cost`, `exports`, `seafood_exp`) |
| `local production.csv` | SingStat M890721 local production download, unedited |

Sources for each dataset are listed in [`data/README.md`](data/README.md).

**3. Run the model**, either from the command line:

```bash
python -m src.pipeline
```

This prints the yearly local share of fibre and protein and writes these files to `data/processed/`:

- `final_percentage.csv`: local share (%) of fibre and protein by year
- `consumption.csv`: the full consumption table behind those percentages
- `veg_local_prod.csv`: the feature table used to estimate the vegetable regression in R

**or** open the notebook to see the results, figures and evaluation:

```bash
jupyter notebook notebooks/summary.ipynb
```

Run all cells. The figures are saved to `figures/`.

**4. Change the assumptions.** Every assumption, such as the land target, the yearly growth of the farming land share, grant growth, markup, the leftover factor and waste shares, is in `src/config.py`. Edit a value there and re-run the pipeline or the notebook.

The vegetable regression coefficients were estimated in R from `veg_local_prod.csv` and are stored in `VEG_REGRESSION_COEFS` in `src/production.py`. If you re-estimate the model, update them there.

## Limitations & next steps

**Data limitations**

- **Fibre categories aren't split out.** Official statistics report vegetables as one combined category (fresh and chilled) and don't separate leafy vegetables, fruited vegetables, bean sprouts and mushrooms. The model assumes this category covers all four.
- **Seafood forms are lumped together.** The targets don't say whether chilled seafood counts, but production data combines live and chilled, so both are included.
- **Short time series.** *Singapore Food Statistics* only covers 2021–2024, farm counts only go back to 2019, and egg exports have just 5 data points.
- **Fixed waste shares.** Each category's share of food waste is held at its 2019 level.

**Next steps**

- Refine the regression coefficients and parameter estimates
- Run full data validation and sensitivity analysis on the key assumptions
- Test how results change under different subsidy, land and pricing scenarios

---

Built by **Clea Yenifer** · [LinkedIn](https://www.linkedin.com/in/cleayenifer)
