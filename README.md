# Can Singapore Feed Itself?

**Forecasting Singapore's progress toward its food security targets, from "30 by 30" to the revised 2035 goals.**

> This project grew out of a topic first explored in a group course project (Excel-based). This version is my own independent rebuild in Python, updated for the revised 2035 targets, and was presented at the Singapore Rising Scholars Conference.

![Local share of fibre and protein vs the 2035 targets](figures/final_percentage.png)

## The question

In 2019, Singapore launched **"30 by 30"**: a goal to produce 30% of its food locally by 2030. In 2025 it was replaced by two narrower targets for **2035**:

| Category | What counts | Local share (2024) | 2035 target |
|---|---|---|---|
| **Fibre** | Fresh leafy and fruited vegetables, bean sprouts, mushrooms | ~8% | **20%** |
| **Protein** | Hen shell eggs, seafood (fish and crustaceans) | ~26% | **30%** |

*2024 shares from the Singapore Food Agency (SFA).*

On paper the new targets look easier: five more years, and a lower bar for fibre. But land is still scarce and production costs keep rising. **So can Singapore actually hit them, and if not, what would it take?** The revised plan is recent and has barely been studied quantitatively, so this project builds a model to find out.

## Key findings

On SFA's measure of local share, at current trends:

- **Protein is on track.** The central forecast reaches **31.7%** in 2035, against the 30% target, crossing it around 2032. Across 1,000 simulated futures, about **77%** reach the target, and the middle half of outcomes lies between 30% and 34%.
- **Fibre is a toss-up.** The central forecast reaches **22.6%**, against the 20% target, but only about **45%** of simulations reach the target. The middle half lies between 10% and 34%. Vegetable production is hard to forecast ten years out, and a simpler forecasting model puts fibre at only about 8%.
- **Making fibre likely takes a lot.** Reaching 20% with 80% confidence needs farmland for vegetables to grow about 4.7× by 2035, or about 11.5% a year of extra yield growth, or a mix of the two. At the cost per tonne of recent farm projects, that's roughly **$1.9 billion** of investment (range $1.3–4.1 billion), against **$422 million** of government budget committed in 2014–2025. For protein, the same confidence needs only a small rise in egg output (about $8 million).
- **The measure matters.** If local food is assumed to be wasted at the same rate as imported food, fibre reaches only 13% and protein 23% by 2035, and both targets are missed.

## Data

All data is publicly available.

| Dataset | Source |
|---|---|
| Local production, consumption and trade (*Singapore Food Statistics*, 2021–2024) | SFA |
| Local production series | SingStat |
| Total land area | SingStat, data.gov.sg |
| Agricultural land (% of land, km²) | World Bank |
| Number and size of land- and sea-based farms | SFA farm listings, news reports |
| Government grants to farms (R&D and operations), as committed budgets; context only | Compiled by hand from public announcements |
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
local share = local production / (local production + imports − exports − waste)
```

This is SFA's measure: all local production counts as consumed, and the model reproduces SFA's published 2024 shares with it. The 2035 targets are set on the same measure. As a sensitivity, a stricter measure assumes local food is wasted at the same rate as imported food, which gives local production / (local production + imports − exports).

### 1. Supply: how much can local farms produce?

- **Farmland.** Total land area follows a straight line to the government's 2030 land-area target, then continues at the same slope. It is multiplied by the share of land set aside for farming, which grows at a fixed annual rate (one of the levers the model can adjust), and split between protein and fibre farms.

  ```
  agricultural land = total land area × % of land for farming
  ```

- **Local production.** Vegetables: a log partial-adjustment regression (log production on last year's log production, log land for fibre farms and log labour cost). It was chosen from seven specifications by rolling-origin backtest and beats the naive and damped-trend benchmarks. Land and labour are not statistically significant, so for "what it takes" the farmland lever assumes output scales with land at the forecast yield. Other drivers were tested by adding them to this model and excluded: the electricity tariff and committed government funding are not significant, and the local veg price is significant only because price = value ÷ volume moves mechanically with volume. Veg land cost (6 observed years) and the sale price markup (an assumption with no data) could not be tested. Protein: average output per farm over the last 3 years × forecast number of farms.

### 2. Demand: how much does Singapore consume?

Total consumption is imported plus locally produced food, minus exports and food waste.

Each statistically forecast series (farm counts, imports, exports, food waste, employment, veg production) uses the model with the lowest out-of-sample error in a rolling-origin backtest. The candidates are the historical mean, last value, drift, a straight-line trend, a damped trend, ARIMA, and the model originally used for that series (SARIMA, auto-ARIMA, a stochastic growth model). Prophet, originally used for the fibre farm count, lost its backtest and was dropped. The chosen models are in `config.MODEL_CHOICE`.

Two extra steps:

- **Isolating vegetable exports.** Export data lumps vegetables and fruits together, so vegetable exports are estimated using the historical share of vegetables in combined vegetable-and-fruit imports.
- **Food waste.** Total food waste × each category's share of waste, using 2019 shares.

### 3. Validation and uncertainty

- **Backtesting.** Rolling-origin backtests (fit on years up to an origin, forecast the next 1–3 years, move the origin forward) scored by MASE, with simple benchmarks as candidates. Several series have only 5–8 points, so their model choice rests on 2–3 forecasts.
- **Regression tests.** Each candidate vegetable regression is backtested on the same rolling origins (2005–2022, 1–3 years ahead) against naive and damped-trend benchmarks, with coefficients, p-values and residual autocorrelation reported.
- **Monte Carlo.** 1,000 simulated futures for every forecast series give the probability of reaching each target, the middle 50% of outcomes (shown on the headline chart) and the 90% range (in the tables). The fibre upper tail is not realistic, because the model has no capacity limit on vegetable production.
- **Sensitivity.** Each scenario assumption (land, waste shares, CPI, labour cost growth, etc.) is varied one at a time.

### 4. What would it take?

`src/solver.py` re-runs the model to find the lever values that reach each 2035 target: one lever at a time, on the central forecast or with 80% probability across simulations, and trade-off curves between two levers. On SFA's measure both central forecasts already reach the targets, so the useful question is what it takes to reach them with 80% confidence. The levers are farmland growth, veg yield growth, seafood output growth and egg output growth.

**Investment needed.** The extra 2035 production each target needs is multiplied by the investment per tonne of new annual capacity, taken from real farm projects (sheet `funding`: three vegetable farms and two egg farms, in 2025 dollars). The low, median and high project give a range. These are total project costs, not government funding alone.

Government funding is not a model input (it was tested in the regression and showed no significant effect). The compiled grants (committed budgets spread over each programme's dates) are shown for context only, alongside the results.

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
│   ├── forecasting.py       # helpers for assumption-driven projections (CPI indexing)
│   ├── models.py            # forecasting models behind one interface (fit / forecast / simulate)
│   ├── series.py            # the statistically forecast series, their candidate models and backtest settings
│   ├── land.py              # total land, agricultural land, land for protein / fibre farms
│   ├── farms.py             # farm counts by type
│   ├── costs.py             # land, electricity and labour costs; investment per tonne; committed funding (context)
│   ├── prices.py            # import costs and value of local production
│   ├── production.py        # veg feature table, protein output per farm
│   ├── trade.py             # food waste, imports, exports (from the forecast series)
│   ├── consumption.py       # net imports, total consumption, final local share
│   ├── evaluation.py        # metrics, rolling-origin backtests, model selection
│   ├── uncertainty.py       # Monte Carlo bands for the final shares
│   ├── sensitivity.py       # one-at-a-time sensitivity of the scenario assumptions
│   ├── veg_regression.py    # veg production regression specs, recursive forecasts, backtests
│   ├── solver.py            # what it takes: lever values and investment needed to reach the targets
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

> `pmdarima` is the heaviest install. If `pip` has trouble with it on Windows, `conda install -c conda-forge pmdarima` usually works.

**2. Add the data files.** Data files are not committed to the repo. Put these in `data/raw/`:

| File | Contents |
|---|---|
| `dataset_feeder.xlsx` | Compiled workbook. Most datasets are named Excel tables (`land`, `farms`, `cpi`, `land_cost`, `elec_cost`, `ulc`, `agri_percent_employment`, `employment`, `gov_grants`, `local_prod`, `import_cost`, `exports`, `seafood_exp`); the farm investment benchmarks are on the `funding` sheet |
| `local production.csv` | SingStat M890721 local production download, unedited |

Sources for each dataset are listed in [`data/README.md`](data/README.md).

**3. Run the model**, either from the command line:

```bash
python -m src.pipeline
```

This prints the yearly local share of fibre and protein and writes these files to `data/processed/`:

- `final_percentage.csv`: local share (%) of fibre and protein by year
- `consumption.csv`: the full consumption table behind those percentages
- `veg_local_prod.csv`: the yearly table behind the vegetable regression

**or** open the notebook to see the results, figures and evaluation:

```bash
jupyter notebook notebooks/summary.ipynb
```

Run all cells. The figures are saved to `figures/`.

**4. Change the assumptions.** Every assumption, such as the land target, the yearly growth of the farming land share, the share measure (`SHARE_BASIS`) and waste shares, is in `src/config.py`. Edit a value there and re-run the pipeline or the notebook.

To change which model forecasts a series, edit `config.MODEL_CHOICE`. The notebook re-runs the backtest and warns if the configured choice is no longer the best. The vegetable regression spec is `config.VEG_REGRESSION_SPEC` (specs are defined in `src/veg_regression.py`) and is re-estimated each run.

## Limitations & next steps

**Data limitations**

- **Fibre categories aren't split out.** Official statistics report vegetables as one combined category (fresh and chilled) and don't separate leafy vegetables, fruited vegetables, bean sprouts and mushrooms. The model assumes this category covers all four.
- **Seafood forms are lumped together.** The targets don't say whether chilled seafood counts, but production data combines live and chilled, so both are included.
- **Short time series.** *Singapore Food Statistics* only covers 2021–2024, farm counts only go back to 2019, and egg exports have just 6 data points.
- **Fixed waste shares.** Each category's share of food waste is held at its 2019 level.

**Next steps**

- Add a capacity limit to vegetable production, so the upper end of the fibre range stays realistic
- Collect more farm investment benchmarks, and the share of project costs typically covered by government grants
- Re-estimate the vegetable regression as more years of farmland data are published (land and labour effects are not yet statistically significant)

---

Built by **Clea Yenifer** · [LinkedIn](https://www.linkedin.com/in/cleayenifer)
