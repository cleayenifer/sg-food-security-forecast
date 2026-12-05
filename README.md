# Can Singapore Feed Itself? 🌾

**Forecasting Singapore's progress toward its food security targets, from "30 by 30" to the revised 2035 goals.**

*Presented at the Singapore Rising Scholars Conference.*

<!-- Swap in your best chart here once it's in /figures -->
<!-- ![Forecast vs target](figures/main_forecast.png) -->

## The question

<!-- 2–3 sentences: what the 30 by 30 goal was, how it was revised for 2035, and the exact question you set out to answer. -->

## Key findings

<!-- Lead with numbers. Example shape: "At current trends, local production of X reaches Y% by 2035, short of the Z% target." -->

- Finding 1
- Finding 2
- Finding 3

## Data

| Dataset | Source | Years |
|---|---|---|
| <!-- e.g. local production by food type --> | <!-- e.g. SFA / SingStat --> | <!-- e.g. 2010–2024 --> |

See [`data/README.md`](data/README.md) for download links and notes.

## Method

<!-- Which models you used (e.g. ARIMA, ETS, regression) and why. How you handled the target revision. How you checked accuracy. -->

## Repo structure

```
├── data/        # raw and processed data (see data/README.md)
├── notebooks/   # exploration and modelling, in run order
├── src/         # reusable Python / R scripts
├── figures/     # charts used in this README and the presentation
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/cleayenifer/sg-food-security-forecast.git
cd sg-food-security-forecast
pip install -r requirements.txt
```

Then open the notebooks in order, starting with `notebooks/01_...`.

## Limitations & next steps

<!-- What would make the forecast better? Data gaps, assumptions, what you'd try next. -->

---

Built by **Clea Yenifer** · [LinkedIn](https://www.linkedin.com/in/your-handle)
