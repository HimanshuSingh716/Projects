# Energy Demand Forecasting

A notebook that compares two ways of forecasting daily electricity demand:

- **SARIMA** - classical time series model
- **Gradient boosting** - lag and calendar features fed to a small ML model

Both are tested on the same holdout period using a rolling backtest, and there
is a seasonal-naive baseline for reference.

## Results

17 weekly folds, 7-day horizon, 119 test days:

| Model | RMSE (MW) | MAE (MW) | MAPE |
|---|---|---|---|
| Gradient boosting | 498.6 | 378.2 | 1.45% |
| SARIMA | 671.5 | 463.1 | 1.78% |
| Seasonal naive | 850.9 | 584.5 | 2.23% |

Gradient boosting is about 26% better than SARIMA on RMSE. The main reason is
that SARIMA does not know about holidays or the yearly season, while the ML
model gets holiday flags and day-of-year features.

## What is in the repo

```
energy_demand_forecasting.ipynb   the whole analysis (already executed)
data/                             daily and hourly demand CSVs
results/                          metric tables and figures
```

## How to run

```bash
pip install pandas numpy scipy scikit-learn statsmodels matplotlib
jupyter notebook energy_demand_forecasting.ipynb
```

## About the data

The demand series is **synthetic**. It is generated inside the notebook to look
like a realistic load curve (daily shape, weekly pattern, yearly season,
holiday dips, noise). So this is a comparison of the two models, not a forecast
of real grid data.

If you have real data, save it as `data/demand_daily.csv` with `date` and
`demand_mw` columns and rerun the notebook.
