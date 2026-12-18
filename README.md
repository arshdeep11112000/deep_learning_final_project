# Forward-residual equity baseline

Use the notebook or run the CLI from the repository root using the project environment.

```powershell
..\.venv\Scripts\python.exe backtest.py --data-dir ../data --universe both
```

For a standalone checkout, extract the tracked price parquet into the repository root, install the Python dependencies below and use `--data-dir .`.

```
numpy pandas scipy pyarrow scikit-learn xgboost PyPortfolioOpt cvxpy matplotlib threadpoolctl jupyterlab
```

- `--universe top100` ranks unadjusted close times traded shares over the preceding 52 completed weeks, with at least 80% trading-day coverage. The signal week's volume never enters the ranking. Training and feature/label normalization use each historical week's eligible stocks.
- `--universe all` uses the available course universe. The course ticker list can have survivorship bias in both modes.
- `--add-history` adds the trailing FF5 intercept as a predictor. Without it, historical alpha still runs as a separate benchmark.
- A shorter or longer holding horizon changes the problem. The baseline uses one-week realized residuals with betas estimated through signal week, five expanding time-ordered training folds and a weekly rebalance. Multi-week labels would require horizon-aware validation and portfolio evaluation.
- Both signals use weekly Ledoit–Wolf total-return covariance and a 15% annualized total volatility ceiling, 2% name caps and 25% sector caps. Scores are standardized and used for stock selection. The original target-return and maximum-Sharpe optimizers expect return-unit inputs.
- Returns and the FF market benchmark share holding dates. The portfolio pays 10 bp per unit of turnover including liquidations, and turnover compares target weights with the last portfolio's drifted weights. An infeasible allocation holds cash at zero. The baseline marks missing realized returns at their last price and records their weights. FF5 factors and closing prices are assumed available at the week-end information cutoff.
- Assignment comparison holdings run from November 9, 2018 through November 20, 2020. The partial final week is excluded. The notebook shows ensemble and historical-alpha results separately. Forecast, holdings, membership and metrics files are written under `outputs/`. Individual model caches use training inputs, model versions and hyperparameters. Completed backtests are keyed by inputs and relevant source and reused on repeat runs.
