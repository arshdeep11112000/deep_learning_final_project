# Do deep learning models improve a systematic equity strategy?

Open the [integrated notebook](systematic_equity_strategy.ipynb) and [analysis report](REPORT.md). Run from this directory with the bundled development forecasts. See the [reproduction guide](INTEGRATION.md) and [decision log](INTEGRATION_LOG.md) for setup, controls and known limitations.

The integrated notebook contains the replayable development study and the separately labeled assignment-window team results. The [final group presentation](presentation/group_presentation.pdf) summarizes Parts A–C. The [assignment](final_project_assignment.md) lists the required deliverables. Commands below reproduce earlier experiments and are optional for submission.

# Forward-residual equity baseline

The [transformer notebook](systematic_equity_strategy_alpha.ipynb) follows [IMPLEMENTATION.md](IMPLEMENTATION.md). The [forward-residual baseline notebook](systematic_equity_strategy_baseline.ipynb) uses the CLI implementation below. The transformer uses a fixed universe and adjusted closes, while the baseline uses reinvested distributions. Align the return convention and universe before attributing differences to model choice.

**For alpha and portfolio work, read the [shared research changes](RESEARCH_CHANGES.md) before reusing forecasts.** The baseline now uses reinvested distributions. See the [covariance research index](research/README.md) for development results. The CLI below runs the assignment comparison window.

Use the baseline notebook or run the CLI from the repository root using the project environment.

```powershell
..\.venv\Scripts\python.exe backtest.py --data-dir ../data --universe both --optimizer all
```

For a standalone checkout, extract the tracked price parquet into the repository root, install the Python dependencies below and use `--data-dir .`.

```
numpy pandas scipy pyarrow scikit-learn xgboost PyPortfolioOpt cvxpy matplotlib threadpoolctl jupyterlab
```

- `--universe top100` ranks unadjusted close times traded shares over the preceding 52 completed weeks, with at least 80% trading-day coverage. The signal week's volume never enters the ranking. Training and feature/label normalization use each historical week's eligible stocks.
- `--universe all` uses the available course universe. The course ticker list can have survivorship bias in both modes.
- `--add-history` adds the trailing FF5 intercept as a predictor. Without it, historical alpha still runs as a separate benchmark.
- A shorter or longer holding horizon changes the problem. The baseline uses one-week realized residuals with betas estimated through signal week, five expanding time-ordered training folds and a weekly rebalance. Multi-week labels would require horizon-aware validation and portfolio evaluation.
- Max Sharpe is the default. Use `--optimizer all` to compare max Sharpe, target risk, and target return. All use weekly Ledoit–Wolf total-return covariance, 2% name caps and 25% sector caps. Target risk maximizes standardized scores under a 15% annualized forecast volatility ceiling with the existing concentration penalty.
- Max Sharpe and target return map scores into weekly expected-return units using a fixed 25 bp per cross-sectional score standard deviation. The common component is the trailing 156-week mean FF market excess return through the signal week. Target return adds current weekly risk-free and minimizes variance subject to a 10% annual geometric return floor. The mapping assumes the same common expected excess return for all names and is fixed across both universes and both signals. Max Sharpe and target return use their standard objectives without the concentration penalty used by target risk.
- Returns and the FF market benchmark share holding dates. The portfolio pays 10 bp per unit of turnover including liquidations, and turnover compares target weights with the last portfolio's drifted weights. An infeasible allocation holds cash at zero. The baseline marks missing realized returns at their last price and records their weights. FF5 factors and closing prices are assumed available at the week-end information cutoff.
- Assignment comparison holdings run from November 9, 2018 through November 20, 2020. The partial final week is excluded. The notebook shows ensemble and historical-alpha results separately. Forecast, holdings, membership and metrics files are written under `outputs/`. Individual model caches use training inputs, model versions and hyperparameters. Completed backtests are keyed by inputs and relevant source and reused on repeat runs.
