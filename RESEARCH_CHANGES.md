# Shared changes for alpha, risk and backtesting

**Rebuild price-only features, labels, forecasts and portfolio results before comparing models.** Existing exported files can have the old convention even when the input-keyed cache correctly misses. Run experiments on development dates only until the team agrees to open the assignment window. The root backtest and [baseline notebook](systematic_equity_strategy_baseline.ipynb) default to the assignment comparison window. The [transformer notebook](systematic_equity_strategy_alpha.ipynb) has its own adjusted-close preprocessing and fixed universe. The shared backtest correction does not change that notebook.

## Returns and the data audit

[backtest.py](backtest.py) now compounds distributions in split-adjusted units on the ex-date. The supplied adjusted close alone misses some large distributions. A share held through the eBay event in July 2015 returned about −0.19% including the distribution, versus −57.41% using just the price change. Use the total-return series once. Do not add dividends again. Use unadjusted price times shares for liquidity.

Weekly prices now take the last available observation within each Friday-ending week. The previous five-day forward fill is gone. A fully missing week stays missing in the return panel, which can change eligibility. The portfolio's separate missing-holding accounting still applies. The study and baseline use the same Ford recapitalization adjustment on August 3, 2000. The longer risk history also ignores a spurious September 25, 1998 QCOM distribution, before the alpha sample starts.

The repair flows through technical features, factor exposures, one-week forward residual labels, historical alpha, risk forecasts and realized P&L. On 29,827 eligible development stock-weeks the count of discrepancies above 1 bp fell from 1,850 to zero. See [seven large events](research/results/headroom/total_alpha_v1/reinvestment.csv) and the [independent label verification](research/scripts/covariance_alpha_verify.py).

## Other shared conventions

- [Signals](signals.py) use betas estimated through the signal week to label the next week's excess return after factor exposure. Training uses completed labels only. [Elastic Net](models.py) validates on expanding chronological week folds. Historical intercepts are a separate comparator and an optional predictor.
- The optional top-100 universe ranks trailing dollar volume using the preceding 52 completed weeks with 80% coverage. Membership and normalization are date-specific. The covariance study also requires sufficient history, so common eligible names can be fewer than 100.
- [Portfolio code](portfolio.py) defaults to maximum Sharpe in the baseline workflow. It includes 2% stock and 25% sector caps and 10 bp per dollar traded, with turnover measured against drifted weights including exits. The baseline maps scores at a fixed 25 bp per standard deviation. The research replay uses a lagged expanding calibration after 52 weeks. Match these choices before comparing returns.
- The shared baseline still uses Ledoit–Wolf. The [matrix VAE](research/covariance_matrix_experiments.md) and [log diffusion](research/covariance_log_diffusion.md) are development experiments. Neither replaces the team's default estimator. The [corrected portfolio comparisons](research/covariance_rotation.md) supersede the earlier price-only results.

See the [research index](research/README.md) for scripts and archived results.
