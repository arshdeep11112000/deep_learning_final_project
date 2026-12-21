# Research workflow

- Use [covariance methodology](covariance_methodology.md) for covariance studies. Include zero and constant correlation, matched deterministic controls, paired uncertainty, standardized risk and common-basis eigenvalue calibration in reports.

- Keep the assignment holdout untouched during exploratory model selection. Generate any missing forecasts from development data and cache them for reuse across portfolio experiments.
- Bring date-range and cache tradeoffs to the user when reusing existing results would expose the holdout or when substituting a cheaper signal would change what the experiment can establish. State the options and their impact before choosing a substitute.
- Treat the saved benchmarks in `covariance_diagnostics.ipynb` as obsolete. They were produced with a superseded alpha target. Exclude those saved numerical results from future comparisons and decisions. Use the updated alpha model for new portfolio comparisons and evaluate covariance forecast quality independently of alpha.
