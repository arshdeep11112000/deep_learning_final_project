# Development research

Start with [shared alpha and backtest changes](../RESEARCH_CHANGES.md). The team notebook and backtest live one level up. The assignment holdout was excluded from the covariance experiments.

| Research stage | Notes |
|---|---|
| Data, baselines, neural estimators, volatility, risk and constraints | [Methodology and commands](covariance_methodology.md) |
| Training and model checks | [Adequacy audit](neural_adequacy_audit.md) and [matched trials](covariance_trials.md) |
| Discovery of the return discrepancy | [Historical review](covariance_evidence_review.md) |
| Corrected trading and broader residual tests | [Updated results](covariance_rotation.md) |
| Direct reconstruction and original diffusion failure | [Matrix VAE](covariance_matrix_experiments.md) |
| Direct diffusion in matrix-log coordinates | [Completed restart](covariance_log_diffusion.md) |

Run research commands from this directory. Historical notes refer to it as the project root. Use Python 3.12, the packages in [requirements.txt](requirements.txt) and CPU PyTorch. Copy the two course CSVs and extract the price archive from the parent repo into local `data/`, or use [fetch-data.ps1](scripts/fetch-data.ps1) for the pinned course data. Scripts import the shared alpha baseline from the parent. The local equity_speed.py supports earlier notebooks.

[Results](results/) contains the linked snapshots. Rebuild development panels and forecasts before running later stages. Data, environments, model checkpoints and generated caches stay local. Cache hashes may change with code or environment. The historical price-only results are included for audit purposes. Use the corrected trading results for conclusions.

The optimized and diagnostic notebooks here are historical artifacts. Exclude the saved covariance diagnostic benchmarks from decisions. Avoid launching the assignment backtest during model development.
