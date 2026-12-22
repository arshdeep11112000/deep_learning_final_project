# Development submission guide

Use [the single integrated notebook](systematic_equity_strategy.ipynb) and [the report](REPORT.md) from this directory. The notebook uses repository modules and small data bundles. Keep them together. There is no need to open another notebook or access the network after installation. The assignment period is intentionally excluded. Earlier project notebooks and their saved outputs are historical references only.

## Reproduce

Use CPython 3.12. Run these commands in the folder with this file.

```sh
python -m pip install -r requirements-integration.txt
python integrated_run.py replay
python -m jupyterlab systematic_equity_strategy.ipynb
```

Run all cells with RETRAIN false. The notebook recomputes scores, risk losses, constrained allocations, returns, metrics, sensitivity and inference. The CLI also writes CSVs under reports/integration. Replay requires the first dependency group only. For full training, install both groups. Use a CPU build of PyTorch if available. The development machine used Torch 2.16.0+cpu. Training time varies by CPU and numerical libraries.

To rebuild from the provided source files, extract the tracked price zip to the repository root beside the FF5 and sector CSVs, or point EQUITY_DATA at a directory with all three files. Use either RETRAIN true or the commands below. The source data are shared inputs, never edit them in place.

```sh
python integrated_run.py full
python integrated_cadence.py
python scripts/audit_inputs.py
python scripts/audit_pipeline.py
python audit_attribution.py
python audit_long_control.py
python scripts/build_submission.py --execute
python -m unittest discover -s tests
python scripts/package_submission.py
```

The generator without --execute compiles and validates a draft under outputs/integration. With --execute it runs a fresh Python kernel and writes the named notebook and report figures only after successful execution. Edit scripts/build_submission.py to keep narrative and the executable notebook synchronized. The collapsible source sections are generated from the same code used in fitting. The packaging script builds outputs/submission/equity_strategy_audited.zip with a single executed notebook, report, modules, integration tests, the combined deck and cached team results. It excludes legacy notebooks and raw source prices.

The original 104-week study and later 616-week robustness comparison end on the same date. [ADEQUACY.md](ADEQUACY.md) describes the five extra experiments. RETRAIN in the notebook controls the original study only. Supplementary fits are an expensive separate CLI stage. Notebook replay uses the included supplementary archives, including weekly evidence for the long period. Run the full CLI sequence above to regenerate everything. The stage runner starts up to four workers. On machines with limited memory use the individual modules and commands in scripts/audit_pipeline.py sequentially instead.

## Restart by stage

- **Risk** · Run `python integrated_run.py risk` to build market and risk bundles, with annual files per model and seed. Refits are CPU only. A new training code or data hash creates a new cache directory.
- **Alpha** · Use `python integrated_alpha.py UpdatedML MatchedML`, `python integrated_alpha.py Temporal Hybrid` and `python integrated_alpha.py Cross MLP GAT SectorGAT CorrGAT SelfGAT RandomGAT GCN` in separate terminals if needed. Warm up the common panel first with `python integrated_data.py`. Avoid two simultaneous writers to the same refit. Limit BLAS and OpenMP threads to one per worker.
- **Pack** · Run `python integrated_run.py pack` only after all alpha jobs finish. A missing position fails the pack. The combined run requires 104 weekly UpdatedML fits and 26 refits × 3 seeds for each of 11 others. There are 36 annual neural risk fits. The alpha cache depends on the exact training source files, data, settings and library versions. Line ending changes can affect source hashes.
- **Evaluate** · Run replay after packing. Allocations are cached under outputs/integration/portfolio by optimizer source, common return, groups, tilt, score and matrix. Changing the fee does not require fitting or optimizing. Notebook replay bypasses the allocation cache as an independent rerun.
- **Recovery** · Intermediate fits live in ignored outputs/integration. Completed NPZs are replaced atomically. A partial file never counts as a completed fit. To force a clean rebuild use a fresh checkout. After dependency changes use a fresh cache, especially for risk fits whose key does not include package versions. Do not splice together partial bundles from different commits.

## Files and ownership

| Part | Implementation | What changed in integration |
|---|---|---|
| Forward-residual ML | backtest.py, signals.py, models.py, equity_speed.py | Shared total returns, earlier cutoff for inputs, common eligibility, completed labels only |
| Set and history attention | transformer_alpha.py | Same panel as traditional ML, no independently loaded prices |
| Graph contributor | gnn_alpha.py from [gnn-alpha](https://github.com/matzagabaruchmfe-ops/deep_learning_final_project/tree/gnn-alpha), commit 70ff9b6 | Use only the model and adjacency functions. Training residuals determine correlations |
| Covariance | matrix_layers.py, integrated_risk.py, research/scripts | Train again for these same tickers. No precomputed legacy matrix or alpha returns |
| Common protocol | integrated_data.py, integrated_alpha.py | Development cutoff, 21 inputs, purges, model dispatch, deterministic seeds and refit timing |
| Portfolio and inference | integrated_eval.py, integrated_run.py | One allocation rule, drift, full fees, calendar pairing and sensitivity |

The merged Transformer and GNN notebook is preserved as systematic_equity_strategy_alpha.ipynb for the original team runners. The legacy scripts refer to that archive. Those runners use the assignment comparison window. Do not use them as the submission entry point. The corrected data policy lives in [RESEARCH_CHANGES.md](RESEARCH_CHANGES.md). The graph CSV loader now preserves prediction precision. The submission uses binary forecasts.

## Data dictionary

All paths below are in reports/integration. Dates name the **end** of the earned week. Each portfolio is identified by alpha/risk. Arrays follow the ticker ordering in market.npz.

- market.npz holds the trading clock, ticker and sector map, weekly total returns, residual outcomes, cash, market, common expected excess, historical standard deviations and feature names. risk.npz stores symmetric upper triangles in single precision. predictions.npz holds raw scores by seed × week × ticker. Scale each seed before averaging. All three must share the panel key and dates.
- training.csv lists decision and last training or validation label origins, best epochs, parameters, graph edges and elapsed seconds. Dates are origins, so outcomes arrive one week later. UpdatedML uses internal chronological CV. risk_fits.csv contains posterior and sampler diagnostics. input_audit.json records a truncated-history check.
- risk_metrics.csv, risk_weekly.csv and risk_paired.csv describe covariance forecasts independent of alpha. weekly_ic.csv and ic.csv measure rank quality. In ic.csv the interval applies to the level, the notebook separately pairs differences.
- weekly.csv stores gross and net returns, forecast variance and full turnover. metrics.csv holds all assignment metrics. contrasts.csv reports annualized net differences in basis points with 8, 12 and 26-week blocks. Holm is populated only for the five planned contrasts. sensitivity.csv varies tilted expected returns and costs. seeds.csv reruns individual seeds with LW52.

The effects.csv attribution splits differences into gross gain, incremental fees and net gain. It also measures the change in holdings, tracking error and paired Sharpe differences. These are explanatory checks outside the primary family.

An additional 26-block exploratory test in integrated_cadence.py changes only how often UpdatedML refits. The notebook replays cadence.npz and verifies all 26 common refit forecasts against UpdatedML. The corresponding CSVs are cadence_metrics and cadence_effects. Keep this post hoc comparison separate from the original 37 portfolios. The CLI replay targets only the original grid.

## Scope and review

Treat this as a development experiment. The alpha recipes, risk teachers and prior research all reflect design decisions made with access to development history. Even paired uncertainty cannot remove that selection. The integrated scripts do not implement an automatic switch to the assignment period. The separate assignment-window section of the submission notebook reads archived team comparisons and the post-review covariance follow-up. See [the chronological log](INTEGRATION_LOG.md) for fixes and checkpoints.

