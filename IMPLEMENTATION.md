# Cross-sectional, temporal, and hybrid alpha models

The enhanced notebook implements project **1, Option B**. The original notebook is
preserved. Model and evaluation code is in `transformer_alpha.py`.

## Run

On this machine, Python 3.11 has the necessary packages. The local environment is
`.venv-transformer`; the default Python 3.13 installation does not have PyTorch.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv-transformer/bin/python -m unittest discover -s tests -v
.venv-transformer/bin/python scripts/run_notebook.py --smoke
.venv-transformer/bin/python scripts/run_notebook.py
```

The notebook and runner load PyTorch early and limit native thread pools to avoid
Intel macOS OpenMP conflicts. Baseline models use one worker.

The smoke run executes all notebook code using two epochs and five evaluation
weeks, including two refits. The final command runs the configured full experiment
(up to 60 epochs per refit). Outputs go to `results/transformer_suite/smoke/` and `results/transformer_suite/full/`
respectively: metrics, equity curves, weekly returns and costs, predictions,
training logs, bootstrap intervals, and a configuration/universe record.
These generated files are ignored by Git. The runner executes code and exports
CSV artifacts; it does not embed outputs in the notebook. To populate notebook
outputs, run its cells in Jupyter with a compatible Python kernel.

For another machine, install `requirements-transformer.txt` in a virtual
environment. Python 3.11 is recommended, especially on Intel macOS.

## Multiple seeds

Run five complete walk-forward experiments:

```sh
.venv-transformer/bin/python scripts/run_notebook.py --seeds 42 123 2024 3407 2025
```

For a quick two-seed execution check:

```sh
.venv-transformer/bin/python scripts/run_notebook.py --smoke --seeds 42 123
```

Preprocessing runs once, followed by sequential, independent model fits for every
seed. Each seed changes all Transformer/MLP initializations, dropout, training-batch
ordering, and RF/XGBoost randomness. All other settings, stock data, and evaluation
dates stay fixed. Each refit starts from scratch using that run's seed.

Outputs go to `results/transformer_suite/multiseed/full/<timestamp>/`
(or `results/transformer_suite/multiseed/smoke/<timestamp>/`).
Each `seed_<number>/` directory contains the usual complete artifacts. Timestamped
batch folders preserve previous experiments, including the original single-seed run.

The batch directory also contains:

- `metrics_by_seed.csv`: all metrics and mean rank IC for each seed/model.
- `metrics_summary.csv`: count, mean, sample standard deviation, minimum, and maximum.
- `baseline_differences_by_seed.csv`: neural-model metrics minus the ML baseline
  using the same seed.
- `baseline_differences_summary.csv`: aggregate paired differences and the fraction
  of seeds with positive differences.
- `manifest.json`: requested/completed seeds and completion status. Aggregates are
  produced only after all requested runs finish and their dates/configurations match.

Across-seed standard deviations measure sensitivity to training randomness. The
runs share the same market history and are not independent historical samples;
do not treat seeds as additional trading weeks or interpret their dispersion as
statistical significance over time. Per-seed block-bootstrap intervals are retained
separately. Report all prespecified seeds instead of selecting the best holdout run.
Without `--seeds`, the existing single-seed command still uses seed 42.

## Experiment

- Select 100 stocks by average daily trading volume during 2002, requiring 200
  observations. Freeze this universe before the training/evaluation period.
- Use the supplied technical features and rolling FF5 exposures, normalized
  within each date and lagged one week before the execution close.
- Predict next-week excess returns less the return attributable to known FF5
  exposures. Neural training uses percentage-point targets, then converts
  predictions back to decimal weekly residual returns.
- Compare three Transformer architectures (cross-sectional, temporal, hybrid),
  an MLP without attention, and an ElasticNet/RF/XGBoost ensemble.
- Use whole dates, with a 104-week rolling window, 20 validation weeks and a
  purged date at both the training/validation boundary and before refitting.
  The baseline trains on the same training portion, with fixed hyperparameters.
- Refit from scratch every four weeks. Use AdamW, dropout, gradient clipping,
  and validation-based early stopping for both neural models.
- Apply the same residual-alpha mean-variance objective, weekly Ledoit–Wolf
  covariance, 2% stock cap, 25% sector cap, and 10 bps trading costs to all models.
  This deliberately standardizes the comparison on one portfolio objective;
  the legacy multi-objective backtest remains reference code in the notebook.
- Report all assignment metrics plus rank IC and paired block-bootstrap confidence
  intervals for annualized mean net-return differences versus the ML baseline.

The current-snapshot MLP ablation is not parameter-count matched. No model has
stock-position embeddings, so ticker order has no economic significance. Temporal
models have learned time-position embeddings. Missing features mask attention
independently of future target availability.

## Architecture details

All models predict the same next-week FF5 residual return. The shared neural
regression head is LayerNorm → Linear(32,32) → GELU → Dropout(0.15) → Linear(32,1).
Each encoder uses width 32, four heads, feed-forward width 64, GELU, and 15% dropout.

| Exported name | Input per stock | Attention architecture | Parameters |
|---|---|---|---:|
| Transformer | Latest 21-feature snapshot | Two layers across stocks | 18,945 |
| Temporal Transformer | Last 12 weekly 21-feature snapshots | Two layers across time, independently per stock | 19,329 |
| Hybrid Transformer | Last 12 weekly 21-feature snapshots | Two temporal layers, then two cross-stock layers | 36,417 |
| MLP ablation | Latest 21-feature snapshot | None | 1,857 |
| ML ensemble | Latest 21-feature snapshot | ElasticNet/RF/XGBoost | — |

Parameter counts above use the default 21 features, width 32, and 12-week history.

Temporal models add learned time-position embeddings and use the final historical
token's representation. The hybrid passes those per-stock representations through
cross-sectional attention before the head. Stocks share temporal encoder weights.
Temporal attention does not mix stocks, although the existing input normalization
uses the same-date cross section.

A decision at week t uses snapshots from t-12 through t-1 (default), since the
notebook already lags features one week. No future time token is ever supplied.
Attention is bidirectional within the observed history; a causal mask is unnecessary
for predicting only the endpoint's next-week target. Samples are still split and
purged by their decision date; earlier observed context can cross a split boundary.

Every model uses the same complete-history eligibility and training dates, including
current-snapshot baselines. Stock eligibility may therefore differ from the original
cross-sectional-only experiment. Do comparisons within the new suite's outputs.
History batches are constructed on demand, and validation is batched to bound memory.
Actual parameter counts are recorded in `training_log.csv`.

The hybrid has more parameters (four encoder layers total). Temporal models also
receive more historical input than the current-snapshot MLP and ML ensemble. These
comparisons evaluate complete architectures, not perfectly isolated attention effects;
a history-matched sequence MLP and capacity-matched controls are future ablations.
The original engineered features are retained.

The existing run commands now evaluate all five models plus the market benchmark.
Optional history configuration:

```sh
.venv-transformer/bin/python scripts/run_notebook.py --history-weeks 12 --seeds 42 123 2024 3407 2025
```

Expanded-suite outputs are under `results/transformer_suite/`, preserving all
previous single- and multi-seed artifacts. Neural metrics, plots, forecasts, paired
bootstrap comparisons, and multi-seed summaries include the new temporal and hybrid
models automatically. Set architecture/history choices before evaluation; do not
select them by repeatedly inspecting this holdout.

## Interpretation and remaining research

A smoke run is an execution check, not evidence of predictive performance. Complete
the full experiment before writing results or claiming improvement. The notebook
includes an analysis template and a discussion of methodological limitations.

The supplied universe may have survivorship bias; classifications are static;
historical constituent membership and delisting returns are unavailable. The
implementation stops on missing realized returns for held stocks. The 2002
liquidity universe is intentionally fixed and is not the contemporaneous top 100
throughout the backtest. Trading costs use a first-order return deduction and omit
terminal liquidation. Repeat seeds and test additional untouched periods before
strong conclusions; do not tune against the evaluation period. Because the original
evaluation period has already been inspected, the added architecture comparison is
exploratory on that period; confirm any findings on a fresh unseen period.

## Validation completed

All 16 automated tests passed. They cover temporal window boundaries, isolation
from future data, stock permutation equivariance, missing-history masks, temporal
versus hybrid receptive fields, optimizer constraints, transaction costs, synthetic
end-to-end evaluation, preprocessing equivalence, and multi-seed aggregation.

The expanded suite completed a real-data smoke batch with seeds 42 and 123, five
evaluation weeks, two refits, and two epochs per fit. All five models and the market
benchmark produced finite weekly returns and matching dates. Forecast stock/date
sets match across models; all per-seed and aggregate exports were verified.

Notebook schema/syntax validation and Git whitespace checks passed. Earlier full
cross-sectional-only results remain in their original directories. The full
expanded-suite research backtest has not been run; use the command above.
