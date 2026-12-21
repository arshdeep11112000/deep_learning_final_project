# Cross-sectional, temporal, and hybrid alpha models

**Completed research report (December 21, 2026):**
[FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md) consolidates the detailed
methodology, all five completed experiment stages, consistent metric tables,
statistical evidence, limitations, and a presentation storyboard. PNG/SVG chart
assets and audited CSV tables are in [report_assets/](report_assets/).
The validation counts below document each implementation milestone; the complete
implementation-stage test suite reached 44 passing tests.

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
(up to 60 epochs per refit). Outputs go to `results/portfolio_suite/long_only/smoke/` and `results/portfolio_suite/long_only/full/`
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

Outputs go to `results/portfolio_suite/<portfolio-mode>/multiseed/full/<timestamp>/`
(or `results/portfolio_suite/<portfolio-mode>/multiseed/smoke/<timestamp>/`).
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

New portfolio-suite outputs are under `results/portfolio_suite/<portfolio-mode>/`, preserving all
previous single- and multi-seed artifacts. Neural metrics, plots, forecasts, paired
bootstrap comparisons, and multi-seed summaries include the new temporal and hybrid
models automatically. Set architecture/history choices before evaluation; do not
select them by repeatedly inspecting this holdout.

## Long/short portfolios and forecast replay

The first L/S experiment keeps the weekly horizon and every model forecast fixed.
It uses 100% gross exposure: 50% long, 50% short, with zero net dollar exposure in
every sector. Absolute stock weights are capped at 2% of portfolio equity, and
sector **gross** exposure at 25% of equity. This is sector- and dollar-neutral,
not explicitly beta-neutral.

Within each sector, rank eligible stocks by predicted alpha. The upper half are
long candidates and the lower half short candidates; an odd middle stock is
excluded. These disjoint signs are fixed, and a convex mean-variance optimizer
chooses position magnitudes. This restriction makes fixed-gross optimization
tractable and prevents a stock being counted simultaneously long and short.
It is not an unrestricted long/short optimum. Infeasible configurations fail
explicitly. Lower-ranked stocks can be short candidates even with positive
absolute alpha predictions: the portfolio trades relative differences.

Reuse the completed five-seed forecasts without training again:

```sh
.venv-transformer/bin/python scripts/run_notebook.py \
  --portfolio-mode long_short \
  --forecast-batch results/transformer_suite/multiseed/full/20261219T152210_749059Z
```

The source manifest supplies all five seeds. To select a subset, append
`--seeds 42 123`. To build a matched long-only comparator with the same forecasts
and accounting, change `long_short` to `long_only`.

To retrain the models instead:

```sh
.venv-transformer/bin/python scripts/run_notebook.py --portfolio-mode long_short --seeds 42 123 2024 3407 2025
```

Quick replay of the existing two-seed smoke forecasts:

```sh
.venv-transformer/bin/python scripts/run_notebook.py --portfolio-mode long_short --smoke \
  --forecast-batch results/transformer_suite/multiseed/smoke/20261219T151816_957027Z
```

Source and requested smoke modes, training hyperparameters, universe, dates,
model set, stock eligibility, and target labels must agree. Portfolio settings
can differ. The saved training log is copied as provenance; replay does not fit
models. The run configuration records the source folder and accounting version.

### Assumptions and return accounting

- `--gross-exposure 1`: absolute stock weights total one; net and sector-net weights
  total zero. Gross exposure is configurable up to two, subject to feasibility.
- `--short-borrow-bps 100`: assumed annual borrowing fee, charged on starting short
  notional at annual rate / 52 per week. At 50% short, this is about 50 bps a year
  of portfolio equity before compounding. This is not measured stock borrow data.
- `--cash-rate-fraction 1`: cash/collateral earns the realized weekly FF RF rate.
  Cash weight equals one minus net stock exposure, so it is one for a dollar-neutral
  book. This assumes full interest/rebate on cash and short proceeds; set zero to
  test no cash income. No margin, borrow-availability, or forced-buy-in model exists.
- Trading costs remain 10 bps times total absolute traded notional, including entries,
  exits, and short covers. Costs are deducted at the end of the holding week.
- Signed stock P&L is `sum(weight * total_return)`. A rising shorted stock loses money;
  a falling one gains money. Borrowing fees and cash income are separate items.
- Net return equals stock P&L plus cash interest minus trading and borrowing fees.
  Drifted positions divide their end-of-week signed value by **net** NAV, including
  fees. This corrects the previous long-only pre-cost drift approximation. Rerun the
  long-only comparator for strictly matched accounting; previous files are retained.
- The adjusted-price return treatment applies to both sides. There is no terminal
  liquidation fee. Missing realized returns for any held long **or short** stop the
  backtest; nonpositive NAV also stops it.

All portfolio outputs are under `results/portfolio_suite/long_short/` or
`results/portfolio_suite/long_only/`. Weekly CSVs include stock P&L, cash income,
gross return, trading/borrow costs, gross/net and long/short exposures, sector checks,
and maximum position size. `portfolio_weights.csv` records every signed weight.
Metrics separate transaction costs from borrowing costs. L/S also includes a
`Cash (Benchmark)` series; the market benchmark is context, not a matched-risk hurdle.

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
expanded-suite five-seed research backtest completed in
`results/transformer_suite/multiseed/full/20261219T152210_749059Z`.


L/S extension validation: all 23 tests passed. A real-data replay of the completed
42/123 smoke forecasts produced all five model portfolios, both benchmarks, and
aggregate summaries without any model refits. Every decision met the 50%/50%
long/short allocation, zero sector/net exposure, 2% stock cap, and 25% sector-gross
cap. Borrow fees, cash/stock P&L, net-return accounting, exported weights, and
unchanged forecasts were verified. The full five-seed L/S backtest completed in
`results/portfolio_suite/long_short/multiseed/full/20261220T054032_392529Z`.


## Selective portfolios: cutoffs, cash, and relaxed neutrality

`--portfolio-mode selective_ls` removes the fixed-gross target and exact dollar/
sector neutrality. It keeps the same trained alpha forecasts and weekly horizon.
The initial prespecified run uses:

- `--tail-fraction 0.20`: only the highest/lowest 20% of current forecasts across
  the eligible universe can be long/short candidates (rounded down).
- `--alpha-cutoff-bps 20`: longs require predicted weekly residual alpha above
  20 bps. Shorts require predicted alpha below minus 20 bps plus the assumed
  weekly borrow fee (about 21.92 bps at 1% annual borrowing).
- `--net-exposure-cap 0.25`: net stock exposure can range from -25% to +25% of NAV.
  Sector net exposures need not be zero; gross sector exposure stays capped at 25%.
- Gross exposure is at most 100%, not a target; positions remain capped at 2% each.
  With 20 candidates on each side, stock caps alone limit gross to at most 80%.
  The optimizer may invest less or hold entirely cash. Cash is 1 minus net stocks,
  so cash/collateral can exceed 100% when the book is net short.
- The objective subtracts the same per-dollar trading cost charged in the ledger,
  applied to changes from drifted previous holdings, plus weekly short borrowing.
  Absolute turnover is represented with linear auxiliary variables in a convex QP.
  Forecast alpha minus covariance risk remains the objective; cash carry is accounted
  for in realized returns, not a newly estimated total-return forecast.

Gates apply to entries AND retained holdings. Falling outside the tails or alpha
cutoff forces an exit; those exit costs are charged even though they are constant
with respect to the remaining optimization. There is no hysteresis band yet.
Forecast magnitude and percentile are decision rules, not calibrated probabilities
of being right, so they cannot guarantee that every position has genuine signal.

Reproduce the first full run with unchanged forecasts:

```sh
.venv-transformer/bin/python scripts/run_notebook.py \
  --portfolio-mode selective_ls \
  --tail-fraction 0.20 --alpha-cutoff-bps 20 --net-exposure-cap 0.25 \
  --forecast-batch results/transformer_suite/multiseed/full/20261219T152210_749059Z
```

Outputs are under `results/portfolio_suite/selective_ls/multiseed/full/<timestamp>/`.
Weekly exports and metrics also report long/short position counts and the fraction
of weeks entirely in cash. The original fixed-neutral run is preserved for comparison.
The new rules change neutrality, participation, and turnover penalties together;
this experiment cannot isolate which individual change drives performance. It also
uses an already-inspected historical period, so any improvement remains exploratory.


Selective-mode validation: all 29 automated tests passed, and the full replay of
all five seeds completed in `results/portfolio_suite/selective_ls/multiseed/full/20261220T093113_920262Z/`.
Original forecasts, all cutoff/ranking rules, exposure caps, costs, cash accounting,
and compounded equity were verified. `selective_analysis_report.md` and
`selective_vs_fixed_summary.csv` compare the run with the fixed-neutral L/S replay.
No threshold sweep or result-driven retuning was performed after this run.


## Direct portfolio learning: maximize net Sharpe

`--direct-portfolio` adds **Direct Sharpe** to the existing comparison. This is a
new model trained to output signed portfolio weights, not an alternative optimizer
applied to alpha forecasts. The default backbone is a cross-sectional Transformer
with the existing 32-dimensional embedding, two encoder layers, four heads, and a
shared scalar head. The scalar outputs are allocation logits, not expected returns.

### Training objective and accounting

For a contiguous block of historical decision dates, the network produces weights
and a differentiable ledger computes weekly returns in chronological order:

```
net return = signed stock P&L + cash interest - transaction cost - short borrow fee
excess return = net return - realized weekly RF
loss = -sqrt(52) * mean(excess return)
       / sqrt(sample_variance(excess return) + weekly_vol_floor**2)
```

The default training volatility floor is 10 bps weekly (`--direct-vol-floor-bps 10`).
It prevents an unstable near-zero denominator; training therefore uses a stabilized
Sharpe approximation. Validation and reported performance use ordinary annualized
net-excess-return Sharpe without that floor (zero is the convention for an exactly
risk-free policy). Transaction costs, short fees, cash interest, and fee-adjusted
holding drift match the existing backtest ledger and remain inside the gradient
calculation. There is no extra separate turnover penalty in this loss.

Targets are next-week **total stock returns and RF**, not FF5 residual-alpha labels.
Features are still lagged one week before execution, and the same 12-week complete
feature-history and 52-week prior-return eligibility rules are applied. Only the
past train/validation slices are supplied to the loss. The test horizon is never
used for fitting or checkpoint selection.

### Portfolio constraints

Allocation logits pass through a differentiable feasibility mapping: tanh bounds
each position, sector blocks shrink if needed, then gross and net exposure shrink
if needed. This is not a numerical mean-variance optimizer or a Euclidean projection.
The mapping guarantees the shared caps: 2% absolute stock weight, 25% sector gross,
at most 100% total gross, and at most ±25% net exposure by default. Cash is the
residual `1 - sum(weights)`. There is no forced investment or exact neutrality.

The direct model has no alpha predictions, so the 20-bps cutoff and top/bottom-20%
alpha gates do **not** apply to it; those remain rules for the comparison portfolios.
The direct network can produce many small positions. Shared risk caps and eligibility
make comparison useful, but this is not a pure loss-function ablation with identical
candidate gates. Parameter counts and settings are recorded.

### Chronology and checkpoint selection

Use the same 104-week rolling window, 20-week validation block, and one-date purges
as the forecasting experiment. Refits occur every four weeks. Each epoch processes
the entire ordered training block and takes one AdamW update; attention is computed
in date chunks for memory, but weeks are never shuffled before return accounting.
Gradients flow through holding drift and turnover across consecutive weeks.

Training and validation blocks each start from cash and include their entry costs.
Validation is a separate block: no training holdings are carried across the purge.
No terminal liquidation is charged, matching the backtest convention. Out of sample,
holdings **do** carry continuously across weeks and refits, so switching checkpoints
incurs trading costs. The network is a feature-to-weight policy; previous holdings
enter the cost calculation, not the feature vector.

Select the checkpoint with the highest historical validation net Sharpe, with early
stopping after eight unimproved epochs. Cash is also a candidate policy. If no
checkpoint beats its validation Sharpe, select all cash for that refit (`best_epoch`
zero and `selected_cash=True`). This is a validation decision, not a confidence
guarantee. Best checkpoints are saved in `direct_checkpoints/`.

### Run

Train the new direct model while reusing existing forecasts for the five comparison
strategies, across all five seeds:

```sh
.venv-transformer/bin/python scripts/run_notebook.py \
  --portfolio-mode selective_ls --direct-portfolio \
  --forecast-batch results/transformer_suite/multiseed/full/20261219T152210_749059Z
```

Quick two-seed smoke run (five weeks, two refits, two epochs per direct fit):

```sh
.venv-transformer/bin/python scripts/run_notebook.py \
  --portfolio-mode selective_ls --direct-portfolio --smoke \
  --forecast-batch results/transformer_suite/multiseed/smoke/20261219T151816_957027Z
```

`--forecast-batch` reuses comparison-model predictions only. The direct model must
train on raw historical outcomes; it cannot be obtained by replaying alpha forecasts.
Optional `--direct-architecture temporal`, `hybrid`, or `mlp` changes its backbone;
the default is `cross_sectional`. `--direct-epochs` controls its maximum epochs
(default 60; smoke always uses two). Direct allocation requires `selective_ls`
exposure caps and a positive net cap. Without `--direct-portfolio`, existing modes
continue to operate as before.

New outputs go to `results/direct_portfolio_suite/selective_ls/multiseed/...`.
They include `direct_weekly.csv`, `direct_weights.csv`, `direct_training_log.csv`,
checkpoints, and the common metric/plot/multi-seed summaries. Direct weights also
appear in `portfolio_weights.csv`. `alpha_forecasts.csv` remains limited to models
that actually predict alpha, and direct rank IC is deliberately undefined.

Sharpe/Sortino reporting now uses date-matched weekly RF rather than subtracting an
average RF from each week, aligning the reported Sharpe with validation. This is
recorded as `metrics_version=weekly_excess_sharpe_v2`. Existing output files are not
modified. Use the comparison results generated in the same new run.

### Interpretation

Maximizing historical training/validation Sharpe does not guarantee improved future
Sharpe. The ratio objective, short validation block, repeated model selection, and
limited independent weekly observations create substantial overfitting risk. A
neural network with thousands of parameters is still learning portfolio performance
from roughly 83 training weeks per refit, not thousands of independent portfolios.
The existing evaluation period has already been inspected repeatedly; full results
remain exploratory and require confirmation with frozen settings on unseen data.

Direct-portfolio validation: all 37 automated tests passed. The real-data smoke
batch with seeds 42 and 123 completed five evaluation weeks and two direct refits
per seed. It exercised both learned allocations and validation-selected cash.
All direct exposure limits, net-return/cost identities, saved checkpoints, weights,
and eight-strategy aggregate summaries were verified. Direct outputs are separate
from alpha forecasts. Full five-seed direct-portfolio research training completed in
`results/direct_portfolio_suite/selective_ls/multiseed/full/20261220T095036_954273Z`.

# S&P 500 proxy core with learned stock adjustments

The final extension is available through `scripts/run_index_portfolio.py`.
It maximizes **net Sharpe relative to cash**, using a cross-sectional Transformer
to adjust an S&P 500 proxy portfolio. The executable portfolio holds 100% IVV plus
a zero-net stock overlay. A stock's approximate total exposure is its historical
IVV equity-sleeve weight plus its signed overlay weight. The ETF preserves exposure
to historical constituents absent from the supplied stock-price file.

The overlay uses the existing historically selected 100-stock universe; it does
not learn adjustments to all 500 names. A stock must pass the existing causal
feature/return-history eligibility rules and appear in the available IVV snapshot.
Other constituents remain in the ETF core. The historical index weight is an
additional model feature. Stock adjustments are capped at 2 percentage points,
sector gross adjustments at 20%, and total gross adjustments at 60% (at most 30%
long and 30% short). Net portfolio exposure stays at 100%; physical gross exposure
is at most 160%. These are **active** limits, not the old absolute portfolio caps.
Actual shorts are allowed, including estimated total stock exposures below zero.

The physical short leg is charged borrow fees even when it only offsets a positive
look-through ETF holding. The simulator does not net ETF holdings against stock
borrow requirements. Both strategy and benchmark pay the same 10 bps per dollar
of turnover, including ETF entry; the short leg pays 100 bps annualized borrow.
IVV adjusted prices include distributions and the fund's embedded expenses.
The existing signed-NAV ledger handles weekly drift and fees; holdings persist
across model refits. No terminal liquidation fee or additional margin-spread model
is included.

Training uses the existing 104-week rolling window, chronological validation,
purges, and four-week refits. Training optimizes stabilized net Sharpe; validation
uses unmodified net Sharpe. The **index-only policy** is the fallback if no learned
checkpoint improves validation Sharpe over IVV with the same explicit costs.
No cash fallback is used, since this experiment retains the index core.

## Historical data and availability

The user approved historical IVV holdings as a clearly labeled proxy, **not official
S&P 500 index weights**. `scripts/download_index_data.py` downloads issuer snapshots
from BlackRock's public product-data API and dividend-adjusted IVV prices from
Yahoo Finance. URLs, response hashes, rejected requests, and retrieval time are in
`data/index_proxy/sources.json`; raw responses are retained locally under `raw/`.
Sources:

- [iShares IVV product page](https://www.ishares.com/us/products/239726/ishares-core-s-p-500-etf)
- [Example issuer historical response](https://www.blackrock.com/varnish-api/blk-one01-product-data/product-data/api/v2/get-product-data?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=us-ishares&locale=en_US&portfolioId=239726&userType=individual&component=holdings&asOfDate=20181031)
- [IVV adjusted-price history endpoint](https://query2.finance.yahoo.com/v8/finance/chart/IVV?period1=1451606400&period2=1606262400&interval=1d)

Weights are computed from issuer-reported shares held times price, normalized
across USD equity holdings. ETF cash and derivatives are excluded from this weight
proxy. Requested and returned dates must match exactly: some unavailable requests
silently return current holdings. The initial audit accepted 43 of 50 monthly
snapshots from September 2016 through October 2020; January–June 2017 and March
2018 were rejected. No current weights are substituted. The March request was
March 30 (Good Friday); the downloader currently requests business month ends,
not an exchange-holiday calendar.

Historical publication timestamps have not been verified. The experiment explicitly
assumes five business days of publication lag, configurable on the command line.
It uses only earlier available snapshots, never backfills, and disables the overlay
if the latest snapshot is over 62 calendar days old. During those gaps the ETF core
remains invested. Train/validation snapshot coverage is exported per refit. This
is an availability-lag assumption, not a claim of fully verified point-in-time data.
Monthly historical stock weights are held fixed between snapshots for model input
and exposure reporting; they are approximate look-through weights, not the ETF's
exact weekly weights. Actual strategy P&L uses IVV returns plus traded stock returns.

## Commands and outputs

Data are already downloaded. To rebuild the cache (network access required):

```bash
.venv-transformer/bin/python scripts/download_index_data.py
```

Two-seed functional smoke test:

```bash
.venv-transformer/bin/python scripts/run_index_portfolio.py --smoke --seeds 42 123
```

Full five-seed experiment:

```bash
.venv-transformer/bin/python scripts/run_index_portfolio.py --seeds 42 123 2024 3407 2025
```

Outputs are in `results/index_portfolio_suite/{smoke|full}/<timestamp>/`.
Each seed contains `index_weekly.csv`, `ivv_weekly.csv`, `stock_adjustments.csv`,
`training_log.csv`, model checkpoints, configuration, performance metrics, and an
equity plot. Batch summaries report matched-seed differences versus IVV. Sharpe
uses weekly excess returns over actual RF. Existing experiments and result files
are preserved; this experiment has much greater market exposure, so compare it
primarily against its own IVV benchmark. The already-inspected historical test
period remains exploratory.

Validation at implementation handoff: all 44 automated tests passed. The real-data
smoke run for seeds 42 and 123 completed, exercising both index-only fallback and
learned overlays. Exported net/gross returns, fees, stock/sector/gross/net limits,
eligibility masks, checkpoints, and paired IVV summaries were checked. The full
five-seed run completed at
`results/index_portfolio_suite/full/20261220T184745_057103Z`. The subsequent
completed run at `results/index_portfolio_suite/full/20261221T023204_121191Z`
reproduced its reported metrics exactly and is the canonical index run in the
research report. Mean net CAGR was 16.66% versus IVV's 16.04%; three of five seeds
outperformed, but every seed's paired bootstrap return-difference interval included
zero. See [FINAL_PROJECT_REPORT.md](FINAL_PROJECT_REPORT.md) for the full analysis
and the distinction between implementation correctness and performance evidence.
