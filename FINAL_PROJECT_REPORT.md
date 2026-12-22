# Deep Learning Alpha Models and Learned Portfolio Construction

## Detailed methodology, experimental results, and presentation source

**Project:** Deep Learning Enhanced Systematic Equity Strategy — Project 1, Option B: Transformer-Based Models.  
**Report date:** December 21, 2026.  
**Evaluation:** 107 weekly holding periods, November 9, 2018–November 20, 2020.  
**Random seeds:** 42, 123, 2024, 3407, 2025.  
**Status:** All five experiment stages discussed here have completed five-seed runs. Smoke runs are excluded from performance conclusions.  
**Purpose:** A detailed research record and source for a later presentation, with equations, implementation choices, complete comparisons, chart assets, and suggested slide content.

This is the current consolidated report. [IMPLEMENTATION.md](IMPLEMENTATION.md) remains the implementation and command reference; some of its earlier progress notes describe the state at that earlier point in development. The completed-run registry and audited results in this report provide the consolidated current research status.

## Contents

1. [Executive findings](#1-executive-findings)
2. [Research questions and experimental progression](#2-research-questions-and-experimental-progression)
3. [Data, universe, and time alignment](#3-data-universe-and-time-alignment)
4. [Factor model and prediction target](#4-factor-model-and-prediction-target)
5. [Feature engineering](#5-feature-engineering)
6. [Model architectures](#6-model-architectures)
7. [Training and walk-forward evaluation](#7-training-and-walk-forward-evaluation)
8. [Forecast-based portfolio construction](#8-forecast-based-portfolio-construction)
9. [Direct portfolio learning](#9-direct-portfolio-learning)
10. [Index-anchored portfolio learning](#10-index-anchored-portfolio-learning)
11. [Return, transaction-cost, and borrow accounting](#11-return-transaction-cost-and-borrow-accounting)
12. [Metrics and reporting conventions](#12-metrics-and-reporting-conventions)
13. [Detailed results by experiment](#13-detailed-results-by-experiment)
14. [Costs, exposure, and seed sensitivity](#14-costs-exposure-and-seed-sensitivity)
15. [Statistical evidence](#15-statistical-evidence)
16. [Interpretation and lessons](#16-interpretation-and-lessons)
17. [Limitations and threats to validity](#17-limitations-and-threats-to-validity)
18. [Validation and reproducibility](#18-validation-and-reproducibility)
19. [Presentation storyboard and speaking notes](#19-presentation-storyboard-and-speaking-notes)
20. [Follow-up experiments](#20-follow-up-experiments)
21. [Appendices: run registry, files, and terminology](#21-appendices-run-registry-files-and-terminology)

## 1. Executive findings

The project implements all three Transformer architectures listed under the assignment’s Option B: a cross-sectional Transformer, a temporal Transformer, and a hybrid Transformer. They are compared with a traditional ML ensemble and an MLP ablation. The project then extends the analysis from forecasting residual returns to learning portfolio weights directly.

The most important empirical findings are:

- **Architecture complexity did not consistently improve investment performance.** In the long-only experiment, the MLP had the highest mean CAGR among the five model portfolios, approximately 11.48%. All five remained below the Fama–French market comparator’s approximately 17.22% CAGR.
- **Portfolio construction materially changed the outcome of the same forecasts.** A fixed 50% long/50% short mandate incurred considerable turnover and could force positions based on weak relative rankings. Removing exact neutrality and adding participation gates helped the cross-sectional Transformer, but did not improve every model.
- **The selective cross-sectional Transformer earned approximately 2.30% CAGR with a 0.141 Sharpe.** That portfolio carried limited net exposure; its return should not be compared with an equity index without discussing the risk mandate.
- **Directly optimizing portfolio Sharpe did not automatically improve realized Sharpe.** The unconcentrated, low-net-exposure Direct Sharpe model averaged approximately −1.22% CAGR and −0.597 Sharpe, despite training on a cost-aware differentiable portfolio objective.
- **Retaining an index core produced the strongest absolute returns among the newly learned portfolio designs.** The IVV core plus learned stock adjustments averaged approximately 16.38% CAGR, 0.694 Sharpe, and −30.87% maximum drawdown, versus IVV’s 16.04%, 0.671, and −31.83%.
- **The index overlay’s incremental benefit was modest and uncertain.** It beat IVV in three of five seeds. Its average CAGR advantage was about 0.34 percentage points annually. Every seed’s paired bootstrap interval for its annualized mean return advantage included zero.

The central conclusion is not that a Transformer reliably beats the S&P 500. The evidence supports a narrower claim: **portfolio constraints, trading costs, and the investment mandate are at least as important as model architecture in this experiment; an index-anchored learned overlay showed a small average improvement that requires independent confirmation.**

The presentation should distinguish an engineering success—implementing and validating several coherent model/portfolio pipelines—from an investment-performance claim. The assignment explicitly does not require outperformance.

## 2. Research questions and experimental progression

The original task was to enhance the supplied systematic equity strategy with deep learning. The implemented research sequence asks five related questions.

| Stage | Research question | Model output | Portfolio mandate | Most relevant comparator |
|---|---|---|---|---|
| 1. Long-only alpha models | Does attention improve residual-return forecasting and the resulting constrained equity portfolio? | Predicted next-week FF5 residual return | Fully invested, long-only | ML ensemble under the same optimizer; market for context |
| 2. Fixed-neutral L/S | Can the forecasts earn returns from relative stock selection without a net equity position? | Same saved alpha forecasts | 50% long, 50% short; sector-dollar neutrality | Other models under identical L/S rules; cash |
| 3. Selective L/S | Does allowing abstention and unequal long/short exposure avoid weak forced trades? | Same saved alpha forecasts | Signal cutoffs, variable gross, net within ±25% | Fixed-neutral replay and same-rule ML ensemble |
| 4. Direct Sharpe | Can the model learn weights by optimizing the portfolio metric directly? | Signed portfolio weights | Low-net-exposure portfolio with cash allowed | Forecast-based selective portfolios and cash |
| 5. Index overlay | Can a learned adjustment improve an index core while retaining market exposure? | Signed stock adjustments to an ETF core | 100% IVV plus a zero-net overlay | IVV with the same explicit trading-cost convention |

Stages 2 and 3 replay the saved forecasts from Stage 1. This holds forecast values fixed while changing portfolio construction. Stage 4 trains a new model. Stage 5 trains another new model with an index-core design and an additional historical-weight feature.

This sequence is exploratory. Later designs were motivated partly by earlier results on the same historical period. The stages should not be presented as five independent, preregistered tests on untouched data.

```mermaid
flowchart TD
    D[Historical prices, factors, and metadata] --> F[Weekly features and causal eligibility]
    F --> A[Cross-sectional / temporal / hybrid / MLP / ML forecasts]
    A --> L[Long-only optimizer]
    A --> N[Fixed-neutral L/S optimizer]
    A --> S[Selective L/S optimizer]
    F --> P[Direct weight network]
    P --> Q[Constrained low-net portfolio]
    F --> I[Index-overlay network]
    H[Historical IVV weight proxy] --> I
    I --> O[100% IVV plus signed stock adjustments]
    L --> E[Weekly accounting, costs, evaluation]
    N --> E
    S --> E
    Q --> E
    O --> E
```

## 3. Data, universe, and time alignment

### 3.1 Supplied data

| Input | Contents | Actual use |
|---|---|---|
| `sp500_prices_with_metadata.parquet.zip` | Daily stock prices, adjusted closes, volume, company and sector fields | Weekly stock returns, technical features, and historical liquidity selection |
| `FamaFrench_5_Factors_daily_returns.csv` | Daily Mkt-RF, SMB, HML, RMW, CMA, and RF | Weekly factor regressions, residual targets, cash carry, excess-return metrics |
| `sp500_metadata.csv` | Ticker and company metadata, sector/industry fields, categorical market-cap scale | Static classifications and metadata checks |
| `data/index_proxy/holdings.csv` | Accepted historical IVV equity snapshots | Index-weight feature and membership restriction for stock adjustments |
| `data/index_proxy/ivv_prices.csv` | IVV daily adjusted prices | Actual ETF-core and ETF-benchmark return path |

The supplied stock file contains 504 distinct ticker labels and observations from December 31, 1997 through November 24, 2020. The notebook applies its configured January 1, 2000–November 24, 2020 date filter. This long input history supplies feature warm-up and rolling estimation; the evaluated strategy period is much shorter.

The data should not be described as a verified survivorship-free, point-in-time history of every S&P 500 constituent. The local file omits several former members, and classifications are static. Freezing a historical liquidity screen removes one source of forward-looking selection, but does not repair an incomplete source universe.

### 3.2 Historical 100-stock universe

The assignment permits either market capitalization or average trading volume to reduce the universe to 100 securities. Exact historical market capitalization is unavailable; `market_cap_scale` is a category, not a numeric market cap.

The implemented selection is:

1. Restrict formation observations to calendar year 2002.
2. Compute each ticker’s average daily share volume and number of observations.
3. Require at least 200 observations and positive average volume.
4. Select the 100 tickers with the highest average volume.
5. Freeze that universe after December 31, 2002.

This is a historical **share-volume** screen. It is neither a dollar-volume screen nor a claim that these remained the 100 largest companies throughout 2018–2020. The exact universe is stored in the saved configurations.

The fixed universe makes model comparisons easier, but can become economically stale. Companies that were liquid in 2002 need not represent the later index composition. That limitation matters when comparing the long-only stock portfolio with a broad index.

### 3.3 Weekly prices, factors, and evaluation dates

- Prices are resampled into Friday-labeled weekly buckets using the last available quote within each bucket.
- Stock returns are total returns. The supplied `adj_close` is split-adjusted only, so each distribution in the `dividends` column (ordinary dividends and spin-offs) is reinvested on its ex-date, with percentage changes computed using `fill_method=None`.
- This corrects an earlier version that used `adj_close` alone. It omitted stock dividends (IVV prices already included them) and recorded the April 2020 RTX spin-off as a loss: that week was −48.6% and is now −12.4%. All five experiment stages were rerun after the correction.
- Missing quotes are not forward-filled across weeks.
- The incomplete final weekly bucket is removed.
- Daily factor series, including RF, are compounded within each weekly bucket using `prod(1 + daily_return) - 1`.
- Stock and factor dates are aligned before feature generation and target creation.
- Rebalancing is weekly; model refitting is every four weeks.

The first evaluated decision close is November 2, 2018, and the first exported holding-period return is dated November 9, 2018. There are 107 evaluation returns ending November 20, 2020. With refits at steps 0, 4, 8, …, 104, each seed has 27 refits.

The Fama–French market comparator is formed as weekly `Mkt-RF + RF` after this aggregation. It is not the S&P 500 and is not the same series as IVV. The project does not substitute one for the other.

### 3.4 Historical IVV data

The user approved IVV holdings as a clearly labeled S&P 500 weight proxy after official constituent weights were not available in the supplied project data. IVV is an ETF that tracks the S&P 500; **its holdings are not official index weights**.

The downloader requests 50 monthly snapshots from September 2016 through October 2020 from the issuer’s product-data endpoint. The accepted dataset contains 43 snapshots. Seven requests returned a different date and were rejected: January–June 2017 and March 2018. The March request was March 30, a business month end that was Good Friday; the current downloader does not use an exchange-holiday calendar.

For each accepted snapshot:

\[
\text{equity value}_{i,m}=\text{shares held}_{i,m}\times\text{price}_{i,m},
\qquad
b_{i,m}=\frac{\text{equity value}_{i,m}}{\sum_{j\in\mathrm{equities}}\text{equity value}_{j,m}}.
\]

The parser restricts this calculation to USD equities. It excludes the ETF’s cash and derivatives, checks for at least 450 equity rows, validates positive finite values, rejects duplicate tickers, and verifies that the returned date equals the requested date. It maps the issuer’s `BRKB` and `BFB` labels to `BRK.B` and `BF.B`; it does not invent histories for other corporate-action ticker changes.

Historical publication timestamps were not supplied. The backtest therefore makes an explicit **five-business-day availability assumption** after each snapshot date. It uses the latest available earlier snapshot and never backfills from a future snapshot. If the snapshot is more than 62 calendar days old, the stock overlay is disabled and IVV remains invested.

All evaluated weeks had an available snapshot under these rules. Some early training windows did not: the lowest training coverage was 71.08%. Validation-window coverage was 100%. This is a disclosed data-availability assumption, not a claim of fully verified historical publication timing.

Issuer sources and raw response hashes are retained in [data/index_proxy/sources.json](data/index_proxy/sources.json). The public sources are the [iShares IVV product page](https://www.ishares.com/us/products/239726/ishares-core-s-p-500-etf), its dated BlackRock product-data responses, and Yahoo Finance’s IVV adjusted-price history. Raw downloaded responses are retained locally under `data/index_proxy/raw/` and ignored by Git.

## 4. Factor model and prediction target

### 4.1 Rolling Fama–French five-factor regression

For each stock, the project estimates:

\[
r_{i,s}-r_{f,s}
=\alpha_i+\beta_{i,M}(Mkt-RF)_s+\beta_{i,S}SMB_s
+\beta_{i,H}HML_s+\beta_{i,R}RMW_s+\beta_{i,C}CMA_s+\varepsilon_{i,s}.
\]

The factors represent market excess return, size, value, profitability, and investment. A 52-week rolling OLS window supplies time-varying factor loadings. Coefficients stored on row \(t\) are estimated using observations through \(t-1\), not through \(t\).

The implementation solves the common design matrix for all complete stocks together. For incomplete windows it can fit a stock with at least 26 usable observations. Portfolio eligibility separately requires 52 prior finite weekly returns, so this regression fallback does not authorize a portfolio position with an incomplete risk history.

### 4.2 Why the original target was changed

The original target was a shifted trailing regression intercept, `alpha_estimates.shift(-1)`. Because the coefficient row at \(t+1\) is estimated from a window ending at \(t\), that quantity largely summarizes returns already observed at the decision close. Predicting it is not the same as predicting an investment outcome earned after the trade.

The corrected target is the next-week factor-residual return:

\[
y_{i,t}
=\big(r_{i,t+1}-r_{f,t+1}\big)
-\hat\beta_{i,t}^{\top}f_{t+1}.
\]

Here \(\hat\beta_{i,t}\) is historically known. Future stock returns, RF, and factor returns are used **only to construct the supervised outcome**. They are not prediction inputs.

The estimated intercept is not subtracted from this target. The target is the excess return left after accounting for the known factor exposures, including any unexplained expected-return component. In this project, “alpha prediction” means predicting this one-week residual; it does not mean predicting a persistent, already-proven economic alpha.

The final row has no future holding-period return and is therefore unavailable as a label. The notebook also computes a cross-sectional z-scored target for reference, but the implemented forecasting suite trains on the raw residual-return target scaled to percentage-point units.

### 4.3 Units and loss

Neural models and the ML ensemble train against \(100y_{i,t}\). This avoids extremely small neural targets. Forecasts are divided by 100 before portfolio construction, returning to decimal weekly units.

For a neural training date with \(n_t\) labeled eligible stocks:

\[
L_t=\frac{1}{n_t}\sum_i m_{i,t}\big(\hat y^{(\%)}_{i,t}-100y_{i,t}\big)^2,
\qquad L=\frac{1}{|\mathcal T|}\sum_{t\in\mathcal T}L_t.
\]

Each date receives equal weight, even if its number of usable stock labels differs. Masked stocks do not contribute to the loss.

## 5. Feature engineering

### 5.1 The 21 input features

All windows below are in **weeks**, because features are computed after weekly resampling. For example, the 14-period RSI is a 14-week indicator here, not a 14-day indicator.

| Group | Feature names | Calculation / interpretation | Count |
|---|---|---|---:|
| Momentum | `mom_4w`, `mom_12w`, `mom_26w`, `mom_52w` | Adjusted-price change over 4, 12, 26, or 52 weeks | 4 |
| Reversal | `rev_1w`, `rev_2w` | Negative one-week return and negative two-week price change | 2 |
| Volatility | `vol_4w`, `vol_12w`, `vol_26w` | Rolling standard deviation of weekly returns | 3 |
| Volatility change | `vol_change` | Four-week volatility divided by 12-week volatility | 1 |
| Return autocorrelation | `ret_vol_corr` | Lag-one return correlation over a 12-week window, implemented with 11 return pairs | 1 |
| RSI | `rsi_14` | Ratio of rolling gains to losses from weekly price changes | 1 |
| Bollinger position | `bb_position` | Price position within a 20-week mean ± two-standard-deviation band | 1 |
| MACD | `macd_signal` | Difference between 12/26-span EMA MACD and its 9-span signal, divided by price | 1 |
| Moving-average distance | `dist_ma_10`, `dist_ma_50` | Price divided by the respective moving average minus one | 2 |
| Factor exposures | `beta_mkt`, `beta_smb`, `beta_hml`, `beta_rmw`, `beta_cma` | Rolling FF5 loadings | 5 |
| **Total** | | | **21** |

Despite its name, `ret_vol_corr` is **return autocorrelation**, not a measured price-volume correlation. Daily share volume is used for the universe screen; it is not a neural input in this implemented feature set.

### 5.2 Normalization, clipping, and latency

Each feature is standardized across stocks within its own date using the cross-sectional mean and population standard deviation. This uses no future-fitted scaler. The feature panels are then lagged by one weekly row before the execution close, and finite model inputs are clipped to the range [−5, +5].

Missing or infinite values are replaced by zeros only inside the numerical tensor. A separate validity mask keeps those observations from becoming genuine model inputs or trade candidates. Zero imputation is not permission to trade a stock whose required data are missing.

A decision on week \(t\) uses the latest engineered snapshot from \(t-1\). The 12-week temporal input spans snapshots \(t-12,\ldots,t-1\). Rolling beta features already have a historical estimation lag before the extra feature lag; the beta used to construct the label is the known coefficient on the decision row.

### 5.3 Shared eligibility

For a fair forecasting comparison, all five models—including the current-snapshot ML and MLP models—must have a complete 12-week history of finite feature snapshots. Temporal models need that sequence; applying the same rule to the other models holds the eligible universe fixed.

At portfolio construction, a stock also needs 52 prior finite weekly returns for the covariance estimate. Eligibility never depends on whether the stock’s future return will be convenient or profitable. If a stock is held and its realized return is missing, the ledger stops with an error rather than silently deleting the position.

For direct portfolio training, the feature-history and prior-return masks also determine which weights may be emitted. For the index overlay, the stock must additionally belong to the historically available IVV snapshot. Stock-order permutations do not carry economic information.

## 6. Model architectures

### 6.1 Shared neural components

The forecasting models use a 32-dimensional feature embedding. Each Transformer encoder layer has four attention heads, a feed-forward width of 64, GELU activation, and 15% dropout. The common scalar head is:

`LayerNorm(32) → Linear(32,32) → GELU → Dropout(0.15) → Linear(32,1)`.

With four heads, each head operates on eight dimensions. Stock embeddings share the same parameters. There are no ticker-position embeddings.

Attention can mix learned feature representations across relevant tokens, but the experiment does not extract or validate an attention-based feature-importance analysis. It would be incorrect to claim that the results identify which companies “caused” a prediction.

### 6.2 Cross-sectional Transformer

- Input shape: `[batch of dates, stocks, 21 features]`.
- Embed each stock into 32 dimensions.
- Apply two encoder layers across stocks on the same decision date.
- Apply the shared regression head to each stock.
- Output one residual-return forecast per eligible stock.
- Parameter count: **18,945**.

This model can compare companies within a date. It could learn relative relationships that a stock-by-stock MLP cannot explicitly represent through attention. It does not receive a sequence of 12 raw weekly tokens; temporal information enters through engineered momentum, volatility, and other rolling features.

### 6.3 Temporal Transformer

- Input shape: `[batch, stocks, 12 historical weeks, 21 features]`.
- Embed features and add learned time-position embeddings.
- Reshape the data so each eligible stock’s history is encoded independently.
- Apply two temporal encoder layers with shared weights across stocks.
- Use the final historical token representation and the scalar head.
- Parameter count: **19,329**.

The attention operation does not mix different stocks. However, inputs were normalized within cross sections, so it is not entirely independent of other stocks at the preprocessing level.

Temporal attention is bidirectional within the observed historical window. A causal attention mask is not necessary for this endpoint-only prediction because every supplied token predates execution. No future token is included. This does not remove the need for chronological sample splits and purges.

### 6.4 Hybrid Transformer

- Start with the same 12-week per-stock temporal encoder.
- Take each stock’s final historical representation.
- Pass those representations through two additional cross-sectional encoder layers.
- Apply the shared scalar head.
- Parameter count: **36,417**.

This combines temporal patterns within a stock with relationships across stocks. It has four encoder layers in total, twice the encoder depth of either individual Transformer and substantially more parameters.

### 6.5 MLP ablation

The MLP uses the same current-snapshot input projection and scalar head, but removes the attention encoder. Parameter count: **1,857**.

“Ablation” means removing a component to investigate whether it helps. Here, the comparison asks whether attention adds value relative to a smaller shared stock-level network. It is not a perfectly isolated test: the MLP has fewer parameters, and unlike temporal models it does not receive the full 12-token history. History-matched and parameter-matched controls remain future work.

### 6.6 Traditional ML ensemble

The baseline averages three predictions equally after fitting them to the same allowed training period:

| Component | Prespecified settings |
|---|---|
| ElasticNet | `alpha=0.01`, `l1_ratio=0.5`, `max_iter=10000` |
| Random forest | 100 trees, maximum depth 6, minimum leaf size 30, one worker |
| XGBoost | 100 trees, maximum depth 3, learning rate 0.05, row and column sampling 0.8, one worker |

Eligible stock/date rows are pooled for these regressors. Their parameters are fixed; there is no randomized row-wise cross-validation that would mix contemporaneous stocks across train and validation partitions. Unlike the neural MSE loss, the baseline’s pooled-row fitting is not explicitly equal-weighted by date when usable stock counts differ.

### 6.7 Architecture comparison

| Model | Attention across stocks? | Attention across time? | Historical tokens per stock | Parameters |
|---|---|---|---:|---:|
| Cross-sectional Transformer | Yes, two layers | No | 1 snapshot | 18,945 |
| Temporal Transformer | No | Yes, two layers | 12 | 19,329 |
| Hybrid Transformer | Yes, two layers | Yes, two layers | 12 | 36,417 |
| MLP ablation | No | No | 1 snapshot | 1,857 |
| Direct Sharpe, default | Yes, two layers | No | 1 snapshot | 18,945 |
| Index Overlay Sharpe | Yes, two layers | No | 1 snapshot plus historical weight | 18,977 |

The direct and index models reuse the architectural idea, not pretrained forecasting weights. Their scalar outputs are allocation scores, not expected residual returns.

## 7. Training and walk-forward evaluation

### 7.1 Chronological split

Each refit uses a 104-week historical candidate block. The latest 20 dates form validation. One date between the training and validation blocks is purged, leaving 83 nominal training dates. Another decision date immediately before the current refit is excluded conservatively.

For the first refit on November 2, 2018:

| Portion | Dates |
|---|---|
| Training decision dates | October 28, 2016–May 25, 2018 |
| Train/validation purge | June 1, 2018 |
| Validation decision dates | June 8, 2018–October 19, 2018 |
| Pre-refit purge | October 26, 2018 |
| First evaluated decision | November 2, 2018 |
| First evaluated realization | November 9, 2018 |

Forecast training additionally removes dates with fewer than two usable labeled stocks, and requires at least 52 usable training dates and two validation dates. Historical temporal context can precede a split boundary: using already-observed history is different from using future labels.

### 7.2 Neural training settings

| Setting | Value |
|---|---:|
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.001 |
| Maximum epochs | 60 |
| Early-stopping patience | 8 epochs |
| Forecast training batch size | 8 whole dates |
| Gradient norm cap | 1.0 |
| Dropout | 0.15 |
| Refitting interval | Every 4 weeks |
| Portfolio rebalance interval | Every week |

Forecast networks shuffle training **dates** into minibatches; they do not split stocks from the same date across random train/test partitions. Validation is evaluated on later dates. The checkpoint minimizing validation MSE is selected, and each refit starts a fresh model.

The direct portfolio models instead preserve the chronological training path because turnover, costs, and weight drift depend on preceding holdings. Their date chunks limit attention memory, but the resulting weights are concatenated before the portfolio loss is computed. Each direct-training epoch makes one optimizer update for the full training path, unlike the multiple minibatch updates in a forecast-training epoch. Equal maximum epoch counts therefore do not mean equal optimization budgets.

### 7.3 Seeds and scope of replication

All final comparisons use seeds 42, 123, 2024, 3407, and 2025. Seeds control neural initialization, dropout and forecast date shuffling, and the stochastic baseline learners. A given seed is reused when a fresh model is initialized at each refit. Hyperparameters, data, dates, and portfolio constraints remain fixed within a comparison.

Five seeds measure sensitivity to training randomness. They do not create five independent market histories. Reporting the best seed alone would overstate the evidence. Means, sample standard deviations, minima, maxima, and paired differences are therefore retained.

The later index rerun reproduced the earlier index run’s reported metrics exactly. That is useful reproducibility evidence, not an additional independent performance sample.

## 8. Forecast-based portfolio construction

### 8.1 Shared risk model and objective

The forecasting models all produce a vector of weekly residual-return predictions, \(\mu_t\). A Ledoit–Wolf covariance estimate uses the preceding 52 weeks of total stock returns, excluding the execution week. The optimizer minimizes:

\[
\frac{\lambda}{2}w_t^{\top}\Sigma_t w_t-\mu_t^{\top}w_t,
\qquad \lambda=5.
\]

Equivalently, it maximizes predicted residual-return utility after a variance penalty. Inputs are weekly; the objective does not mix an annual expected return with weekly covariance. The implementation uses SciPy’s SLSQP solver. Although legacy notebook reference code includes other optimization methods and PyPortfolioOpt, those alternatives do not drive the enhanced model-suite results reported here.

Using residual-alpha forecasts with total-return covariance standardizes the model comparison. It is not a complete forecast of total expected returns, and it does not explicitly choose the optimal amount of market beta. That distinction becomes important for long-only portfolios and motivates the later index-core design.

### 8.2 Long-only portfolio

Constraints are:

\[
\sum_i w_i=1,\quad 0\leq w_i\leq0.02,\quad
\sum_{i\in s}w_i\leq0.25\quad\text{for each sector }s.
\]

The portfolio remains fully invested even when predictions are weak. With a 2% stock cap, full investment requires at least 50 nonzero positions; sector capacities can require more. Capacity is checked before optimization. There is no return-confidence cutoff or cash option.

Transaction costs are charged in the backtest but are not inside this stage’s optimizer objective. The portfolio may therefore trade aggressively to pursue small differences in estimated utility.

### 8.3 Fixed-neutral long/short portfolio

The first L/S extension sets total gross exposure to 100% and net exposure to zero:

\[
\sum_i |w_i|=1,\qquad \sum_i w_i=0.
\]

This implies 50% long and 50% short. Each sector must also have zero signed net exposure. Absolute stock positions are capped at 2% of NAV, and sector **gross** exposure is capped at 25%.

To make the fixed-gross problem tractable, each sector’s stocks are ranked by forecast alpha. The upper half are long candidates and the lower half are short candidates; an odd middle stock is excluded. Signs are fixed, and the optimizer chooses nonnegative position magnitudes. This is a constrained candidate construction, not an unrestricted optimum over every possible long/short portfolio.

Dollar and sector neutrality do not imply beta neutrality. The long and short books can have different factor exposures even when their dollar values match.

A key weakness is forced participation. The lowest-ranked stock in a sector can still have a positive predicted residual return, yet remain a short candidate. Conversely, a long can be the least negative forecast rather than an attractive absolute forecast. Fixed gross exposure prevents the optimizer from abstaining altogether. Trading costs are again charged after portfolio selection rather than penalized in this optimizer.

### 8.4 Selective L/S portfolio

The selective design removes the fixed-gross requirement and exact dollar/sector neutrality. It combines ranking with an absolute signal threshold:

| Rule | Default |
|---|---|
| Long candidate set | Highest 20% of eligible forecasts across the whole universe |
| Short candidate set | Lowest 20% across the whole universe |
| Long signal threshold | Predicted weekly residual alpha greater than +20 bps |
| Short signal threshold | Predicted alpha below −20 bps minus one week of assumed borrow cost |
| Annual short-borrow assumption | 100 bps on short notional |
| Total gross cap | 100% |
| Absolute net cap | 25% |
| Absolute stock cap | 2% |
| Sector gross cap | 25% |
| Cash | Allowed; residual cash/collateral equals 1 minus net stock exposure |

At a 1% annual borrow assumption, the short threshold is approximately −21.92 bps per week. The top/bottom counts are rounded down. With 100 eligible stocks, at most 20 names per side and a 2% stock cap imply a stricter effective maximum gross of 80%, even though the explicit gross limit is 100%.

The optimizer adds explicit turnover and borrow penalties:

\[
\min_w\ \frac{\lambda}{2}w^{\top}\Sigma w-\mu^{\top}w
+c\sum_i|w_i-\widetilde w_i|
+b_{\mathrm{week}}\sum_i\max(-w_i,0).
\]

Here \(\widetilde w\) is the prior portfolio after return and fee drift. Auxiliary variables represent the absolute turnover terms. Signs are fixed by the candidate gates.

Gates apply to existing holdings as well as new trades. A stock falling outside a gate must be exited, and its exit cost is charged. There is no hysteresis band, separate entry/exit threshold, or calibrated probability-of-profit requirement. A 20-bps point forecast is a decision rule, not proof that a position has reliable signal.

This experiment changes several things together: neutrality, fixed investment, candidate selection, and cost awareness. It cannot identify the isolated contribution of each change without additional controlled ablations.

### 8.5 Forecast replay

For portfolio comparisons, forecasts are read from the completed five-seed source batch. The runner checks training settings, stock universe, evaluation mode, dates, model names, eligibility, and realized target labels before reuse.

Replaying forecasts saves retraining and makes the comparison easier to interpret: different portfolio results are not caused by a newly randomized predictor. It does not turn an exploratory change based on already-inspected results into an untouched out-of-sample test.

## 9. Direct portfolio learning

### 9.1 Motivation and data flow

The forecasting pipeline optimizes MSE and then converts forecasts into weights. The direct experiment asks whether optimizing the eventual investment metric is more effective:

`lagged features → cross-sectional Transformer → allocation scores → constrained weights → chronological net returns → negative Sharpe loss`.

The network is trained independently. It does not consume the old models’ alpha forecasts, and its outputs should not be labeled predicted alphas. Its realized training outcomes are next-week total stock returns and RF.

### 9.2 Differentiable feasibility mapping

Raw scores are transformed using `max_weight * tanh(score)`, with ineligible stocks zeroed. The implementation then shrinks sector blocks if sector gross is too large, shrinks the total book if gross exceeds its cap, and finally shrinks the book if absolute net exceeds its cap.

Every scaling factor is at most one, so later scaling preserves earlier upper bounds. The mapping is differentiable almost everywhere and maintains the 2% stock, 25% sector-gross, 100% total-gross, and ±25% net limits. It is not a Euclidean projection or a numerical mean-variance solve.

No hard 20-bps alpha threshold or top/bottom-20% gate applies, because the model does not predict alpha. It may hold many small positions or no stocks. This means the comparison with selective forecasting portfolios is not a pure change of loss function with every other constraint held identical.

### 9.3 Net-Sharpe objective

For net portfolio returns \(R_t\) and realized weekly RF, let \(e_t=R_t-r_{f,t}\). Training minimizes:

\[
L=-\sqrt{52}\frac{\overline e}{\sqrt{s_e^2+\epsilon^2}},
\qquad \epsilon=0.001.
\]

The 10-bps weekly volatility floor stabilizes training near zero excess-return variance. Reported and validation Sharpe do **not** include this floor. A perfectly risk-free policy receives Sharpe zero by implementation convention.

The differentiable ledger includes stock returns, cash interest, transaction fees, borrow fees, and drift relative to net NAV. Gradients flow through the chronological path; previous holdings affect turnover and costs but are not an explicit network input.

### 9.4 Validation and fallback

Training and validation paths each begin from cash and include entry costs. They do not carry positions across their intervening purge. The test path, however, carries actual holdings continuously across weeks and refits, charging for changes in the selected policy.

Validation chooses the highest ordinary net Sharpe. Cash is also a candidate. If no trained checkpoint beats cash on the historical validation block, the model selects all cash for the next refit interval. The training log records `best_epoch=0` for this fallback.

There are only about 83 weekly portfolio outcomes in a training path, compared with 18,945 parameters. Cross-sectional observations give the network structure, but they do not create hundreds of independent weeks for estimating Sharpe. This small effective time-series sample is a central limitation.

## 10. Index-anchored portfolio learning

### 10.1 Why retain an index core?

Low-net-exposure strategies deliberately remove most net equity exposure. They cannot be expected to collect the full market return merely because their universe contains large-cap stocks. The index extension asks a different question: can the model improve on an investable equity core through controlled stock adjustments?

The executable portfolio holds:

\[
w_{IVV,t}=1,\qquad \sum_i\delta_{i,t}=0,
\]

where \(\delta_i\) is the physical long or short stock overlay. Approximate look-through exposure for a covered stock is:

\[
w^{\mathrm{lookthrough}}_{i,t}\approx b_{i,m(t)}+\delta_{i,t}.
\]

The historical snapshot weights \(b\) are used as an input and exposure reference. Actual P&L uses the real IVV return plus traded stock returns, so missing local histories for other index constituents do not require dropping or renormalizing them out of the core.

### 10.2 Scope and constraints

The model adjusts stocks in the existing historical 100-stock universe, not every member of the S&P 500. Other members remain represented through IVV. A candidate must also appear in the available historical IVV snapshot and meet feature/return-history requirements.

| Constraint | Value / interpretation |
|---|---|
| IVV holding | 100% of NAV |
| Overlay net | Zero |
| Overlay gross | At most 60% of NAV |
| Overlay long and short totals | At most 30% each |
| Individual stock adjustment | At most ±2 percentage points |
| Sector gross adjustment | At most 20% |
| Total physical net exposure | 100% |
| Total physical gross exposure | At most 160% |
| Whole-portfolio cash fallback | No; the core remains invested |
| Fallback | IVV alone |

The old 2% absolute stock cap and 25% absolute portfolio-sector cap are not imposed on the underlying index. They are replaced with **active adjustment limits**. Otherwise, large index constituents could be forced below their baseline weights even before learning an adjustment.

### 10.3 Network and weight mapping

The cross-sectional network receives the 21 lagged engineered features plus historical index weight in percentage-point units. That 22nd feature increases the parameter count from 18,945 to **18,977**. The historical weight follows the snapshot-availability rule rather than the engineering-feature lag.

Allocation scores pass through tanh, are masked, and are centered across eligible stocks. The initial scale bounds each adjustment. Sector gross scaling is applied; positive and negative legs are then reduced to the smaller leg’s notional, preserving zero net. A final global scale enforces the 60% active-gross cap.

Zero adjustments reproduce the IVV core. All scaling operations preserve the preceding upper bounds. The index-only fallback also explicitly emits zero adjustments.

### 10.4 Short positions and economic exposure

An underweight is not necessarily a net short stock exposure. Suppose the historical index proxy weight is 1.0%:

| Overlay | Approximate total stock exposure | Interpretation |
|---:|---:|---|
| +0.5% | 1.5% | Overweight |
| −0.5% | 0.5% | Underweight, still net long on a look-through basis |
| −1.5% | −0.5% | Net short on a look-through basis |

In each negative-overlay case, execution includes a physical short stock position alongside the ETF. Borrow fees apply to the physical short overlay, even when it only offsets a positive ETF holding. The simulation does not assume that an ETF holding eliminates the stock-borrow requirement.

The overlay is dollar-neutral; **the total portfolio is not market-neutral**. It remains net 100% invested, and no explicit beta-neutrality or tracking-error constraint is imposed on the adjustments.

### 10.5 Objective, fallback, and benchmark

The objective remains **net Sharpe relative to cash**, as requested. It is not information ratio relative to IVV. Training uses the same stabilized ratio and chronological differentiable ledger as Direct Sharpe.

Validation compares each trained checkpoint with IVV alone, both including the relevant explicit costs. If no checkpoint improves historical validation Sharpe, the next refit interval uses IVV alone. This is model selection based on prior data, not a guarantee that the chosen overlay will outperform next month.

Both strategy and benchmark pay the 10-bps trading-cost rate, including initial ETF purchase. IVV adjusted returns incorporate distributions and the fund’s embedded expenses. The benchmark is therefore an investable ETF-core comparison under the simulation convention, not a free official index series.

Snapshot weights are held fixed for model input and approximate look-through reporting between releases. They are not drifted into exact weekly constituent weights. The ETF’s actual return handles its internal changing exposures; no claim of exact weekly index replication is made from the snapshot file.

## 11. Return, transaction-cost, and borrow accounting

Let \(w_t\) be target signed positions as fractions of starting NAV. For the index strategy, this vector includes IVV and the separate stock overlay. Define:

\[
G_t=\sum_i|w_{i,t}|,\qquad N_t=\sum_iw_{i,t},\qquad C_t=1-N_t.
\]

Gross exposure measures absolute position size; net exposure measures signed investment. Cash/collateral can exceed 100% if the portfolio is net short.

For previous drifted holdings \(\widetilde w_{t-1}\), turnover is:

\[
TO_t=\sum_i|w_{i,t}-\widetilde w_{i,t-1}|.
\]

The sum is taken over the union of previous and current assets. This includes entries, exits, short covers, and the initial investment. It is the full absolute traded-notional convention, not half-turnover.

With \(c=10/10{,}000=0.001\), annual borrow \(b=0.01\), and cash-rate fraction \(\eta=1\):

\[
TC_t=c\,TO_t,
\qquad BC_t=\frac{b}{52}\sum_i\max(-w_{i,t},0),
\]

\[
R^{gross}_{t+1}=\sum_iw_{i,t}r_{i,t+1}+C_t\eta r_{f,t+1},
\qquad
R^{net}_{t+1}=R^{gross}_{t+1}-TC_t-BC_t.
\]

Positions drift relative to net end-of-week NAV:

\[
\widetilde w_{i,t}=\frac{w_{i,t}(1+r_{i,t+1})}{1+R^{net}_{t+1}}.
\]

Fees settle at the end of the modeled week. A rising shorted stock contributes a loss, and a falling short contributes a gain. There is no terminal liquidation charge. Nonfinite held returns, returns below −100% for held stocks, or nonpositive NAV trigger errors.

For fixed 50% shorts, a 1% annual borrow assumption costs roughly 0.5% of NAV annually before compounding. Trading costs can be much larger when both sides are repeatedly refreshed. A zero-net stock book also earns cash/collateral interest under the full-RF assumption; this is not leverage-free economic arbitrage because stock P&L, fees, financing assumptions, and operational constraints remain relevant.

No explicit stock-loan availability, security-specific borrow rate, market impact, bid/ask model, forced buy-in, or margin-spread model is included. Costs are scenario assumptions rather than measured executable quotes.

### Accounting consistency

All stages, including long-only, were rerun after the total-return correction and use the same signed, fee-adjusted NAV ledger described above.

## 12. Metrics and reporting conventions

### 12.1 Consistent metric calculation

All main tables below were regenerated from saved weekly returns using the current notebook metric function and the same realized weekly RF series. This harmonizes the Sharpe and Sortino definitions across stages. Historical outputs used a slightly different excess-return denominator/threshold convention, so their last decimal places can differ.

The audit is available in [report_assets/metric_version_audit.csv](report_assets/metric_version_audit.csv). Recomputed and saved CAGR, Sharpe, Sortino and maximum drawdown agree to numerical precision in every stage. Underlying simulated returns and allocations have not been altered.

### 12.2 Definitions

For \(T=107\) weekly returns and \(V_0=1\):

| Metric | Implemented definition | Interpretation |
|---|---|---|
| Total return | \(\prod_t(1+R_t)-1\) | Cumulative net wealth change |
| CAGR | \(\left[\prod_t(1+R_t)\right]^{52/T}-1\) | Annualized compound growth using a 52-week year |
| Volatility | \(\sqrt{52}\,s(R_t)\) | Annualized sample standard deviation of total net returns |
| Sharpe | \(\sqrt{52}\,\overline{R_t-RF_t}/s(R_t-RF_t)\) | Excess-return reward per unit of excess-return volatility |
| Sortino | Annualized mean excess return divided by annualized RMS negative excess return | Downside risk measured over all weeks, with nonnegative excess observations contributing zero |
| Maximum drawdown | Minimum \(V_t/\max(1,V_1,\ldots,V_t)-1\) | Worst decline from an initial or subsequent wealth peak |
| Calmar | CAGR divided by absolute maximum drawdown | Growth relative to the worst observed drawdown |
| Win rate | Fraction of weeks with net return greater than zero | Not the fraction of weeks beating IVV |
| Average turnover | Mean full absolute traded notional / starting NAV | Weekly trading intensity |
| Average cost, bps | Mean weekly trading plus borrowing cost × 10,000 | Cost per portfolio NAV, not a quoted per-trade fee |
| Rank IC | Weekly Spearman correlation of forecasts with realized residual-return labels | Prediction-ranking diagnostic, averaged across dates |

A zero-volatility excess-return policy receives Sharpe zero by convention. Cash’s downside deviation can be zero, in which case Sortino is undefined and displayed as “—”. A negative Sharpe can coexist with positive CAGR if the strategy underperforms cash on a mean excess-return basis.

### 12.3 Seed aggregation and gross returns

Unless stated otherwise, tables show arithmetic means of the five **per-seed metrics**. A mean CAGR is not the CAGR of a separately backtested ensemble. Likewise, averaging seeded NAV curves is a descriptive chart, not evidence for an implementable averaged-weight strategy.

Gross-return comparisons remove explicit trading and borrowing fees from the realized allocation path. They do not retrain the model without costs, resolve a cost-free optimizer, reverse past fee-induced changes in holdings, or remove IVV’s embedded fund expenses.

## 13. Detailed results by experiment

### 13.1 Stage 1 — Long-only forecasting models

<!-- BEGIN TABLE:stage1_main -->

| Strategy | CAGR | Sharpe | Volatility | Max Drawdown | Total Return |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | 8.97% | 0.415 | 25.00% | -34.44% | 19.34% |
| Transformer | 11.05% | 0.496 | 24.32% | -32.46% | 24.09% |
| Temporal Transformer | 9.72% | 0.441 | 24.85% | -32.97% | 21.05% |
| Hybrid Transformer | 9.20% | 0.419 | 25.39% | -34.24% | 19.87% |
| MLP ablation | 11.48% | 0.514 | 24.15% | -31.89% | 25.09% |
| Market (Benchmark) | 17.22% | 0.705 | 25.05% | -32.25% | 38.66% |

<!-- END TABLE:stage1_main -->

Additional assignment metrics:

<!-- BEGIN TABLE:stage1_other -->

| Strategy | Sortino | Calmar | Win Rate | Avg Turnover | Avg Cost (bps) |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | 0.552 | 0.261 | 61.87% | 35.39% | 3.54 |
| Transformer | 0.668 | 0.340 | 62.43% | 36.99% | 3.70 |
| Temporal Transformer | 0.601 | 0.294 | 61.68% | 33.06% | 3.31 |
| Hybrid Transformer | 0.571 | 0.269 | 60.37% | 35.55% | 3.55 |
| MLP ablation | 0.695 | 0.360 | 62.62% | 36.23% | 3.62 |
| Market (Benchmark) | 0.978 | 0.534 | 61.68% | 0.00% | 0.00 |

<!-- END TABLE:stage1_other -->

The MLP has the highest mean portfolio CAGR among the tested model portfolios, followed by the cross-sectional and temporal Transformers. The hybrid’s extra complexity does not improve on those simpler neural alternatives. All three Transformers are ahead of the ML ensemble on mean CAGR, and all five portfolios underperform the market comparator over this period.

This does not establish that attention has no value in finance. It shows that, under this feature set, training window, optimizer, universe, and test history, the extra architecture did not consistently translate into superior portfolio returns. Factor-residual prediction also does not directly optimize the total return of a fully invested equity portfolio.

The market comparison has limits: the stock universe is a fixed historical liquidity selection with stock and sector caps, while the comparator is the broader Fama–French market series. The comparison is useful context, not a perfectly matched index-replication test.

Mean forecast rank IC:

<!-- BEGIN TABLE:ic -->

| Strategy | Mean Rank IC |
| --- | --- |
| ML ensemble | 0.038 |
| Transformer | 0.025 |
| Temporal Transformer | 0.024 |
| Hybrid Transformer | 0.024 |
| MLP ablation | 0.019 |

<!-- END TABLE:ic -->

The ML ensemble’s mean rank IC is higher than those of the neural models, despite not producing the best long-only portfolio CAGR. Ranking skill, prediction magnitude, covariance interaction, constraints, and turnover can lead to different rankings of forecasting and investment performance. These IC values remain the same when the identical forecasts are replayed under different portfolio rules.

### 13.2 Stage 2 — Fixed-neutral L/S

<!-- BEGIN TABLE:stage2_main -->

| Strategy | CAGR | Sharpe | Volatility | Max Drawdown | Total Return |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | 1.76% | 0.093 | 4.97% | -3.86% | 3.66% |
| Transformer | -0.79% | -0.405 | 5.02% | -8.04% | -1.59% |
| Temporal Transformer | -1.21% | -0.587 | 4.41% | -5.87% | -2.47% |
| Hybrid Transformer | -1.83% | -0.713 | 4.54% | -7.45% | -3.61% |
| MLP ablation | 0.50% | -0.187 | 4.41% | -5.51% | 1.05% |
| Market (Benchmark) | 17.22% | 0.705 | 25.05% | -32.25% | 38.66% |
| Cash (Benchmark) | 1.42% | 0.000 | 0.14% | 0.00% | 2.93% |

<!-- END TABLE:stage2_main -->

Additional metrics:

<!-- BEGIN TABLE:stage2_other -->

| Strategy | Sortino | Calmar | Win Rate | Avg Turnover | Avg Cost (bps) |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | 0.138 | 0.473 | 54.58% | 72.06% | 8.17 |
| Transformer | -0.523 | -0.089 | 49.72% | 74.60% | 8.42 |
| Temporal Transformer | -0.802 | -0.210 | 46.54% | 64.77% | 7.44 |
| Hybrid Transformer | -0.893 | -0.095 | 46.17% | 67.52% | 7.71 |
| MLP ablation | -0.249 | 0.106 | 53.27% | 71.53% | 8.11 |
| Market (Benchmark) | 0.978 | 0.534 | 61.68% | 0.00% | 0.00 |
| Cash (Benchmark) | — | 0.000 | 73.83% | 0.00% | 0.00 |

<!-- END TABLE:stage2_other -->

The fixed-neutral design produces much lower volatility and smaller drawdowns than a fully invested equity portfolio, but it incurs substantial turnover costs. The ML ensemble has positive mean CAGR and slightly positive mean excess Sharpe; the cross-sectional, temporal, and hybrid models have negative mean CAGR. The MLP’s mean CAGR is positive but its excess Sharpe is negative.

Therefore, the correct description is not “every long/short model lost money.” The more precise finding is that several neural portfolios lost money on average, and most did not provide convincing cash-relative performance after costs.

The design no longer receives a large positive net equity allocation. Its returns must instead come from the difference between selected longs and shorts, plus cash carry, less costs. Weak relative signals can be overwhelmed by turnover and borrow charges. Since fixed gross forces investment, the portfolio cannot simply decline to trade an unconvincing week.

### 13.3 Stage 3 — Selective L/S

<!-- BEGIN TABLE:stage3_main -->

| Strategy | CAGR | Sharpe | Volatility | Max Drawdown | Total Return |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | -0.94% | -0.325 | 6.64% | -10.30% | -1.91% |
| Transformer | 2.30% | 0.141 | 5.72% | -6.79% | 4.90% |
| Temporal Transformer | 0.52% | -0.106 | 5.94% | -6.79% | 1.09% |
| Hybrid Transformer | 0.48% | -0.117 | 6.20% | -7.41% | 1.11% |
| MLP ablation | 1.42% | 0.045 | 5.65% | -5.58% | 2.97% |
| Market (Benchmark) | 17.22% | 0.705 | 25.05% | -32.25% | 38.66% |
| Cash (Benchmark) | 1.42% | 0.000 | 0.14% | 0.00% | 2.93% |

<!-- END TABLE:stage3_main -->

Additional metrics:

<!-- BEGIN TABLE:stage3_other -->

| Strategy | Sortino | Calmar | Win Rate | Avg Turnover | Avg Cost (bps) |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | -0.429 | -0.073 | 53.46% | 33.67% | 3.70 |
| Transformer | 0.274 | 0.563 | 58.69% | 33.66% | 3.66 |
| Temporal Transformer | -0.139 | 0.154 | 54.21% | 33.62% | 3.73 |
| Hybrid Transformer | -0.085 | 0.267 | 55.70% | 35.49% | 3.96 |
| MLP ablation | 0.077 | 0.360 | 54.21% | 31.35% | 3.46 |
| Market (Benchmark) | 0.978 | 0.534 | 61.68% | 0.00% | 0.00 |
| Cash (Benchmark) | — | 0.000 | 73.83% | 0.00% | 0.00 |

<!-- END TABLE:stage3_other -->

The cross-sectional Transformer improves from approximately −0.79% CAGR under fixed-neutral L/S to +2.30% under selective L/S, while mean turnover falls from roughly 75% to 34% of NAV per week. Its cost-aware and selective implementation is the strongest of these low-net-exposure forecast-based strategies on average.

The change does not help every model. The ML ensemble drops from approximately +1.76% to −0.94% CAGR. The MLP, temporal, and hybrid models improve to modest positive CAGR; only the cross-sectional Transformer and the MLP have positive mean excess Sharpe.

This is evidence that portfolio rules interact with model forecasts. It is not evidence that the selected 20-bps cutoff is universally optimal. No threshold sweep establishes that claim, and later design choices used an already-inspected test period.

![The same forecasts under three portfolio mandates](report_assets/portfolio_progression.png)

**Figure interpretation:** Forecast values are held fixed across the three stages. Exposure mandates differ. Use the figure to discuss portfolio sensitivity, not to rank unmatched risk mandates as if they were interchangeable products.

### 13.4 Stage 4 — Direct Sharpe portfolio

The table includes the forecast-based selective portfolios evaluated alongside the direct model, so its comparison is explicit.

<!-- BEGIN TABLE:stage4_main -->

| Strategy | CAGR | Sharpe | Volatility | Max Drawdown | Total Return |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | -0.94% | -0.325 | 6.64% | -10.30% | -1.91% |
| Transformer | 2.30% | 0.141 | 5.72% | -6.79% | 4.90% |
| Temporal Transformer | 0.52% | -0.106 | 5.94% | -6.79% | 1.09% |
| Hybrid Transformer | 0.48% | -0.117 | 6.20% | -7.41% | 1.11% |
| MLP ablation | 1.42% | 0.045 | 5.65% | -5.58% | 2.97% |
| Direct Sharpe | -1.22% | -0.597 | 4.46% | -8.67% | -2.43% |
| Market (Benchmark) | 17.22% | 0.705 | 25.05% | -32.25% | 38.66% |
| Cash (Benchmark) | 1.42% | 0.000 | 0.14% | 0.00% | 2.93% |

<!-- END TABLE:stage4_main -->

Additional metrics:

<!-- BEGIN TABLE:stage4_other -->

| Strategy | Sortino | Calmar | Win Rate | Avg Turnover | Avg Cost (bps) |
| --- | --- | --- | --- | --- | --- |
| ML ensemble | -0.429 | -0.073 | 53.46% | 33.67% | 3.70 |
| Transformer | 0.274 | 0.563 | 58.69% | 33.66% | 3.66 |
| Temporal Transformer | -0.139 | 0.154 | 54.21% | 33.62% | 3.73 |
| Hybrid Transformer | -0.085 | 0.267 | 55.70% | 35.49% | 3.96 |
| MLP ablation | 0.077 | 0.360 | 54.21% | 31.35% | 3.46 |
| Direct Sharpe | -0.691 | -0.101 | 57.20% | 12.39% | 1.43 |
| Market (Benchmark) | 0.978 | 0.534 | 61.68% | 0.00% | 0.00 |
| Cash (Benchmark) | — | 0.000 | 73.83% | 0.00% | 0.00 |

<!-- END TABLE:stage4_other -->

Direct Sharpe by seed:

<!-- BEGIN TABLE:direct_seeds -->

| seed | CAGR | Sharpe | Max Drawdown | Total Return |
| --- | --- | --- | --- | --- |
| 42 | -3.77% | -1.278 | -10.52% | -7.61% |
| 123 | 2.02% | 0.168 | -7.30% | 4.21% |
| 2024 | -3.11% | -1.068 | -9.72% | -6.30% |
| 3407 | -2.14% | -0.738 | -8.98% | -4.35% |
| 2025 | 0.93% | -0.066 | -6.85% | 1.91% |

<!-- END TABLE:direct_seeds -->

Direct Sharpe averages approximately −1.22% net CAGR and −0.597 Sharpe. Its average gross CAGR is still negative, approximately −0.47%, so fees are not the only explanation. It holds cash in roughly 35% of weeks and uses only about 24% average gross stock exposure.

One seed has positive excess Sharpe; the others do not. The worst seed’s total return is approximately −7.61% over the evaluation period. The model’s ability to optimize historical Sharpe did not provide stable generalization to subsequent weeks.

Plausible contributors include noisy return estimates, a small effective number of weekly training outcomes, a ratio objective with an estimated denominator, checkpoint-selection noise, and a relatively flexible network. These are explanations consistent with the evidence, not experimentally isolated causal findings. Comparing this model with the index overlay also changes exposure, prior structure, eligibility, and fallback—not only the objective.

### 13.5 Stage 5 — IVV core plus learned stock adjustments

<!-- BEGIN TABLE:stage5_main -->

| Strategy | CAGR | Sharpe | Volatility | Max Drawdown | Total Return |
| --- | --- | --- | --- | --- | --- |
| Index Overlay Sharpe | 16.38% | 0.694 | 24.10% | -30.87% | 36.66% |
| IVV (Benchmark) | 16.04% | 0.671 | 24.68% | -31.83% | 35.82% |

<!-- END TABLE:stage5_main -->

Additional metrics:

<!-- BEGIN TABLE:stage5_other -->

| Strategy | Sortino | Calmar | Win Rate | Avg Turnover | Avg Cost (bps) |
| --- | --- | --- | --- | --- | --- |
| Index Overlay Sharpe | 0.953 | 0.532 | 60.19% | 16.62% | 1.92 |
| IVV (Benchmark) | 0.926 | 0.504 | 58.88% | 0.94% | 0.09 |

<!-- END TABLE:stage5_other -->

The index overlay raises mean CAGR by about **0.34 percentage points** and mean Sharpe by about **0.023** relative to IVV. Mean annualized volatility falls by about 0.58 percentage points, and mean maximum drawdown improves by about 0.96 percentage points. These are small changes relative to the approximately 24% annualized volatility of the overall portfolio.

Mean total net return is approximately 36.66%, compared with IVV’s 35.82%. This is the average of seeded terminal returns. The direct model’s much lower return is not a clean measure of improvement attributable to the index-overlay architecture: the index strategy retains a full equity core, while Direct Sharpe’s net exposure is capped at ±25%.

Per-seed results:

<!-- BEGIN TABLE:index_seeds -->

| seed | CAGR | Sharpe | Max Drawdown | Total Return |
| --- | --- | --- | --- | --- |
| 42 | 17.45% | 0.721 | -31.55% | 39.23% |
| 123 | 15.24% | 0.652 | -31.83% | 33.89% |
| 2024 | 17.63% | 0.745 | -29.30% | 39.67% |
| 3407 | 16.93% | 0.725 | -29.83% | 37.97% |
| 2025 | 14.67% | 0.627 | -31.83% | 32.52% |

<!-- END TABLE:index_seeds -->

Seeds 42, 2024, and 3407 beat IVV on CAGR and Sharpe. Seeds 123 and 2025 underperform. The best CAGR is approximately 17.63%; the worst is 14.67%. Selecting only the best seed would materially overstate the consistency of the result.

![Index strategy NAV paths and IVV](report_assets/index_equity_curves.png)

**Figure interpretation:** Faint paths are the five seeded portfolios. The dark blue curve is their arithmetic mean NAV, not a backtested weight ensemble. IVV is the orange comparator. Both reflect the explicit simulated cost convention.

![Index strategy returns by seed](report_assets/index_seed_returns.png)

**Figure interpretation:** Three of five bars exceed IVV’s horizontal reference. Seed variation is meaningful relative to the average incremental gain.

## 14. Costs, exposure, and seed sensitivity

### 14.1 Gross versus net returns

<!-- BEGIN TABLE:costs -->

| stage | Strategy | Gross CAGR | CAGR | Avg Transaction Cost (bps) | Avg Borrow Cost (bps) |
| --- | --- | --- | --- | --- | --- |
| Direct Sharpe comparison | Direct Sharpe | -0.47% | -1.22% | 1.24 | 0.20 |
| Fixed-neutral L/S | Hybrid Transformer | 2.19% | -1.83% | 6.75 | 0.96 |
| Fixed-neutral L/S | ML ensemble | 6.17% | 1.76% | 7.21 | 0.96 |
| Fixed-neutral L/S | MLP ablation | 4.83% | 0.50% | 7.15 | 0.96 |
| Fixed-neutral L/S | Temporal Transformer | 2.69% | -1.21% | 6.48 | 0.96 |
| Fixed-neutral L/S | Transformer | 3.65% | -0.79% | 7.46 | 0.96 |
| Index overlay | Index Overlay Sharpe | 17.55% | 16.38% | 1.66 | 0.26 |
| Long-only | Hybrid Transformer | 11.24% | 9.20% | 3.55 | 0.00 |
| Long-only | ML ensemble | 11.00% | 8.97% | 3.54 | 0.00 |
| Long-only | MLP ablation | 13.60% | 11.48% | 3.62 | 0.00 |
| Long-only | Temporal Transformer | 11.61% | 9.72% | 3.31 | 0.00 |
| Long-only | Transformer | 13.21% | 11.05% | 3.70 | 0.00 |
| Selective L/S | Hybrid Transformer | 2.57% | 0.48% | 3.55 | 0.41 |
| Selective L/S | ML ensemble | 0.98% | -0.94% | 3.37 | 0.33 |
| Selective L/S | MLP ablation | 3.26% | 1.42% | 3.14 | 0.32 |
| Selective L/S | Temporal Transformer | 2.49% | 0.52% | 3.36 | 0.37 |
| Selective L/S | Transformer | 4.27% | 2.30% | 3.37 | 0.30 |

<!-- END TABLE:costs -->

Trading costs are especially material for fixed-neutral portfolios. For example, the fixed-neutral cross-sectional Transformer pays about 8.42 bps of total cost per week on average, compared with about 3.66 bps under selective construction. The selective rules reduce trading substantially, but also alter which opportunities are taken.

The index overlay averages approximately **17.55% gross CAGR versus 16.38% net CAGR**. The difference is about 1.17 percentage points of compound annual growth on the realized path. Average weekly explicit fees are about 1.92 bps, compared with roughly 0.094 bps for IVV alone. That difference helps explain why an apparent gross edge is not always a net edge; seed 123, for example, has a positive gross CAGR advantage but a negative net advantage.

Multiplying mean weekly fees by 52 gives a rough annual cost scale, not an exact CAGR difference. Compounding, timing, and fee-adjusted drift explain why these quantities differ.

### 14.2 Exposure and fallback behavior

<!-- BEGIN TABLE:exposures -->

| stage | Strategy | Avg Gross Exposure | Avg Net Exposure | Cash-only Weeks | Index-only Weeks |
| --- | --- | --- | --- | --- | --- |
| Direct Sharpe comparison | Direct Sharpe | 24.30% | 3.97% | 35.33% | — |
| Index overlay | Index Overlay Sharpe | 127.19% | 100.00% | — | 32.15% |
| Selective L/S | Hybrid Transformer | 49.76% | 7.15% | 1.12% | — |
| Selective L/S | ML ensemble | 46.06% | 11.37% | 0.00% | — |
| Selective L/S | MLP ablation | 40.17% | 6.73% | 0.00% | — |
| Selective L/S | Temporal Transformer | 46.62% | 7.93% | 0.00% | — |
| Selective L/S | Transformer | 41.86% | 11.07% | 0.19% | — |

<!-- END TABLE:exposures -->

“Cash-only Weeks” and “Index-only Weeks” are **fractions**, despite their exported names. A dash means that the statistic does not apply or was not exported for that strategy.

The index strategy averages about 127.19% physical gross exposure: 100% IVV plus approximately 13.60% stock longs and 13.60% stock shorts. The portfolio remains net 100% invested. It chooses index-only allocations in about 32.15% of evaluation weeks, ranging from 20 to 52 weeks across seeds.

For Direct Sharpe, average net stock exposure is only about +3.97%, with substantial variation across seeds. Its economic risk is therefore very different from the index strategy even though both optimize a Sharpe-based objective.

### 14.3 CAGR dispersion across seeds

The following table reports arithmetic means, sample standard deviations, minima, and maxima. Standard deviations are in return units: a displayed 1.35% corresponds to approximately 1.35 percentage points of CAGR dispersion, not a percentage change in CAGR.

<!-- BEGIN TABLE:dispersion -->

| stage | Strategy | mean | std | min | max |
| --- | --- | --- | --- | --- | --- |
| Direct Sharpe comparison | Direct Sharpe | -1.22% | 2.55% | -3.77% | 2.02% |
| Fixed-neutral L/S | Hybrid Transformer | -1.83% | 3.58% | -7.91% | 0.81% |
| Fixed-neutral L/S | ML ensemble | 1.76% | 0.28% | 1.46% | 2.14% |
| Fixed-neutral L/S | MLP ablation | 0.50% | 1.43% | -0.75% | 2.68% |
| Fixed-neutral L/S | Temporal Transformer | -1.21% | 0.85% | -2.23% | 0.10% |
| Fixed-neutral L/S | Transformer | -0.79% | 1.71% | -3.17% | 1.46% |
| Index overlay | Index Overlay Sharpe | 16.38% | 1.35% | 14.67% | 17.63% |
| Long-only | Hybrid Transformer | 9.20% | 1.08% | 7.93% | 10.44% |
| Long-only | ML ensemble | 8.97% | 0.56% | 8.25% | 9.64% |
| Long-only | MLP ablation | 11.48% | 1.72% | 9.73% | 13.76% |
| Long-only | Temporal Transformer | 9.72% | 1.95% | 7.21% | 11.59% |
| Long-only | Transformer | 11.05% | 1.17% | 9.21% | 12.31% |
| Selective L/S | Hybrid Transformer | 0.48% | 3.79% | -6.24% | 2.72% |
| Selective L/S | ML ensemble | -0.94% | 1.63% | -3.00% | 1.13% |
| Selective L/S | MLP ablation | 1.42% | 1.45% | -0.05% | 3.46% |
| Selective L/S | Temporal Transformer | 0.52% | 1.16% | -0.60% | 2.41% |
| Selective L/S | Transformer | 2.30% | 3.41% | -2.47% | 6.16% |

<!-- END TABLE:dispersion -->

Seed dispersion is a robustness diagnostic. It is not a confidence interval for expected future returns, because every seed observes the same 107 market weeks.

## 15. Statistical evidence

### 15.1 Paired circular-block bootstrap

For each seed and strategy comparison, the procedure aligns the two weekly return series and forms:

\[
d_t=R^{strategy}_t-R^{baseline}_t.
\]

It samples contiguous circular blocks of eight weeks, concatenates enough blocks to reach 107 observations, and repeats this 2,000 times using a fixed bootstrap seed. Each resampled statistic is \(52\overline d\). The 2.5th and 97.5th percentiles form a nominal 95% interval.

The pairing keeps the market weeks matched between strategies. Blocks preserve some short-range dependence. The interval concerns **annualized arithmetic mean return differences**, not CAGR differences, Sharpe differences, or a probability that the strategy will outperform in the future.

### 15.2 Index-overlay intervals versus IVV

<!-- BEGIN TABLE:index_bootstrap -->

| seed | annual_mean_difference | ci_low | ci_high |
| --- | --- | --- | --- |
| 42 | 1.20% | -2.76% | 5.25% |
| 123 | -0.82% | -4.40% | 2.61% |
| 2024 | 1.13% | -3.69% | 6.06% |
| 3407 | 0.50% | -4.07% | 5.02% |
| 2025 | -1.26% | -3.60% | 1.06% |

<!-- END TABLE:index_bootstrap -->

For example, seed 42’s annualized mean difference is about +1.20 percentage points, but its interval spans approximately −2.76 to +5.25 percentage points. The corresponding CAGR difference is +1.41 percentage points; they are different statistics.

All five intervals include zero. Thus, the evidence does not establish a reliable incremental return advantage over IVV at the nominal 95% level under this bootstrap specification.

![Paired bootstrap intervals for the index overlay](report_assets/index_bootstrap.png)

### 15.3 Evidence across the forecasting stages

The next table counts, out of five seeds, positive point estimates, intervals whose lower bound is positive, and intervals whose upper bound is negative. Forecasting comparisons use the same-seed ML ensemble as baseline; the index comparison uses IVV.

<!-- BEGIN TABLE:bootstrap_evidence -->

| stage | strategy | positive_estimates | positive_lower_limits | negative_upper_limits |
| --- | --- | --- | --- | --- |
| Direct Sharpe comparison | Direct Sharpe | 2 | 0 | 0 |
| Direct Sharpe comparison | Hybrid Transformer | 4 | 0 | 0 |
| Direct Sharpe comparison | MLP ablation | 4 | 0 | 0 |
| Direct Sharpe comparison | Temporal Transformer | 4 | 0 | 0 |
| Direct Sharpe comparison | Transformer | 4 | 0 | 0 |
| Fixed-neutral L/S | Hybrid Transformer | 0 | 0 | 1 |
| Fixed-neutral L/S | MLP ablation | 1 | 0 | 0 |
| Fixed-neutral L/S | Temporal Transformer | 0 | 0 | 0 |
| Fixed-neutral L/S | Transformer | 0 | 0 | 0 |
| Index overlay | Index Overlay Sharpe | 3 | 0 | 0 |
| Long-only | Hybrid Transformer | 3 | 0 | 0 |
| Long-only | MLP ablation | 5 | 1 | 0 |
| Long-only | Temporal Transformer | 3 | 0 | 0 |
| Long-only | Transformer | 4 | 0 | 0 |
| Selective L/S | Hybrid Transformer | 4 | 0 | 0 |
| Selective L/S | MLP ablation | 4 | 0 | 0 |
| Selective L/S | Temporal Transformer | 4 | 0 | 0 |
| Selective L/S | Transformer | 4 | 0 | 0 |

<!-- END TABLE:bootstrap_evidence -->

Only one seed-specific neural comparison has an interval entirely above zero (the long-only MLP, seed 2025), and one has an interval entirely below zero (the fixed-neutral hybrid, seed 2024). This does not support a claim that any architecture reliably dominates. Selective results repeated in the Direct Sharpe comparison reuse the same forecasting paths; they are not additional independent evidence.

The bootstrap does not fix every inference problem. The period contains the COVID market shock, the sample is short, block length is fixed, multiple architectures and portfolio rules have been examined, and no multiple-testing adjustment is applied. Seed-level intervals should therefore be treated as exploratory uncertainty diagnostics.

## 16. Interpretation and lessons

### 16.1 Why the first long/short results were disappointing

A fully invested equity portfolio can earn the market’s return even with weak stock-selection skill. A dollar-neutral stock book removes most of that source of return. To succeed, the forecast must distinguish long and short opportunities strongly enough to cover both trading and financing costs.

The fixed-neutral mandate imposed trades even when forecasts were weak in absolute terms. It also refreshed both sides frequently and did not penalize turnover inside the optimization. The combination of small residual-return signals, forced participation, and high turnover provides a coherent explanation for the weak outcomes. The experiment does not isolate the contribution of each component separately.

It would be inaccurate to attribute every loss solely to short selling, or to assume more frequent rebalancing would solve the problem. The implemented portfolios already rebalance weekly. A faster strategy would need forecasts, costs, and execution assumptions appropriate to that faster horizon.

### 16.2 What the selective experiment teaches

Allowing cash and unequal long/short exposure gave the optimizer a way to decline some weak signals. Adding costs to the objective reduced churn. This helped the cross-sectional Transformer, but not every predictor, showing that optimal portfolio rules depend on the distribution and calibration of the forecasts.

A cutoff can reduce participation; it cannot certify that the remaining positions are “well-founded.” Model uncertainty, false signals, and changes in the economic regime remain. Future work should calibrate uncertainty and validate thresholds on separate data rather than repeatedly retuning them on this test period.

### 16.3 Why direct optimization can still fail

Direct learning aligns the training objective more closely with the reported metric, but it also replaces many stock-level residual targets with a short sequence of noisy portfolio outcomes. An estimated Sharpe ratio can be improved in sample through unstable return or volatility patterns. The optimizer has no guarantee that those patterns persist.

The weak Direct Sharpe result is therefore an informative negative finding. It demonstrates that an end-to-end objective is not sufficient by itself; regularization, data quantity, parameterization, and a useful prior portfolio also matter.

### 16.4 Why the index anchor is economically different

The index core supplies diversified market exposure. The model only has to choose bounded deviations rather than construct the entire investment policy from scratch. The IVV-only fallback gives a meaningful reference policy, and missing local constituent histories do not remove those companies from the core.

This acts as a strong portfolio prior, but it does not prove that the improvement is caused by regularization alone. The experiment also changes net exposure, available opportunities, candidate membership, and fallback behavior. A matched experiment with the same net exposure but no index-weight input would be needed to isolate the value of that particular feature.

### 16.5 Claims supported and not supported

| Supported by the implemented evidence | Not established by this project |
|---|---|
| All three requested Transformer forms were implemented and evaluated | Transformers generally outperform traditional models in equity investing |
| The same forecasts produced materially different outcomes under different portfolio rules | The chosen cutoff or cost parameters are optimal |
| Direct Sharpe underperformed its low-exposure alternatives on average | Direct portfolio learning never works |
| The index overlay improved average CAGR and Sharpe slightly | Reliable future S&P 500 outperformance |
| Three of five index seeds beat IVV | Five independent historical successes |
| Exposure and accounting checks passed | A fully executable institutional trading strategy with realistic stock-loan access |
| Available historical IVV data were used without accepting wrong-date responses | Exact official historical index weights or verified publication timestamps |

## 17. Limitations and threats to validity

| Issue | Why it matters | Implemented mitigation | Remaining limitation |
|---|---|---|---|
| Supplied-universe survivorship | Missing former members can distort historical selection and returns | Historical 2002 screen; no future-completeness screen | The underlying stock file is not repaired into a survivorship-free dataset |
| Static metadata and ticker history | Sector assignments and names can change | Saved universe/configuration; limited explicit ticker mappings | No complete point-in-time corporate-action/security-master system |
| Short test period | Approximately two years may not represent future regimes | Weekly chronology and multiple seeds | Only 107 market outcomes, including an unusual COVID episode |
| Reused test period | Later design decisions can overfit observed test performance | Preserve all runs and report unsuccessful stages | New designs need an untouched evaluation period |
| Small effective training sample | Direct objectives use roughly 83 weekly outcomes per refit | Dropout, weight decay, early stopping, fallback policies | High model capacity relative to time-series information |
| Unequal architecture capacity | Hybrid and MLP differ substantially in size/history | Report parameter counts and inputs | Attention effects are not isolated by capacity-matched ablations |
| Different mandates | Market exposure dominates absolute-return comparisons | Compare each mandate with an appropriate baseline | Cross-stage performance changes cannot be assigned solely to the model |
| Forecast gates | Point predictions can be wrong or miscalibrated | Absolute and rank gates; cost-aware optimizer | No calibrated confidence interval or probability gate |
| Transaction costs | Actual spreads/impact vary by stock and market state | Explicit common turnover costs and borrow charges | Flat rates omit impact, liquidity constraints, and stock-loan availability |
| Cash/financing | Short collateral and cash may earn less than RF | Configurable cash-rate fraction | No complete margin, haircut, or funding-spread model |
| IVV proxy weights | ETF equity-sleeve weights differ from official index weights | Clear proxy label and source provenance | No exact official daily constituent-weight history |
| Holdings availability | Historical publication times are unknown | Five-business-day lag assumption, no future backfill, age limit | Lag is an assumption, not a verified publication timestamp |
| Missing snapshots | Training may have fewer active-overlay opportunities | Index-only behavior in unknown/stale periods; coverage logs | Early training-window coverage can be as low as 71.08% |
| Distribution reinvestment | Returns assume each dividend and spin-off value is reinvested on its ex-date | Same total-return construction for every stage, with a regression test | No dividend taxes or payment-date lag; depends on the supplied `dividends` column |
| Statistical inference | Many variants and a shared market path | Paired block bootstrap and all-seed reporting | Fixed block length, no multiple-testing correction, limited power |

These limitations should be part of the presentation, not relegated to a claim that the backtest is “bias-free.” The implemented chronology addresses several important leakage routes, while source-data limitations and research-level selection remain.

## 18. Validation and reproducibility

### 18.1 Functional validation

The implementation-stage suite completed **45 automated tests**. Coverage includes:

- Stock-order behavior and padding/masking.
- Temporal-history extraction and shared eligibility.
- Model-fitting independence from changes to future inputs/outcomes.
- Chronological train/validation separation.
- Portfolio feasibility, turnover, entries, and exits.
- Signed long/short P&L, borrow fees, and cash treatment.
- Differentiable-ledger agreement with the NumPy ledger.
- Nonzero finite gradients through portfolio accounting.
- Cash and index-only fallback selection.
- Historical-snapshot lag, no future backfill, and stale-data behavior.
- Rejection of wrong-date holdings responses.
- Synthetic walk-forward exports and checkpoint creation.
- Matched-date multi-seed summaries and paired bootstrap behavior.

Real-data two-seed smoke runs exercised learned allocations and fallback policies. These tests verify implementation behavior, not investment profitability.

The completed index outputs were also checked for 107 matched finite weekly returns per seed, net equals gross minus costs, net exposure of 100%, physical gross no more than 160%, stock adjustments no more than 2%, sector gross adjustments no more than 20%, and zero adjustment to ineligible stocks.

For this report, the asset builder audited all **150 strategy/seed result rows** across the five stages, verified matched dates and compounded equity, and generated **90 paired bootstrap intervals**. Repeated comparators across stages remain repeated observations of the same paths, not additional independent experiments.

### 18.2 Environment

Use the project’s Python 3.11 virtual environment, `.venv-transformer`. The saved forecasting configuration records Python 3.11.14 and PyTorch 2.2.2. The default system Python 3.13 lacks the required PyTorch setup on this machine.

PyTorch is loaded before other OpenMP users, and native thread pools are limited to avoid Intel macOS native-library conflicts. The runners configure these settings. Dependencies for a fresh environment are listed in [requirements-transformer.txt](requirements-transformer.txt).

### 18.3 Commands

Run the test suite:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-transformer/bin/python -m unittest discover -s tests -v
```

Train all five forecasting models across the five seeds:

```bash
.venv-transformer/bin/python scripts/run_notebook.py \
  --seeds 42 123 2024 3407 2025
```

Replay the fixed-neutral L/S experiment from archived forecasts:

```bash
.venv-transformer/bin/python scripts/run_notebook.py \
  --portfolio-mode long_short \
  --forecast-batch results/portfolio_suite/long_only/multiseed/full/20261221T094025_813462Z
```

Replay selective L/S:

```bash
.venv-transformer/bin/python scripts/run_notebook.py \
  --portfolio-mode selective_ls \
  --tail-fraction 0.20 --alpha-cutoff-bps 20 --net-exposure-cap 0.25 \
  --forecast-batch results/portfolio_suite/long_only/multiseed/full/20261221T094025_813462Z
```

Train Direct Sharpe while reusing comparison forecasts:

```bash
.venv-transformer/bin/python scripts/run_notebook.py \
  --portfolio-mode selective_ls --direct-portfolio \
  --forecast-batch results/portfolio_suite/long_only/multiseed/full/20261221T094025_813462Z
```

Download/rebuild the historical IVV data cache, if needed; requires network access:

```bash
.venv-transformer/bin/python scripts/download_index_data.py
```

Run the index-overlay experiment:

```bash
.venv-transformer/bin/python scripts/run_index_portfolio.py \
  --seeds 42 123 2024 3407 2025
```

Regenerate this report’s derived tables and PNG/SVG figures from the registered archives, without retraining:

```bash
.venv-transformer/bin/python scripts/build_report_assets.py
```

This last command refreshes marked table blocks in this report and writes data/figures into `report_assets/`. Narrative interpretation is not automatically rewritten. If changing the registered runs or research settings, update the narrative and conclusions as well.

## 19. Presentation storyboard and speaking notes

### 19.1 Suggested main deck

A 16-slide main deck can tell the full story while leaving detailed formulas and result tables in an appendix. Adapt the number of slides to the allotted time rather than copying every section verbatim.

| Slide | Suggested title | Main point | Evidence / visual | Speaking note or caution |
|---:|---|---|---|---|
| 1 | Can deep learning improve a systematic equity strategy? | Separate prediction quality from portfolio performance | Project title and one-sentence research question | Do not open with a claim of proven market-beating alpha |
| 2 | Five linked experiments | Show progression from forecasts to learned allocations | Pipeline diagram from Section 2 | Later stages are exploratory responses to earlier findings |
| 3 | Data and investable universe | Explain historical 100-stock selection and weekly horizon | Data table and formation/evaluation timeline | Fixed 2002 volume universe is not the contemporaneous top 100 |
| 4 | Predict a future outcome, not a trailing statistic | Explain the target correction | Residual-return equation | Future realized factors are labels, not features |
| 5 | What the networks observe | 21 engineered weekly features plus lag/mask rules | Feature groups and timeline | `ret_vol_corr` is return autocorrelation; all windows are weekly |
| 6 | Three Transformer architectures | Cross-stock, within-stock temporal, and hybrid attention | Architecture comparison table | Hybrid has more capacity; comparisons are not parameter-matched |
| 7 | Walk-forward training | Demonstrate chronological rigor | First-refit split dates; 83 train/20 validation | Five seeds share one market path |
| 8 | Long-only results | More architecture did not reliably improve outcomes | Stage 1 table | MLP leads model portfolios; market comparator is not IVV |
| 9 | Why fixed-neutral L/S struggled | Forced participation and costs can dominate weak signals | Stage 2 table and cost figures | Several models lose; not every model loses |
| 10 | Let the portfolio abstain | Selective gates and cost-aware construction help unevenly | `portfolio_progression.png` | Several rules change together; cutoff is not a confidence guarantee |
| 11 | Learn portfolio weights directly | Align the loss with net Sharpe | Direct-learning pipeline and Stage 4 table | Direct optimization did not solve generalization |
| 12 | Keep the index, learn the deviations | Explain the ETF core and zero-net stock overlay | \(w_{IVV}=1\), \(\sum\delta=0\), example under/overweights | The whole portfolio is net long, not market-neutral |
| 13 | Index-overlay results | Small average improvement over IVV | `index_equity_curves.png` and Stage 5 table | Most absolute return comes from the core |
| 14 | Does the improvement survive random seeds? | Three of five seeds outperform | `index_seed_returns.png` | Avoid selecting the best seed |
| 15 | How strong is the evidence? | All index bootstrap intervals include zero | `index_bootstrap.png` | Intervals refer to mean return differences, not CAGR |
| 16 | What we learned and what comes next | Portfolio design and costs matter; seek independent validation | Three conclusions plus limitations | End with a measured research conclusion |

### 19.2 Suggested appendix slides

- Exact feature definitions and architecture parameter counts.
- Full optimizer constraints and cost equations.
- Seed-by-seed Direct Sharpe and index-overlay tables.
- Gross/net comparison and cash/index fallback rates.
- IVV source validation, publication-lag assumption, and missing-snapshot handling.
- Full metric definitions and block-bootstrap method.
- Tests, reproducibility commands, and saved-run identifiers.
- Survivorship, test reuse, and proposed controlled ablations.

### 19.3 Presentation-ready wording

**Research question:** “We test whether Transformer-based residual-return forecasts and directly learned allocations improve a constrained systematic equity strategy after costs.”

**Forecasting result:** “The larger attention architectures did not consistently outperform simpler models. Portfolio construction changed the economic outcome of the same predictions.”

**Direct-learning result:** “Optimizing net Sharpe in training did not guarantee higher realized Sharpe; the low-net-exposure direct model underperformed on average.”

**Index result:** “An IVV core with bounded learned stock adjustments improved average CAGR from 16.04% to 16.38% and Sharpe from 0.671 to 0.694, but only three of five seeds beat IVV and all paired return-difference intervals included zero.”

**Overall conclusion:** “The project provides a validated research pipeline and evidence that exposure, costs, and portfolio priors strongly influence results. The final overlay is a candidate for further testing, not established market-beating alpha.”

### 19.4 Questions to prepare for

**Did you implement all three requested Transformer types?** Yes: cross-sectional, temporal, and hybrid, plus MLP and traditional ML controls.

**Did attention remove the need for feature engineering?** No. The project retained 21 engineered features. Attention mixes their learned representations; it did not replace the feature pipeline.

**Why not train on raw total returns from the beginning?** The original alpha task concerns returns unexplained by known FF5 exposures. Direct portfolio stages use total returns because the portfolio earns total P&L. These are different learning objectives.

**Why not increase rebalance frequency?** Weekly predictions were matched to weekly holding periods. Faster trading would require a separate horizon, execution model, and cost study; it was not evaluated here.

**Why did a positive-return strategy have negative Sharpe?** Sharpe measures mean return above RF, not whether the portfolio’s absolute return is positive.

**Are the S&P weights exact?** No. They are historical IVV equity-sleeve proxy weights. Actual core P&L comes from IVV adjusted prices. Publication timing is modeled with a disclosed lag assumption.

**Are you shorting stock while also owning it through IVV?** Yes, potentially. The physical short creates an underweight or a net look-through short, and borrow fees are charged on the physical short position.

**Why is the final strategy’s return much higher than Direct Sharpe’s?** The final design keeps 100% net equity exposure. Most of the difference comes from a different investment mandate, not demonstrated incremental predictive skill.

**Does a positive validation result prove the model works?** No. Validation selects a policy based on historical data; the realized next-period return can still be worse. The project’s direct-learning results demonstrate this gap.

**What is the most important next test?** Freeze the design and evaluate on a genuinely untouched period with improved point-in-time data and explicit cost/financing sensitivity checks.

## 20. Follow-up experiments

These are proposed research steps, not completed results.

1. **Untouched evaluation period.** Lock the model, gates, constraints, and metric choices before seeing a new period. Preserve a distinct final test set after validation-based development.
2. **Matched portfolio ablations.** Change only one element at a time: neutrality, gross target, signal cutoff, turnover penalty, index-weight input, or fallback. This would identify which component contributes to improvement.
3. **Capacity/history-matched controls.** Compare the temporal Transformer with a sequence MLP of similar capacity, and compare hybrid versus single-axis attention at matched parameter budgets.
4. **Regularized direct policies.** Test smaller networks and stronger restrictions on adjustment size. Compare the nonlinear network with linear or shallow direct-allocation policies.
5. **Turnover stability.** Evaluate hysteresis bands and smoother allocation changes on validation data. Compare different rebalance intervals while keeping the prediction and holding horizon consistent.
6. **Cost and funding scenarios.** Predefine a grid of trading costs, borrow fees, cash rebates, and liquidity constraints. Report where the edge disappears rather than selecting the most favorable cost setting.
7. **Better historical data.** Obtain complete point-in-time constituents, publication dates, sector histories, identifiers, and delisting returns. For index weights, distinguish exact official data from ETF proxies.
8. **Risk attribution.** Estimate realized market/factor exposures, tracking error, and active-return contribution. This could separate added beta from stock-specific effects without presuming that net-dollar neutrality equals beta neutrality.
9. **Robust inference.** Assess several defensible bootstrap block lengths, regime subperiods, and multiple-comparison effects. Report these as sensitivity analyses, not independent confirmations.
10. **Explicit objective comparison.** If desired in a future study, compare Sharpe relative to cash with information ratio relative to IVV under otherwise identical conditions. The completed index experiment optimizes Sharpe, not information ratio.

## 21. Appendices: run registry, files, and terminology

### 21.1 Canonical completed runs

| Stage | Archived run used in this report | Role |
|---|---|---|
| Long-only suite | `results/portfolio_suite/long_only/multiseed/full/20261221T094025_813462Z` | Five-model forecast source and long-only results |
| Fixed-neutral L/S | `results/portfolio_suite/long_short/multiseed/full/20261221T114845_579590Z` | Same forecasts, fixed gross and sector-dollar neutrality |
| Selective L/S | `results/portfolio_suite/selective_ls/multiseed/full/20261221T115527_674438Z` | Same forecasts, cutoffs and variable exposure |
| Direct Sharpe comparison | `results/direct_portfolio_suite/selective_ls/multiseed/full/20261221T115728_648077Z` | Newly trained direct model plus replayed selective comparators |
| Index overlay, canonical | `results/index_portfolio_suite/full/20261221T094029_854745Z` | Latest completed five-seed index experiment |
| Pre-correction runs | `20261219T152210`, `20261220T054032`, `20261220T093113`, `20261220T095036`, `20261221T023204` | Retained locally; used price-only stock returns and are not reported |

Other single-seed and smoke outputs are retained in the workspace but are not mixed into these five-seed performance tables.

### 21.2 Code map

| File | Responsibility |
|---|---|
| [systematic_equity_strategy_alpha.ipynb](systematic_equity_strategy_alpha.ipynb) | Data preparation, feature construction, corrected residual target, experiment integration, reporting |
| [systematic_equity_strategy_original.ipynb](systematic_equity_strategy_original.ipynb) | Preserved original notebook |
| [transformer_alpha.py](transformer_alpha.py) | Neural and baseline forecasters, chronological splits, portfolio optimizers, accounting, bootstrap |
| [direct_portfolio.py](direct_portfolio.py) | Differentiable portfolio path, direct net-Sharpe training, cash fallback, walk-forward weights |
| [index_portfolio.py](index_portfolio.py) | Historical anchor alignment, zero-net overlay constraints, index fallback, IVV-core simulation |
| [scripts/run_notebook.py](scripts/run_notebook.py) | Multi-seed notebook execution and forecast replay |
| [scripts/run_index_portfolio.py](scripts/run_index_portfolio.py) | Standalone index-overlay multi-seed run and IVV comparison |
| [scripts/download_index_data.py](scripts/download_index_data.py) | Historical holdings and adjusted-price download, validation, provenance |
| [scripts/seed_summary.py](scripts/seed_summary.py) | Seed metrics and matched-baseline comparisons |
| [scripts/build_report_assets.py](scripts/build_report_assets.py) | Regenerate consistent report metrics, tables, paired intervals, and charts |
| `tests/` | Functional, chronology, accounting, and constraint tests |

### 21.3 Presentation assets and audit files

| Asset | Use |
|---|---|
| [portfolio_progression.png](report_assets/portfolio_progression.png) / [SVG](report_assets/portfolio_progression.svg) | Compare the same forecasting models across three portfolio mandates |
| [index_equity_curves.png](report_assets/index_equity_curves.png) / [SVG](report_assets/index_equity_curves.svg) | Show all index-overlay seed paths, descriptive mean NAV, and IVV |
| [index_seed_returns.png](report_assets/index_seed_returns.png) / [SVG](report_assets/index_seed_returns.svg) | Show three-of-five seed outperformance |
| [index_bootstrap.png](report_assets/index_bootstrap.png) / [SVG](report_assets/index_bootstrap.svg) | Show uncertainty in incremental returns |
| [all_metrics_by_seed.csv](report_assets/all_metrics_by_seed.csv) | All 150 audited strategy/seed rows, including secondary assignment metrics |
| [mean_metrics.csv](report_assets/mean_metrics.csv) | Stage/model averages used in tables |
| [paired_bootstrap.csv](report_assets/paired_bootstrap.csv) | All 90 paired intervals and point estimates |
| [metric_version_audit.csv](report_assets/metric_version_audit.csv) | Saved versus harmonized metric definitions |
| [source_manifest.json](report_assets/source_manifest.json) | Canonical run paths, input-file hashes, and metric-function fingerprint |
| [tables.json](report_assets/tables.json) | Generated Markdown table blocks |

SVG files are suitable for resizing in slides; PNG files are convenient for direct insertion. The figures retain caveats in captions because they affect interpretation.

### 21.4 Glossary

| Term | Meaning in this project |
|---|---|
| Residual alpha target | Next-week stock excess return minus return attributed to historically estimated FF5 exposures |
| Cross-sectional attention | Attention across stock representations on the same date |
| Temporal attention | Attention across observed historical feature snapshots for one stock |
| Hybrid attention | Temporal encoding followed by cross-stock encoding |
| MLP ablation | Shared stock-level network with the attention encoder removed |
| Walk-forward evaluation | Repeated historical fitting followed by trading later weeks |
| Purge | Excluding a boundary decision date to conservatively separate label horizons |
| Gross exposure | Sum of absolute signed position weights |
| Net exposure | Sum of signed position weights |
| Dollar neutrality | Zero net dollar exposure; not necessarily zero beta |
| Overlay | Additional signed stock trades alongside the index ETF holding |
| Underweight | Lower exposure than the reference index weight; not necessarily net short |
| Cash fallback | No stock positions, with cash earning the modeled RF fraction |
| Index-only fallback | Hold IVV without the stock overlay |
| Rank IC | Spearman correlation between alpha forecasts and realized residual-return outcomes |
| Seed dispersion | Variability caused by training randomness on the same historical market path |
| Gross return in these exports | Realized path before explicit trading and borrow fees; not a separately retrained frictionless strategy |

**Final research position:** the implementation satisfies the requested Transformer-model extension and adds two direct-allocation experiments. The results provide useful positive and negative evidence about portfolio design. The final index overlay is reproducible and modestly favorable on average, but its incremental investment edge remains statistically and economically uncertain on the available history.
