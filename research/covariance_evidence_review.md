# Does deep learning improve this equity strategy?

**Historical review** — The alpha discrepancy identified here has been corrected and the portfolio comparisons rerun. Use [the updated results](covariance_rotation.md) for trading conclusions and the broader neural tests. The old prices and trading figures in this review document the original investigation only.

**Evidence review before the assignment evaluation** · [Experiment ledger](covariance_methodology.md) · [Neural adequacy audit](neural_adequacy_audit.md) · [Corrected trials](covariance_trials.md)

## Executive judgment

We trained neural risk models that beat simple correlation estimates. Once we supplied strong conventional estimates and compared corrections using the same information, the incremental neural benefit was small. The residual VAE and linear correction produced economically equivalent returns and volatility within the study's chosen margins. They also held almost the same stocks at almost the same weights. This is a useful negative result about **what the tested correction changed in this strategy**. It leaves open whether a model that learns different exposures, rotates residual directions or forecasts expected returns could add value.

The most favorable trading result deserves space in the presentation. The original three-seed factor VAE earned about 70 basis points more per year than the sector-adjusted multiscale model, with a pointwise 95% interval above zero. Against its matched deterministic network the gain shrank to 8 bp and against raw 52-week Ledoit–Wolf the estimate was negative. Repeated comparisons, a shared sample and uncertain attribution prevent a general claim of neural superiority.

There are two priorities before the final evaluation. Resolve the inconsistent treatment of distributions in the common alpha input, and freeze the exact comparisons to avoid selecting a benchmark after seeing the answer. The review used development artifacts only. The assignment window was not evaluated.

## 1. Three different questions

| Question | Fair comparison | Evidence and limits |
|---|---|---|
| Does the entire enhanced strategy improve on a practical baseline? | Same alpha and portfolio rules, substituting neural covariance for raw LW52. Also show the designated course baseline separately. | Original factor VAE minus raw LW52 was −54 bp annually [−183, +81]. Uncertain. Several pipeline choices differ from the starter. |
| Does a neural network improve an already strong forecast? | Same starting covariance, inputs and allowable output, neural versus linear change. Include leaving the matrix alone. | Residual VAE minus linear was −0.72 bp annually [−4.49, +2.92]. Leaving the matrix alone had the best point estimate of QLIKE. |
| Does variational training itself add value? | Compare VAE with a deterministic network of the same shape and schedule, plus separately tuned deterministic and noise controls. | No consistent advantage. The ranking changes with the schedule. A tiny gain over an AE does not identify the contribution of the KL penalty. |

Intervals are paired 95% development intervals unless marked otherwise. One basis point is 0.01 percentage points. Annual net return here is 52 times mean weekly net return. CAGR is reported separately in the performance file. A negative score difference favors the candidate when reporting loss, while a positive **gain** means reference loss minus candidate loss.

## 2. Data, timing and what we can claim

- **Data.** Course prices, distributions, volume and sector metadata with daily Fama–French five factors. Signal weeks begin with trailing information. The initial panel uses pre-2000 history where available to seed windows. The matched panel has 930 weekly observations from January 2001 through October 26, 2018. It contains 222 distinct names, including 155 in the later period. Each matrix has 100 names. Membership changes.
- **Universe.** Rank average dollar volume over the prior 52 completed weeks with 80% trading-day coverage. Require 104 complete weekly histories and, for the matched study, residual eligibility. This is a liquidity implementation of the course top-100 requirement. It differs from a fixed 2015 share-volume list and from ranking by market cap. The portfolio intersection averaged 98.14 names.
- **Price audit.** The risk pipeline reinvested recorded distributions in split-adjusted units, checked extreme events and applied targeted QCOM and Ford corrections after external price checks. The audit was deliberately bounded. The supplied ticker list and static sectors do not establish point-in-time membership or classifications.
- **Validation.** Earlier years were used for selection, including crisis and quieter blocks. For final tuning, 2008, 2011 and 2012 screened candidates and 2006–2012 confirmed finalists. Annual refits use completed labels at the first signal. The later 304 holding weeks run from January 4, 2013 to October 26, 2018. Earlier backfills are retrospective. The 304 weeks are walk-forward forecasts but researchers inspected them repeatedly. They are development evidence.
- **Timing assumptions.** Current close and contemporaneous weekly factors are assumed known at the signal cut. That is an idealized close-to-close experiment. Before describing it as executable, verify release times, revisions and the first tradable price. A realistic lag must shift the affected inputs and execution consistently.
- **Exclusions.** We excluded the obsolete alpha notebook benchmarks and the first residual correction run with faulty normalization. The invalid run and the reason for exclusion remain documented. The held-out results have not been used in this review. Previously saved course or partner results should be disclosed separately if anyone consulted them.

### New reviewer check A — return conventions

The [updated alpha pipeline](../backtest.py) uses weekly changes in the supplied adjusted close, with limited filling. The [risk pipeline](scripts/covariance_study.py) explicitly reinvests distributions. I compared the same eligible stock-weeks. Of 29,835 observations, 1,851 differed by over 1 bp, with an average signed difference of +4.55 bp per week across all observations. Seven gaps exceeded eight percentage points. These are differences between project series, not independently validated corporate-action values.

| Holding week | Stock | Alpha input return | Risk and P&L return |
|---|---|---:|---:|
| Jan 4, 2013 | ABT | −48.67% | +6.83% |
| Jul 24, 2015 | EBAY | −57.41% | −0.19% |
| Nov 6, 2015 | HPQ | −48.03% | +14.43% |

This matters for technical features, estimated exposures, target labels, cross-sectional scaling and the conversion from scores to returns. A limited sensitivity adding the return difference to the label while holding scores and betas fixed moved the estimated weekly slope from 3.14 to 2.70 bp and mean rank IC from 0.0054 to 0.0047. It did not retrain the signal. The same alpha was applied to every covariance method, so the matched comparison remains interpretable conditional on that signal. The effect of full retraining is unknown.

**Recommended resolution.** Check the seven large gaps against distribution and split records. Decide which return convention represents investor wealth. Preserve the original alpha as a replication path. If total returns are appropriate, regenerate development features, FF5 exposures, labels, scores and the historical score conversion together, in a distinct cache. Repeat only the frozen main comparisons and report both. Avoid selecting the convention by backtest performance.

## 3. Measurement

| Measure | What it answers | Main caveat |
|---|---|---|
| Per-stock QLIKE | Log determinant plus next-week squared Mahalanobis distance, divided by names. Lower is better. | Strongly penalizes underestimated risk in low-variance directions. A gain has no mechanical translation to bp. |
| Off-diagonal MSE | Average squared error versus next-week standardized return products. | Products are noisy realized second moments. One week cannot identify the true 100-by-100 covariance. The 4,950 unique pairs share stocks and shocks. |
| Standardized RMS | RMS of returns divided by forecast risk, aggregated across matrix directions or on a chosen portfolio. Target one. | A value near one can hide offsetting errors. Portfolio RMS of weekly ratios differs from a ratio of pooled volatilities. |
| Common-basis calibration | Forecast RMS divided by realized RMS along the same LW104 eigenvectors for all candidates. Below one means underprediction. | This basis stresses LW104 specifically. Matrix conditioning and top-five concentration diagnose stability, not forecast accuracy by themselves. |
| Hedge error and strategy P&L | Risk remaining after hedging and the actual net value of the chosen allocations. | Unconstrained hedge utility assumes equal expected returns. It differs from realized portfolio return after drift and fees. |

We used realized products and QLIKE rather than attempting to invert a singular one-week realized matrix. The early four-week check averaged four weekly scores for each frozen forecast on 76 nonoverlapping blocks. That is a persistence test, not a four-week cumulative-return covariance forecast. We generally assume zero conditional mean for risk scoring, so the target is technically a second moment.

## 4. Experiment ledger

### A. Learning dependence from stock histories

1. **Simple controls.** Compared identity, one common correlation, Ledoit–Wolf and OAS at 52 and 104 weeks on standardized returns. Also estimated raw LW52 in the trading study. Standardized LW52 reuses common marginal volatilities. Raw LW52 shrinks the covariance directly. They are different estimators.
2. **Shared and pairwise networks.** A shared encoder processes each stock's history. The pairwise version adds a correlation-weighted summary of other stock encodings. A pooled latent state enters a low-rank, positive-definite decoder. Both accommodate changes in names. The pairwise model does not learn a free parameter per stock pair. Deterministic counterparts remove variational sampling.
3. **Search and ablations.** Separate total-return and FF5-residual searches each screened 12 shared and 12 pairwise configurations in 2010. Two finalists per family advanced to three years and two seeds. Width, latent dimension, rank, training window, depth, KL weight, batch and optimization parameters varied. Annual replay used seed 42. We repeated the objective comparison on matched data. The original screen was relatively small and tuned for reconstruction.
4. **Initial result.** On the original total panel, the pairwise VAE gained 0.43517 QLIKE over LW104. Constant correlation captured about 95% of that gain. The pairwise model's remaining gain was 0.02110 [0.01326, 0.02853], while its pair MSE worsened by 0.00961 versus LW104. The shared VAE improved pair MSE by 0.00522 with uncertainty spanning zero. The model ranking depends on the objective.
5. **Is the latent state useful?** We froze the market state at the training mean, set it to zero, averaged 16 posterior draws, varied the KL multiplier by four orders of magnitude and compared deterministic encoders. Later-period pairwise and shared off-diagonal RMS changes on freezing were only 0.00027 and 0.00142. A nonzero KL did not imply a useful market state. Freezing hurt in 2008 for both stochastic and deterministic networks. One crisis cannot identify a general regime effect.
6. **FF5 residual correlations.** Subtract RF and predicted factor contributions using trailing exposures, retaining the intercept in the residual. Mean signed LW104 correlation was about −0.0012 while mean absolute correlation was 0.0387. LW104 gained 0.05130 QLIKE and 0.002525 pair MSE over identity. Pairwise VAE captured about 80% and 77% respectively. Its pair MSE was worse than LW104 by 0.000581 [0.000147, 0.001043]. Residual dependence deserves modeling. This early FF5 residual task is distinct from the final correction of the market-residual block.

### B. Stronger conventional comparisons and neural targets

We matched the total-return panel to residual-eligible stocks. FF5 combined historical systematic risk with full residual covariance. Long extended beta and residual histories. Cross added a regularized historical factor–residual cross term. FactorScale reduced systematic covariance to 60% before normalization. Fixed shrinkage placed 50% on identity. Multiscale blended 25% of a 60-trading-day update into FactorScale. It gained 0.01383 QLIKE and 0.00560 pair MSE. Sector-adjusted multiscale subsequently corrected stock market betas while retaining residual dependence.

| Matched model or objective | QLIKE | Pair MSE | Four-week check |
|---|---:|---:|---:|
| Identity correlation | −5.87437 | 1.94333 | −5.86653 |
| Constant correlation | −6.18606 | 1.85308 | −6.18358 |
| LW104 | −5.77170 | 1.84663 | −5.75488 |
| OAS104 | −5.57539 | 1.84622 | −5.55776 |
| FF5 | −6.24830 | 1.84777 | −6.23995 |
| Cross | −6.22463 | 1.85099 | −6.21536 |
| Long | −6.27269 | 1.84343 | −6.26726 |
| Fixed shrinkage | −6.29458 | 1.86379 | −6.28873 |
| FactorScale | −6.30697 | 1.85078 | −6.30260 |
| Shared VAE reconstruction | −6.18754 | **1.84074** | −6.18302 |
| Pairwise VAE reconstruction | −6.18032 | 1.84224 | −6.17572 |
| Learned spectral adjustment | −6.28560 | 1.84607 | −6.27831 |
| Original direct factor AE | −6.29716 | 1.85496 | −6.29140 |
| Original direct factor VAE | −6.30371 | 1.85553 | −6.29921 |

The table uses original matched seed 42. Direct training targets next-week QLIKE. Hybrid adds five times current LW104 reconstruction MSE. Reconstruction alone approximates a conventional estimator. Direct training did poorly in the stock networks but better in factor space. The spectral network adjusted historical eigenvalues. A real counterexample to a blanket negative conclusion is the shared reconstruction model's low pair MSE. Its weaker QLIKE illustrates why the primary metric must be specified. In this review its paired MSE gain versus the final sector-adjusted model was 0.00196 [−0.01380, 0.02129]. Its QLIKE gain was −0.13861 [−0.17207, −0.10878]. These are post hoc, 12-week block checks.

### C. How much opportunity remained?

We compared the same historical update against two deliberately infeasible future-data estimates over 291 common weeks. Using future data overlapping the scored week improved QLIKE by 0.1673. Starting after the scored week cut that to 0.0166 [0.0098, 0.0236]. The delayed residual-only update gained 0.0163 and the factor-only update lost 0.0140. The overlap result partly reflects knowledge of realized shocks. The delayed result is evidence of persistence under that construction. Neither measures an attainable upper bound or proves predictability from today's information.

Economic probes included individual hedges, basket hedges, minimum variance with varying gross exposure and common hypothetical signals covering random, neutral, sector, factor, sparse and persistent portfolios. Delayed combined information was worth about 22 bp of annualized gross risk benefit in the full hedge probe but about 2 bp in the long-only book at risk aversion five. These are modeled utility gains, not strategy returns. A rolling 52-week QLIKE-based blend gave the original factor VAE about 5% average weight and a gain of −0.00044 [−0.00123, 0.00007]. A fixed 25% blend lost 0.00120. Only 26 high-volatility observations were available on common oracle dates.

Ridge predicted some aggregate risk error, with out-of-sample R² of 0.1415 relative to the expanding mean. For mean pair error the estimate was 0.0408 with an interval spanning zero. A shared variance multiplier improved QLIKE by 0.02290 for ridge and 0.02285 for a three-seed neural network. The earlier validation winner, a regression on 1-, 4- and 13-week lag averages, gained 0.01999. GARCH gained 0.01619. A common positive scale leaves maximum-Sharpe weights unchanged. It can matter for risk limits or sizing.

### D. Trading, alpha and constraints

- **Costs.** A one-week variance penalty against 10 bp per dollar traded nearly stopped discretionary trading. In the long-only uncapped diagnostic it exceeded forced turnover by over 1 bp in only 3 of 303 subsequent weeks. We tested smoothing, 1/4/13/26-week persistence assumptions and a minimum-trading control. Under the original caps, respective annualized risk benefits after fees were 20/25/20/18 bp versus unpenalized optimization under equal expected returns. Four weeks refers to assumed risk savings, with weekly rebalancing throughout.
- **Updated alpha.** Elastic Net with time-ordered validation, Random Forest and XGBoost used 21 features, 104 weeks of completed labels and a one-week forward FF5 residual target. The 912 underlying fits produced cached weekly scores. Mean rank IC was 0.0054 [−0.0081, 0.0195]. One standard deviation of score predicted 3.14 bp [−2.74, 9.21] versus a fixed 25 bp assumption. This challenges the conversion to expected returns and leaves underlying alpha skill uncertain. See the return audit above.
- **Signal sensitivity.** Compared zero alpha, fixed 25 bp and the signed expanding historical slope after a 52-week zero-alpha warm-up. The live slope averaged 2.04 bp, negative on 58 of 252 weeks. With multiscale, maximum-Sharpe net returns were 13.42%, 12.74%, 13.22% and weekly turnover 7.77%, 49.99%, 15.75%, respectively. With the four-week penalty, net returns were 14.03%, 14.23%, 13.56%. Neither signal reliably beat zero. Zero alpha retains the common positive market premium and yields minimum variance in this sample.
- **Constraints.** Nine covariance models × three alpha paths × five cap settings produced 135 correlated backtests. Removing only the sector cap changed calibrated net returns by less than 4 bp. Relaxing the 2% stock cap mattered much more. For sector-adjusted multiscale, the median effective stock count went from 53 to 26 to 14 under original, 5% and fully uncapped long-only settings. Volatility went from 10.85% to 10.33% to 10.22%. Net returns fell from 12.98% to 11.54% to 10.32%. Removing both caps changed the original VAE–AE return gap by +4 bp [−53, 59] with calibrated alpha and +51 bp [2, 100] with fixed alpha. The fixed-alpha exception is exploratory. Zero correlation led net return without caps, but understated risk severely and traded much less. A high realized return is insufficient evidence of good covariance estimation.

### E. Why matrix scores and optimized risk diverged

1. Multiscale's standardized matrix RMS was 1.033, yet the calibrated maximum-Sharpe book scored 1.406 [1.150, 1.698]. Market variance, unexpected cross-movement with the forecast-orthogonal remainder and remainder variance accounted for roughly 51%, 41% and 7% of the **standardized variance error**. These are forecast decompositions conditional on a tracker correlated 0.990 with the market. They do not identify causality.
2. With the same alpha and caps, identity-based allocation evaluated under multiscale scored 1.240. Within-sector weight shuffles scored 1.265. Optimizing raised relative forecast error while realizing roughly 89% of expected absolute variance savings against the identity allocation. The difference between actual and predicted savings included zero.
3. With weights held fixed over the 252 post-warm-up weeks, uncorrected annual RMS risk was forecast at 8.06% versus 11.12% realized. Market-only scaling reached 9.41%, historical portfolio calibration 10.69%, joint calibration 10.66% and dynamic plus portfolio calibration 10.82%. Direct calibration gained 0.327 in portfolio QLIKE [0.003, 0.795]. Excluding the five largest moves from scoring reduced the gain to 0.126. This is a portfolio scalar, not a demonstration of improved stock selection.
4. Shrinking individual betas toward one, adding sector shrinkage and using richer ridge features reduced stock hedge MSE by 0.47%, 0.54% and 0.64%. The ridge reduction was less than 1 bp in weekly hedge RMS. Within-sector cross-week beta error co-movement was stronger at 13 weeks and shrank about 56% after correction. Four-week evidence was inconclusive. These are noisy cross-products, not observations of latent beta covariance.
5. Replacing the implied market component while retaining residual covariance improved QLIKE by 0.00536 [0.00225, 0.00922] for sector shrinkage. Portfolio standardized risk fell to 1.307, but turnover rose from 15.75% to 19.98% and net return changed by −24 bp [−76, 28]. This became the stronger forecasting reference even though LW52 had higher realized trading returns.

## 5. Were the neural models given a fair chance?

The [adequacy audit](neural_adequacy_audit.md) checked 234 annual archives across 18 architecture/objective combinations and reproduced 18 early factor fits. Going from 12 to 48 epochs reversed the average validation ranking. Improvements varied by year. Averaging the original three factor forecasts gained 0.00444 QLIKE over the AE, narrowly positive with 12-week blocks, but the interval crossed zero with 26-week blocks. Multiscale beat the ensemble in every later year.

**Experiment 1.** Retuned direct factor models independently. The VAE selected width 16, latent size 4 and 12 full-batch epochs. The AE selected width 64, latent size 8 and 24 epochs. The original training used minibatches. Zero output initialization and optimization changed too. Constant and linear triangular transforms controlled for a static or simple adjustment. The tuned AE beat the VAE by 0.00918 QLIKE [0.00224, 0.01656]. Holding VAE settings fixed, the deterministic version still beat it by 0.00248. Posterior averaging gained 0.00258 over the VAE mean. Freezing the state, dropping KL and replacing learned noise with fixed noise each slightly improved the score. These tests offer little support for useful dynamic variational information in the tested regime.

**Experiment 2.** Each method started from sector-adjusted multiscale. Linear, deterministic and variational models shared features and a bounded change to the four largest and two smallest positive eigenvalues of the market-residual block. They kept the full remaining residual structure. They could not choose arbitrary new directions. Early selection favored the VAE and linear control. A nonlinear synthetic signal produced gains around 0.097 for both networks versus 0.025 linear. There was no positive gain distinguishable from zero under the null. A single strong planted pattern establishes basic detection capability only.

The first implementation inadvertently forced unit diagonal in standardized units. That changed the starting covariance even at zero output. The initial run was excluded. The corrected run restored the starting variances, reproduced all 930 starting matrices exactly at zero and passed dense score and gradient checks. A full fresh search retained the same primary comparison. This correction matters when interpreting the early result.

| Final model | QLIKE ↓ | Pair MSE ↓ | Matrix RMS | Low 25 | Middle 74 | Top |
|---|---:|---:|---:|---:|---:|---:|
| Zero correlation | −5.87437 | 1.94333 | 1.060 | 1.377 | 1.065 | 0.172 |
| Constant correlation | −6.18606 | 1.85308 | 1.048 | 1.179 | 0.919 | 0.886 |
| Learned constant factor adjustment | −6.30373 | 1.85066 | 1.051 | 0.904 | 0.991 | 0.862 |
| Linear factor adjustment | −6.28887 | 1.84429 | 1.100 | 0.859 | 0.962 | 0.940 |
| Tuned factor AE | −6.30537 | 1.85113 | 1.045 | 0.910 | 0.994 | 0.853 |
| Tuned factor VAE | −6.29618 | 1.84642 | 1.079 | 0.877 | 0.974 | 0.909 |
| Unchanged sector-adjusted multiscale | **−6.326156** | 1.842708 | 1.031 | 0.916 | 1.000 | 0.843 |
| Residual linear | −6.325661 | 1.842626 | 1.029 | 0.920 | 0.999 | 0.843 |
| Residual AE | −6.325833 | 1.842777 | 1.030 | 0.917 | 1.000 | 0.842 |
| Residual VAE | −6.326044 | 1.842720 | 1.030 | 0.918 | 1.000 | 0.843 |

The last three columns are common-basis forecast/realized RMS. Residual VAE QLIKE gains were +0.000383 [−0.000184, +0.000865] against linear, +0.000211 [−0.000016, +0.000440] against AE and −0.000112 [−0.000384, +0.000159] against unchanged. The primary QLIKE test had Holm-adjusted p = 0.277. Hedge MSE improved by 0.024% [0.004%, 0.047%] versus unchanged, but RMS moved only from 280.619 to 280.585 bp. Linear reached 280.582 bp. This is the clearest example of a statistically detectable improvement that is difficult to monetize.

## 6. Experiment 3 — what actually changed in the strategy?

All rows use the same calibrated updated alpha on the same 304 development weeks. The original networks average three seeds and the tuned networks average five, at the matrix level before optimization. The risk column measures realized versus predicted portfolio risk. A value above one means risk was understated. This is distinct from matrix-wide calibration.

| Model | Annual net | Annual vol | Sharpe | Weekly turnover | Risk |
|---|---:|---:|---:|---:|---:|
| Zero correlation | 13.610% | 11.433% | 1.154 | 7.02% | 5.726 |
| Constant correlation | 13.658% | 11.066% | 1.196 | 12.67% | 1.282 |
| Raw LW52 | 14.221% | 10.827% | 1.275 | 16.31% | 1.514 |
| Multiscale | 13.220% | 10.812% | 1.184 | 15.75% | 1.406 |
| Sector-adjusted multiscale | 12.982% | 10.851% | 1.158 | 19.98% | 1.307 |
| Original factor AE | 13.599% | 10.827% | 1.217 | 15.51% | 1.475 |
| Original factor VAE | 13.680% | 10.829% | 1.225 | 15.51% | 1.482 |
| Tuned factor AE | 13.639% | 10.838% | 1.220 | 15.52% | 1.443 |
| Tuned factor VAE | 13.582% | 10.824% | 1.216 | 15.59% | 1.334 |
| Residual linear | 13.002% | 10.845% | 1.160 | 19.96% | 1.305 |
| Residual AE | 12.990% | 10.848% | 1.159 | 20.04% | 1.307 |
| Residual VAE | 12.995% | 10.849% | 1.159 | 19.99% | 1.307 |

**Primary comparison.** Residual VAE minus linear earned −0.72 bp annually [−4.49, +2.92], Holm-adjusted p = 0.682. The 90% interval [−3.75, +2.24] lies inside the chosen ±25 bp equivalence margin. Annual volatility rose 0.37 bp with 90% interval [+0.01, +0.75], inside ±10 bp. At 12-week blocks even ±4 bp return and ±1 bp volatility would pass. Both original margins passed at 8, 12 and 26 weeks. This is evidence about economic size beyond failure to reject a zero effect.

Dropping each calendar year in turn gave annual net differences from −1.21 to +0.12 bp. Excluding the first 52 weeks of alpha calibration gave −0.93 [−4.39, +2.48] at 90%. Zero alpha gave +0.10 [−3.49, +3.88] at 90%. Versus leaving the covariance unchanged the VAE gained 1.27 bp [−1.63, +4.69]. Versus the residual AE it gained 0.53 bp [−1.66, +2.85].

**Strongest favorable result.** The original factor VAE gained 69.79 bp [3.18, 138.72] over sector-adjusted multiscale. Gross gains accounted for 46.50 bp and lower fees for 23.29 bp. Excluding warm-up gave a 90% interval of [−1.56, +121.94]. Against its own AE the gain was 8.09 bp [−15.22, +31.01]. Against raw LW52 the gap was −54.05 bp [−182.67, +81.32]. The tuned VAE trailed its tuned AE by 5.70 bp [−28.17, +16.83]. That pair passed return equivalence at 12-week blocks but failed at eight. Both the favorable comparison and the apparent LW52 win are secondary results from the same dates. Neither establishes which model will earn more.

### New reviewer check B — did the models make different decisions?

I reconstructed the calibrated portfolios for eight forecasts and checked their weekly gross returns against the saved paths. Active share is half the sum of absolute differences in weights, averaged across weeks. Tracking error is the annualized standard deviation of weekly net-return differences. The matrix distance is the average weekly Frobenius norm of the standardized matrix change divided by √9,900. The calculation includes the diagonal.

| VAE vs comparator | Matrix distance | Mean active share | 95th percentile share | Tracking error | Gross return correlation |
|---|---:|---:|---:|---:|---:|
| Residual vs linear | 0.00191 | 0.310% | 0.806% | 4.65 bp | 0.999991 |
| Residual vs unchanged | 0.00121 | 0.195% | 0.562% | 4.28 bp | 0.999992 |
| Residual vs AE | 0.00141 | 0.220% | 0.499% | 3.20 bp | 0.999996 |
| Original factor vs sector-adjusted | 0.04855 | 7.466% | 11.116% | 81.84 bp | 0.997164 |
| Original factor vs AE | 0.02395 | 1.950% | 3.329% | 29.48 bp | 0.999632 |
| Tuned factor vs AE | 0.03528 | 2.234% | 3.592% | 32.04 bp | 0.999568 |

The residual VAE already makes a very small change before the optimizer sees it. The constraints alone cannot explain the small effect. Close portfolio agreement explains the tight paired interval despite noisy individual returns. It also limits inference about networks capable of much larger changes. The original factor comparison has roughly 18 times the tracking error of the primary comparison.

## 7. What would a skeptical reviewer challenge?

| Objection | What the evidence supports and what to do |
|---|---|
| Was the test set used for selection? | The assignment window remains reserved. The later development years influenced the research path repeatedly, including the normalization restart. The selection screen overlaps the confirmation years. Describe this as exploratory walk-forward evidence. Preserve both the exclusion and the reason for it. |
| Are the p-values credible after so many comparisons? | Holm covers the two declared primary endpoints only. Earlier designs, horizons, metrics, secondary comparisons and this review remain exploratory. The block bootstrap resamples paired dates conditional on fitted forecasts. It omits refitting and model selection uncertainty. Five seeds are not five market histories. With 304 weeks there are only about 25 nonoverlapping 12-week stretches. |
| Did we pick forgiving equivalence margins? | State why a 25 bp annual return or 10 bp risk change matters to the strategy before final evaluation. Show tighter bounds too. These margins were chosen after considerable development. Equivalence is specific to the endpoint, direction, sample and pair. There is no corresponding proof of QLIKE equivalence. |
| Did we handicap deep learning? | Six fixed directions constrain the residual model. Short full-batch schedules and a limited search may miss better solutions. The same number of grid entries does not imply the same number of unique models or comparable optimization. Annual refits may miss regime changes. Show learning curves, output sizes, positive controls and matched ablations. The strong synthetic signal says little about power for weak or rotating signals. |
| Did we actually use a VAE? | The reconstruction experiments map stock histories back to historical covariance estimates. The direct forecasting models use stochastic latent variables and KL regularization with a supervised covariance loss. Call these variational forecasting models and state the inference rule. Show the reconstruction experiment separately for the course and explain how the factor decoder changes covariance. Do not imply the original reconstruction model generated the final trades. |
| Is the oracle a ceiling? | Shared future data make the overlapping oracle optimistic. The delayed proxy can lose useful short-lived information. Both depend on a particular estimator. Neither identifies the attainable optimum. The strongest evidence of limited room comes from matched forecast differences, measured changes in weights and net risk outcomes together. |
| Is the alpha comparison fair? | The shared signal isolates conditional covariance differences. A weak or differently defined alpha can change which risks matter. Resolve the distributions issue in section 2 before relying on absolute returns. Zero alpha helps isolate the risk channel. It cannot validate the alpha pipeline. |
| Could we have traded it? | Check factor release dates, prices available at the cut, corporate actions, delistings, static sectors and historical membership. Include a delayed execution sensitivity if claiming tradability. The fee schedule is an assumption. Report gross and net separately, especially where turnover drives the ranking. |
| Did we meet the assignment specification? | Document dollar volume versus the requested market cap or average trading volume. Confirm acceptability or supply the literal ranking as a separate robustness check. Keep the starter comparison separate from the controlled substitution. Use the corrected target for every new comparison. |
| Can others reproduce it? | Archive exact input versions, code revision, package versions, date manifests, seeds, selected checkpoints and file hashes. Check that the full development run reproduces from that archive. A cache and a successful path check alone do not guarantee a clean rebuild. |

### Recommended order before any final run

1. **Resolve the input discrepancy on development data.** Trace the seven large events through prices, distributions, features and labels. Choose and document the return convention. If it changes, regenerate affected alpha fits and calibration using completed labels and rerun the same trading comparisons. Keep the current figures as a sensitivity. The covariance-only results do not depend on this alpha repair.
2. **Freeze the claim and decision rule.** Keep residual VAE versus linear as the incremental test, unchanged as the value of any correction, and matched AE as the contribution of stochastic training. Keep raw LW52 as the practical comparator. Identify the original factor result as secondary in advance. Freeze data cutoffs, warm-up, timing, costs, seeds, averaging, refits, intervals, margins and treatment of failures. Report annualized net, CAGR, Sharpe, Sortino, maximum drawdown, Calmar, win rate, turnover, risk calibration and paired inference in the final notebook.
3. **Only broaden the experiment if broadening the claim.** One useful extension would plant progressively weaker nonlinear signals and rotated residual directions in development data. Measure detection power and compare a model allowed to rotate exposures with a linear model allowed the same freedom. This distinguishes a restrictive output space from inadequate training. Further portfolio constraint tuning has low priority.
4. **Review before unlocking the assignment window.** Resampling 104 development weeks suggests 90% annual net interval half-widths near 5 bp for residual VAE versus linear, 33 bp for tuned factor VAE versus AE and 93 bp for original factor VAE versus sector-adjusted. A short final period could plausibly resolve the first comparison and leave the other two inconclusive. Those estimates assume similar dependence and regimes. Leave an inconclusive outcome available.

## Evidence files

- [Research history and original measurements](covariance_methodology.md) · [Adequacy audit](neural_adequacy_audit.md) · [Corrected experiments and reproduction commands](covariance_trials.md)
- [Forecast diagnostics](results/trials/residual_107e4456353c/summary.csv) · [Trading metrics](results/trials/residual_107e4456353c/historical_price_only/performance.csv) · [Paired comparisons](results/trials/residual_107e4456353c/historical_price_only/inference.csv) · [Precision study](results/trials/residual_107e4456353c/historical_price_only/precision.csv)
- [New review script](scripts/covariance_review.py) · [Distribution checks](results/trials/residual_107e4456353c/historical_price_only/review_actions.csv) · [Weight comparisons](results/trials/residual_107e4456353c/historical_price_only/review_overlap.csv). Run `python scripts/covariance_review.py --matched` from the project environment after the matched development trials. These checks reuse forecasts without retraining.
