# Part C replication and interpretation

The [combined slides](../../presentation/group_presentation.pdf) extend the nine frames from matzagabaruchmfe-ops/deep_learning_final_project at d33c5c2. The [standalone source](../../presentation/group_presentation.tex) includes presenter notes for all parts. Compile from presentation/ with `tectonic group_presentation.tex`. The upstream two-part assembler would omit Part C.

## Scope and replication

[Protocol](../../HOLDOUT.md) records the final scope before scoring. These are final-window risk experiments only. The alpha results on slides 2–9 are the team's existing experiments. Their software environments differ. In particular the reported market Sharpe is 0.71 in A and 0.70 in B (0.704916 in B's reference CSV). Part C matches B. The team had already inspected this period, so this is a fixed-specification comparison on a shared assignment window, not a fresh blind replication.

From the repository root, use the integration Python environment with NumPy, pandas, SciPy, threadpoolctl, scikit-learn and Clarabel. Run `python final_risk.py --reference` to check the baseline, then `python final_risk.py` to replay all models from the cached forecasts. To regenerate inputs first, use `python final_fit.py` with the same raw data and PyTorch environment as the integrated notebook. It reuses content-keyed fits under outputs/integration/risk. Keep holdout caches separate from development selection.

- [Market inputs](market.npz) contain pre-trade histories, eligibility, sector membership, the risk-free series and next-week total returns. [Forecasts](risk.npz) store upper triangles in ticker order. [Training checks](risk_fits.csv) cover all 36 neural fits. Three seeds (42, 123, 2024) are averaged before allocation. Each annual refit trains on earlier years, so later forecasts can learn from earlier observations in the evaluation window.
- [Matrix scores](matrix.csv), [weekly losses](matrix_weekly.csv) and [paired improvements](matrix_gains.csv) cover all 100 names. LW104 is an additional diagnostic target. Zero and Constant use 52-week sample volatilities. Constant uses the average off-diagonal of the 104-week shrinkage correlation. The sector estimator uses 75% weekly and 25% daily correlations with FF5 exposures and full residual shrinkage, then adjusts market betas. It has more information than the networks, which only see transformations of the 104-week sample correlation. LW52 also differs in both lookback and volatility estimation. The matched deterministic pairs isolate the added stochastic training and sampling choices more closely.
- [Portfolio results](portfolio.csv), [weekly accounting](ledger.csv), [weights](weights.npz) and [paired changes](portfolio_gains.csv) use the Part B eligibility mask. Refit LW52 on eligible names before optimization, subset the other full forecasts. Full investment, 2% stock and 25% sector caps, no shorting. Same SLSQP objective and tolerance as B, with analytic linear derivatives. Charge 10 bp on absolute changes from drifted holdings, including inception. Volatility uses weekly net returns and Sharpe uses weekly excess returns. The replay checks all eight benchmark statistics against B's reference CSV.

## What the scores mean

QLIKE is the weekly mean per stock of log determinant plus the squared length of the whitened return vector, using decimal returns and natural logs. Lower is better, including for negative values. Pairwise MSE compares forecast off-diagonal covariances to next-week return products after scaling both by trailing 52-week stock volatilities. A single weekly outer product is very noisy. Paired losses share the same realized shock. Standardized risk is the root mean square of whitened returns, with one indicating aggregate calibration.

For a complementary check, project forecasts and realized returns onto the same weekly LW104 correlation eigenvectors after 52-week scaling. Below are square roots of summed forecast variance divided by summed realized squared projections. Values below one mean too little predicted volatility, the opposite direction to standardized risk.

| Model | Lowest 25 | Middle 74 | Leading direction |
|---|---:|---:|---:|
| LW52 | 0.677 | 0.967 | 0.672 |
| Zero | 1.413 | 1.061 | 0.111 |
| Constant | 1.154 | 0.874 | 0.638 |
| Sector | 0.905 | 0.966 | 0.592 |
| AE | 0.985 | 0.881 | 0.673 |
| VAE | 0.986 | 0.881 | 0.673 |
| Direct | 0.987 | 1.014 | 0.498 |
| Diffusion | 0.989 | 1.014 | 0.498 |
| LW104 | 0.507 | 0.960 | 0.668 |

Diffusion's aggregate standardized risk of 0.980 obscures a forecast of about half the realized volatility along the largest common direction. QLIKE weights all directions, while a long-only portfolio is exposed to common shocks. This helps explain why the rankings can differ. The table alone does not identify the cause.

## Paired evidence

Each interval uses 4,000 resamples of circular eight-week blocks, pairing the same weeks across models. Resample weeks, never individual pairs or training seeds. Positive gains favor the named model. Portfolio volatility reductions subtract model volatility from reference volatility. Annual mean gains multiply the weekly arithmetic difference by 52 and differ from CAGR differences. Intervals are pointwise percentiles. The four primary volatility tests also have Holm-adjusted centered bootstrap p-values. The remaining comparisons are descriptive.

QLIKE improves over LW52 by 0.334 [0.202, 0.467] for the VAE and 0.361 [0.184, 0.538] for diffusion. Relative to AE and Direct, gains are −0.0033 [−0.0101, 0.0013] and −0.0043 [−0.0084, −0.0013]. VAE has the lowest pairwise error, but its gain over AE is 0.0041 [−0.0005, 0.0114]. Diffusion's pairwise gain over LW52 is −0.119 [−0.323, 0.016]. There is no consistent gain from adding stochastic machinery.

| Model vs reference | Annualized volatility reduction in percentage points | 95% interval | Mean active share |
|---|---:|---:|---:|
| VAE vs LW52 | 0.065 | [−0.096, 0.320] | 10.07% |
| Diffusion vs LW52 | −0.038 | [−0.310, 0.356] | 11.34% |
| VAE vs AE | 0.001 | [−0.001, 0.003] | 0.06% |
| Diffusion vs Direct | −0.004 | [−0.041, 0.020] | 1.46% |
| VAE vs Sector | 0.348 | [0.014, 0.611] | 8.29% |
| Diffusion vs Sector | 0.244 | [−0.011, 0.431] | 10.26% |

All four Holm-adjusted primary p-values are 1.00. Active share is half the absolute distance between portfolio weights. Relative to LW52 the holdings changed materially, yet risk changed little. Relative to AE the VAE barely changed the allocation. The secondary VAE advantage over Sector deserves mention, but AE attained essentially the same volatility. All paired annualized mean return intervals include zero. The highest observed Sharpe belongs to Direct (0.607) with diffusion at 0.604. Diffusion increased weekly turnover from 8.13% to 9.90% versus Direct, about 9 bp per year of extra trading expense.

One fixed universe, one constrained objective and 107 weeks including the COVID shock limit generalization. These intervals condition on realized forecasts. They do not capture the uncertainty of rebuilding the whole research process. The results favor retaining LW52 for this allocation and give no basis for declaring neural and conventional methods equivalent across strategies.


## Earlier studies in the presentation

The [speaking outline](../../presentation/part_c_narrative.md) follows slides 10–21. Slides 11–12 summarize the [market-state freeze tests](../../research/covariance_methodology.md), [residual design](../../research/covariance_trials.md) and [corrected trading comparisons](../../research/covariance_rotation.md). The frozen-summary experiment holds local inputs fixed. The factor and residual comparisons use the corrected total-return forecasts. They do not rank the earlier designs against the later PCA architecture.

Slides 10, 13–15 and 17 use the 304-week [matrix reconstruction study](../../research/covariance_matrix_experiments.md) with corrected total-return alpha. Net gains are differences in annualized arithmetic returns with paired 12-week intervals. Slide 15 uses the raw sample as a diagnostic. Slide 16 reports the [development validation grid](vae_development_validation.csv) generated by [the matrix VAE experiment](../../research/scripts/covariance_matrix_vae.py). Filter to mode vae, average q over the three years by task, k and steps, then minimize over steps within each target and component count. Slide 17 compares against stronger controls.

Slides 18–19 draw on the [hindsight and hedge diagnostics](../../research/covariance_evidence_review.md) and [variance calibration experiment](../../research/covariance_methodology.md). Only the alpha-independent diagnostics from those notes apply. The 291-week future-data probes measure hypothetical risk savings before costs. The variance scaling illustration is a separate historical forecast.

Slides 20–21 return to the 107-week minimum-variance evaluation. The talk focuses on the VAE. The full results above retain all registered models. No models were refitted to revise the slides.
