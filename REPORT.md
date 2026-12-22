# Does deep learning improve a systematic equity strategy?

**Development analysis · 100 stocks · 104-week main comparison and 616-week historical check ending October 26, 2018**

**The Hybrid Transformer beat weekly ML over the longer sample, but its advantage disappeared against a simple smoothing control.** Lower fees accounted for 135 of its 171 basis points of annual net improvement. None of the original five planned neural replacements improved net returns over the shorter sample. Both neural risk estimates improved a covariance loss over basic shrinkage but failed to beat a stronger conventional estimator on that loss. Assignment-window follow-up results appear separately below.

This study separates two decisions. First, can neural models rank next week's returns after controlling for five factors? Second, does neural denoising produce a better estimate of the risks of holding these stocks together? A better forecast can fail to improve an implementable strategy. We therefore score the forecasts directly and pass them through the same constrained optimizer.

## Design and data

We rank the supplied S&P 500 names by mean daily share volume in 2002, require 200 observations and freeze the top 100. This applies the assignment's volume rule before the test without imposing a future-history requirement. It favors older liquid stocks. The supplied universe and sector file are not point-in-time constituent histories. Technology accounts for 31 of 100 names. Results may differ with rotating membership.

The original notebooks disagreed on price treatment, timing, targets and stock selection. We regenerated every forecast. We reinvest distributions on split-adjusted prices, retain the shared Ford correction, take the last observation in each Friday week and avoid carrying prices across missing weeks. All models use the same 99–100 eligible stocks each week. All holding returns are observed. Rebuilding with the final year removed reproduced 929 weeks of shared inputs and 668 historical sector forecasts. Daily returns compound to the weekly observations. See the [input audit](reports/integration/input_audit.json).

We use data ending on Friday t−1, trade at Friday t and earn the return through Friday t+1. A label equals that return less cash and realized FF5 exposures using 52-week slopes known at t−1. The intercept stays in the outcome. We use the realized factors only to score or train on completed weeks. The 21 predictors are 16 technical features and five slopes. We standardize across stocks each week, clip at five standard deviations and require 12 consecutive valid snapshots. The inherited feature called ret_vol_corr is lag-one return autocorrelation. It does not use trading volume.

## Models and training

| Signal | What the comparison tests |
|---|---|
| UpdatedML | Team baseline on the common clock. Weekly equal average of Elastic Net with five forward CV splits, a 100-tree forest of depth 10 and 100 depth-6 boosting rounds. Uses 104 completed weeks of standardized residual labels. |
| MatchedML | Same model families on neural training dates and percentage-point labels. Fixed Elastic Net penalty 0.01 and mixing 0.5, forest depth 6, boosting depth 3. This changes several choices at once. |
| MLP and Cross | A shared stockwise projection and prediction head, without or with self-attention across stocks. No stock ordering or ticker embeddings. |
| Temporal and Hybrid | Learned time positions on 12 prior snapshots. Read the final token alone or pass all final tokens through stock attention. |
| GAT and GCN | Two layers of masked dot-product attention or degree-normalized convolution. Connect same-sector peers and the union of each stock's five strongest positive residual correlations with ≥52 paired training observations. Keep self access. |
| Combined | Standardize within each date and average UpdatedML, Cross, Temporal, Hybrid and GAT equally. Neural removes UpdatedML. No weights were chosen from these returns. |

We refit the neural models every four weeks using 83 training weeks, a one-week gap and 20 validation weeks. We exclude the most recent label origin before execution. MatchedML uses the 83 training weeks. The small networks limit capacity on short histories. Each attention stack uses two layers, four heads, width 32 and feed-forward width 64. AdamW minimizes equal-week MSE in batches of eight dates with learning rate 0.001, weight decay 0.001, dropout 0.15 and gradient clipping at one. Keep the best validation checkpoint with patience eight and a 60-epoch limit. For all models except the weekly baseline we standardize the forecasts for seeds 42, 123 and 2024 separately before averaging and rescaling. Seeds measure fit variation on the same market history.

### Risk estimators

The optimizer receives total-return covariances. LW52 shrinks raw weekly covariance. LW104 shrinks standardized returns and restores 52-week stock volatility. Constant uses its mean off-diagonal correlation. Zero removes all cross-stock terms. Sector combines a 104-week FF5 model with full shrunk residual correlations and a 60-day component (75/25 slow/fast), downweights factor covariance to 60% and adjusts implied market betas toward one and sector peers using prior completed years. Its information set is richer than a sample correlation alone.

The neural models denoise the correlation component of 104-week sample covariance, restoring the same 52-week volatility scale. We fit annually on earlier calendar years from 2005, with three starts, 160 AdamW updates and batches of 16 matrices. These fixed settings came from development research. Overlapping windows substantially reduce the effective sample size.

- **VAE** learns Gaussian loading distributions around four leading spectral factors. A shared 24/16-unit encoder controls their scale and uncertainty. A 16-unit decoder rescales the loadings and adds positive diagonal variance before correlation normalization. We minimize reconstruction MSE to LW104 correlation plus a KL penalty of 0.00001 at learning rate 0.003. Use posterior means for prediction. AE drops sampling and KL. The low-rank structure limits residual detail.
- **Diffusion** learns the correction from sample to Sector in symmetric matrix-log coordinates. A two-layer width-32 network mixes sample, square-root, rank-four, constant and identity filters. A time-conditioned gate estimates the clean correction from progressively noisier inputs with cosine noise levels. Training uses MSE and learning rate 0.004. Average four draws of eight reverse steps per seed, exponentiate and normalize. Direct regresses the same correction with the filter network alone. The reverse path changes correlations by about 0.0095 RMS on average relative to its internal prior. That measures activity, not skill.

### Trading and inference

Scores tilt a trailing 156-week market excess mean by 25 bp weekly per standard deviation. This is an allocation convention, not a calibrated forecast magnitude. We solve maximum Sharpe in homogeneous form using Clarabel and check parity with the baseline optimizer. Portfolios are fully invested and long only, capped at 2% per name and 25% per sector. We charge 10 bp per dollar traded on the full absolute change from drifted holdings, including the initial purchase. No terminal sale, nonlinear impact or tax is modeled.

We compare annualized arithmetic net gains in basis points using 4,000 circular paired bootstrap samples of 12-week blocks. We report percentile 95% intervals and two-sided centered p-values. Holm adjustment covers the five comparisons recorded in the [design log](INTEGRATION_LOG.md). Intervals are pointwise. Other tests are descriptive. Stock pairs and seeds never count as independent weeks.

## Risk quality without alpha

| Estimate | QLIKE ↓ | Pair MSE ↓ | Whitened RMS | Low | Middle | Top |
|---|---:|---:|---:|---:|---:|---:|
| Zero | −5.8403 | 2.3649 | 1.093 | 1.328 | 1.007 | 0.176 |
| Constant | −6.1215 | 2.2969 | 1.072 | 1.167 | 0.893 | 0.835 |
| LW52 | −6.0206 | 2.2968 | 1.171 | 0.961 | 1.068 | 0.752 |
| LW104 | −5.8277 | 2.2898 | 1.385 | 0.556 | 0.978 | 0.893 |
| Sector | **−6.2684** | **2.2837** | 1.053 | 0.918 | 0.964 | 0.794 |
| VAE | −6.1837 | 2.2858 | 1.120 | 1.009 | 0.899 | 0.906 |
| AE | −6.1840 | 2.2856 | 1.119 | 1.010 | 0.899 | 0.905 |
| Diffusion | −6.2198 | 2.2970 | 1.011 | 0.980 | 0.988 | 0.684 |
| Direct | −6.2217 | 2.2967 | 1.008 | 0.981 | 0.989 | 0.681 |

QLIKE is log determinant plus squared whitened return per stock in weekly decimal units. Pair MSE scores off-diagonal predictions against realized cross-products in common trailing volatility units. One week is a noisy observation of a second moment. Whitened RMS above one suggests understated risk overall. The final three columns instead divide forecast by realized RMS along the bottom 25, next 74 and leading eigenvectors of a common standardized LW104 basis. All four calibration measures target one. Diffusion comes close overall but forecasts only 68% of the leading direction's realized RMS.

Compared with LW52, VAE improves QLIKE by 0.163 [0.037, 0.300] and diffusion by 0.199 [0.091, 0.330]. Both advantages reverse against Sector, with gains of −0.085 [−0.123, −0.049] and −0.049 [−0.065, −0.031]. Relative to matched deterministic controls the gains are −0.00030 [−0.00072, 0.00006] and −0.00191 [−0.00425, 0.00043]. Both stochastic models also have slightly higher pair loss than their controls, by less than 0.02% each. The evidence favors structured shrinkage over the simplest reference. It does not isolate a benefit from stochastic modeling. [Paired loss estimates](reports/integration/risk_paired.csv)


![Risk calibration by common eigenvector group](reports/integration/calibration.png)

## Portfolio evidence

The first six rows are the baseline and planned comparisons. Remaining rows are explanatory. Ratios use 52 weekly periods per year. Sharpe and Sortino use returns above cash, with downside measured across all weeks. Maximum drawdown includes the opening dollar. Calmar divides CAGR by absolute drawdown. Win rate counts positive net weeks. Turnover is the average weekly sum of purchases and sales as a fraction of portfolio value.

| Alpha / risk | CAGR | Sharpe | Sortino | Max DD | Calmar | Win rate | Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| UpdatedML / LW52 | 13.11% | 1.07 | 1.52 | -9.40% | 1.39 | 57.7% | 55.3% |
| Combined / LW52 | 12.55% | 1.04 | 1.49 | -9.49% | 1.32 | 61.5% | 33.5% |
| UpdatedML / VAE | 12.32% | 1.02 | 1.46 | -9.24% | 1.33 | 59.6% | 57.7% |
| UpdatedML / Diffusion | 12.25% | 1.01 | 1.44 | -9.41% | 1.30 | 58.7% | 59.8% |
| Combined / VAE | 12.15% | 1.00 | 1.43 | -9.47% | 1.28 | 59.6% | 33.6% |
| Combined / Diffusion | 12.82% | 1.05 | 1.51 | -9.26% | 1.38 | 60.6% | 34.3% |
| MatchedML / LW52 | 11.97% | 1.02 | 1.47 | -8.23% | 1.46 | 59.6% | 33.9% |
| MLP / LW52 | 14.26% | 1.14 | 1.67 | -8.86% | 1.61 | 62.5% | 39.5% |
| Cross / LW52 | 12.88% | 1.09 | 1.57 | -8.91% | 1.45 | 61.5% | 31.8% |
| Temporal / LW52 | 12.75% | 1.05 | 1.49 | -9.12% | 1.40 | 62.5% | 33.9% |
| Hybrid / LW52 | 13.85% | 1.13 | 1.61 | -9.14% | 1.52 | 62.5% | 30.8% |
| GAT / LW52 | 11.60% | 0.97 | 1.37 | -10.06% | 1.15 | 62.5% | 33.9% |
| Neural / LW52 | 13.34% | 1.10 | 1.58 | -9.71% | 1.37 | 60.6% | 30.2% |
| UpdatedML / Sector | 11.93% | 0.98 | 1.39 | -9.69% | 1.23 | 60.6% | 61.7% |
| UpdatedML / Zero | 13.55% | 1.09 | 1.54 | -9.29% | 1.46 | 63.5% | 43.4% |
| UpdatedML / Constant | 13.49% | 1.09 | 1.56 | -9.11% | 1.48 | 60.6% | 63.0% |

![Net wealth and drawdowns](reports/integration/wealth.png)

### Planned comparisons

Each row subtracts UpdatedML / LW52. Gross change less incremental fees equals the net change, subject to rounding. These are annualized **arithmetic** basis points, so they differ from changes in compounded CAGR. A negative fee change is a saving.

| Strategy | Gross | Fees | Net | Paired 95% interval | Holm p |
|---|---:|---:|---:|---:|---:|
| Combined / LW52 | −164 | −113 | −51 | [−445, 332] | 1.000 |
| UpdatedML / VAE | −59 | 13 | −72 | [−213, 66] | 1.000 |
| UpdatedML / Diffusion | −54 | 23 | −77 | [−193, 32] | 0.875 |
| Combined / VAE | −199 | −112 | −86 | [−478, 278] | 1.000 |
| Combined / Diffusion | −135 | −109 | −26 | [−370, 318] | 1.000 |

All five intervals include zero. The smallest adjusted p-value remains above 0.55 under either eight or 26-week blocks. All five paired Sharpe-change intervals also include zero. For example, the Combined / LW52 change is −0.03 [−0.44, 0.35]. With only 104 weeks, differences of practical interest remain plausible in either direction. We cannot conclude that the models are equivalent.

![Paired net return differences](reports/integration/paired.png)

## What the ablations explain

**Stock ranking was weak.** Mean weekly Spearman correlations with future residuals were 0.0138 for UpdatedML, 0.0153 for Cross, 0.0052 for Hybrid, 0.0039 for GAT and 0.0053 for Combined. Each interval includes zero. Random edges produced 0.0190, illustrating the danger of choosing a graph after seeing this sample. Gross portfolio returns also reflect exposures to systematic factors and the constraints. They need not track residual rank accuracy.

**The strongest observed neural returns were exploratory.** The stockwise MLP gained 104 bp [−319, 484] net over UpdatedML, of which 82 bp came from fees. Hybrid gained 66 bp [−344, 429] despite losing 61 bp gross, thanks to 127 bp lower fees. Its individual seeds gained 157, 31 and 152 bp. MLP varied from −143 to +159 bp. Combined scores are averaged before nonlinear optimization, so the ensemble return can fall outside its individual seed range. Repeated seeds tell us about training variation only.

**Attention and edges did not earn a clear premium.** Cross and Temporal trailed the MLP by 129 and 136 bp. Hybrid gained 98 bp against Temporal and 92 against Cross. GAT trailed self-only attention by 84 bp, random edges by 73 and correlation-only edges by 106. It beat sector-only attention by 22 and GCN by 141. Every paired interval in this group includes zero. The median graph contained 965 peer links, of which 794 were already available from sector membership. Extra links were largely redundant with a broad sector graph.

**Individual contributions depend on the ensemble.** Adding GAT or Hybrid to its respective four-member combination contributed about 25 bp each. Adding Cross, Temporal or UpdatedML contributed −14, −4 and −71 bp respectively. All five intervals include zero. The matched conventional specification lagged UpdatedML by 106 bp. Changing label scale, training dates and hyperparameters together prevents attributing that difference to one choice.

**The optimizer did react to risk.** With UpdatedML, VAE and diffusion moved an average 10.4% and 10.7% of capital relative to LW52, with annualized gross tracking errors of 1.05% and 1.00%. Yet the stronger Sector forecast produced 11.93% CAGR and Zero produced 13.55% even though Zero severely missed market risk. This is why realized P&L alone cannot validate covariance quality. Against AE, VAE shifted just 0.009% of capital and earned 0.05 bp more per year. Diffusion shifted 0.93% versus Direct and earned 12 bp less. Its comparison with Direct under combined alpha was nearly flat at +0.37 bp. Neither stochastic feature shows a dependable practical gain.

**Joint changes were not additive.** Diffusion cost 77 bp with UpdatedML but added 26 bp with Combined, yielding a +103 bp interaction [−24, 236]. The analogous VAE interaction was +37 [−67, 151]. Neither is precise enough to justify choosing a specific pairing.

**Costs matter.** Combined / LW52 lagged the baseline by 164, 108 and 51 bp at costs of zero, five and ten bp per dollar traded, then led by 62 bp at 20 bp. At ten bp costs, reducing the common tilt from 25 to three bp changed the same comparison to +36 bp. The baseline trains weekly and most alternatives every four weeks. Turnover savings may partly reflect cadence. A fixed tilt also gives very noisy scores meaningful positions.

### Follow-up on training frequency

After observing those fee savings, we changed only the baseline refit schedule. We trained UpdatedML every fourth week on its usual 104 completed weeks and applied the resulting model to new features every week. Predictions matched the original weekly model at all 26 shared refit dates.

| Strategy with LW52 | CAGR | Sharpe | Sortino | Max DD | Calmar | Win rate | Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four-week ML | 12.41% | 1.02 | 1.44 | −9.54% | 1.30 | 56.7% | 51.0% |

Weekly turnover fell from 55.3% to 51.0%, saving 22 bp a year. Hybrid still turned over just 30.8%. Against four-week ML it gained 23 bp gross and saved 105 bp in fees, for +128 bp net [−296, 507]. Refit frequency alone explains little of the observed fee gap. The remaining difference could reflect the training target, model structure or features used over time. This [post hoc comparison](reports/integration/cadence_effects.csv) cannot isolate the value of attention.

## Can the networks learn, and does the training task matter?

These five supplemental checks followed the main experiment. We separated training failures, weak ranking signal and implementation costs. See [the audit record](ADEQUACY.md) for the design and individual results.

**1. Learning checks.** With dropout disabled, five of six networks fit a single training week almost perfectly. On a separate test, they recovered an intentionally strong planted signal on 26 subsequent weeks with mean rank correlations of 0.99. Graph convolution reached only 0.50, rising to 0.99 after removing peer edges. Repeated averaging can obscure stock-specific signals. Real-label performance was close to a shuffled-label control on this split. This positive control shows capacity to learn a strong pattern. A single permutation cannot establish that the real signal is zero.

![First split training and validation loss for real and planted outcomes](reports/adequacy/learning.png)

**2. Training objectives.** Standardized MSE and correlation loss both address the disconnect between raw residual errors and cross-sectional allocation. All six changes in rank IC and net return against the corresponding raw model had paired intervals spanning zero. The most interesting case, correlation-trained Cross, gained 312 bp annually against weekly ML [−31, 626]. Its three starts individually ranged from −61 to +44 bp. Averaging their portfolio weights delivered just +21 bp. Averaging forecasts first changed about 15% of capital relative to averaging weights. The result illustrates how the optimizer interacts with an ensemble and why this selected result needs independent replication.

**3. Sensitivity.** We varied training history, learning rate and regularization in six four-week blocks at a common seed. No setting reliably improved all architectures. Weaker regularization improved Hybrid in all six blocks, and a higher learning rate improved Cross in five. Both observations were selected from 18 comparisons.

**4. Turnover.** A simple exponential average of standardized ML forecasts, with its smoothing weight selected from past turnover alone, yielded 32.9% weekly turnover in the 104-week period. Hybrid yielded 30.8%. Their CAGRs were 14.89% and 13.85%, respectively. The paired annualized net difference for Hybrid was −93 bp [−473, 254].

### 5. A longer comparison changes the result

We froze weekly UpdatedML and the original raw-loss Hybrid, both using LW52, before testing alternate objectives. We added 512 earlier weeks back to January 12, 2007. Each earlier model fit used only information available at that time. This is a retrospective robustness check on development data. The earlier years were available during prior research. The original maximum Sharpe program requires positive expected excess at a feasible portfolio. A floor of one weekly bp on the common market input affected 121 of the 616 weeks, none in the original sample. A second run used 10 bp fixed throughout. No crisis weeks were discarded.

| Long-period strategy | CAGR | Sharpe | Sortino | Max DD | Calmar | Win rate | Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| UpdatedML | 9.18% | 0.55 | 0.80 | −47.07% | 0.20 | 57.0% | 54.11% |
| Hybrid | 10.93% | 0.62 | 0.91 | −46.27% | 0.24 | 58.4% | 28.06% |
| Smoothed ML, post hoc | 11.36% | 0.66 | 0.96 | −47.75% | 0.24 | 58.3% | 26.88% |

Hybrid beat weekly ML by **171 bp a year net [10, 327]**, with nominal p = 0.035. The earlier period alone contributed a gain of 192 bp per year [18, 369]. The pooled gain remained positive with eight- and 26-week bootstrap blocks and reached 208 bp [36, 381] under the fixed common premium. The largest gains occurred in 2008 and 2013. Excluding those years descriptively reduces the pooled advantage to 79 bp per year. Inference here does not correct for selecting Hybrid after the initial study.

Gross improvement was only 36 bp [−124, 194]. Reducing costs from 10 to 5 bp per traded dollar reduced the net gain to 104 bp [−57, 261]. Rank IC increased by 0.0017 [−0.0105, 0.0139]. Neither net return nor IC met the illustrative equivalence criteria. The respective 90% intervals extended beyond ±100 bp per year and ±0.01 IC.

**We then repeated the turnover control over all 616 weeks.** Every 13 weeks, choose the ML filter closest to past Hybrid turnover, with a timing buffer. Include actual switching costs. No return information determines the filter choice. Hybrid trailed this control by 32 bp [−200, 131], including a 26 bp gross shortfall. With the fixed market premium they were within one bp per year. The control uses Hybrid's past turnover as a target. A fixed 50% filter requiring no Hybrid inputs also came close, trailing Hybrid by 27 bp [−127, 175]. [Historical estimates](reports/adequacy/history.csv) · [Filter comparisons](reports/adequacy/long_control.csv)

![Long-term net wealth and sensitivity to execution cost](reports/adequacy/history.png)

## Assignment-window results

The common test covers November 9, 2018 through November 20, 2020. The teams' recorded runs remain separate from the registered development contrasts above. The covariance follow-up reused a previously reviewed test window.

| Model or change | Comparison | Outcome |
|---|---|---|
| Cross-sectional Transformer | MLP without attention, long-only | 11.05% versus 11.48% CAGR. Attention beat the MLP in one of nine model and portfolio comparisons. |
| Learned ETF tilts | ETF alone | 16.38% versus 16.04% CAGR. Paired return intervals included zero for all five seeds. |
| Graph attention | Same model with no links | Rank IC of 0.019 versus 0.024. Random links achieved 0.021. |
| Pairwise VAE | Ledoit–Wolf, matched minimum variance | QLIKE improved by 0.195. Annual volatility was 21.71% versus 21.52%. The paired volatility interval included zero. |

The [Transformer report](FINAL_PROJECT_REPORT.md) documents architecture, training, costs and ablations. The [graph methodology](GNN_IMPLEMENTATION.md) and [graph metrics](reports/gnn/metrics_mean.csv) cover the graph tests. The [covariance follow-up](reports/pair_followup/README.md) documents the original pairwise VAE, matched controls, cap sensitivity and gross-to-net comparisons. The notebook displays CAGR, Sharpe, Sortino, max drawdown, Calmar, win rate and turnover from the archived results. The [presentation](presentation/group_presentation.pdf) gives a combined summary.

## Limits and decision

We would retain weekly ML as the original baseline and include a predetermined exponential smoother in future comparisons. Hybrid improved implementation costs, but a simple filter reproduced most of that advantage. The VAE and diffusion estimates show that denoising can improve covariance forecasts without improving this strategy. These findings cover specific architectures, constraints, years and training budgets. They cannot establish an upper bound on neural performance.

The effective sample is small. Shared market shocks link stocks, training windows overlap, and there are only about nine 12-week blocks. Of 780 neural alpha fits, 277 selected the first epoch and the median selected epoch was two. Early stopping, dropout, regularization, purges, graph controls and seed averaging limit overfitting. Early stopping could also miss slowly learned structure. The experiments build on prior development work, and adjustment across five comparisons cannot erase earlier design search. The integrated run excludes the assignment period. We make no claim that prior team research was blind to it.

Freeze any later comparison before looking at new dates. The longer evaluation is limited to the alpha comparison with LW52. It cannot establish how the covariance models would perform in a crisis.

[Notebook](systematic_equity_strategy.ipynb) · [All 37 portfolios](reports/integration/metrics.csv) · [Paired tests](reports/integration/contrasts.csv) · [Implementation effects](reports/integration/effects.csv) · [Seed checks](reports/integration/seeds.csv) · [Sensitivity](reports/integration/sensitivity.csv) · [Reproduction guide](INTEGRATION.md)
