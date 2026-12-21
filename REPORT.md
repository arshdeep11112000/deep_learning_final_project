# Does deep learning improve a systematic equity strategy?

**Development analysis · 100 stocks · 104 weekly returns from November 4, 2016 to October 26, 2018**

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

