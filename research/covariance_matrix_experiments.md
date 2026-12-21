# Direct matrix denoising for the assignment

**Update** — [Log-matrix diffusion](covariance_log_diffusion.md) resolved the original validation issue and completed the development comparison. The pause described below applies to the original entrywise model only.

## Design

These tests use the [matched development study](covariance_methodology.md) and [corrected total-return alpha](covariance_rotation.md). All 930 dates end by October 26, 2018. The optimizer comparison uses the last 304 weeks, from January 2013. This window has been inspected in earlier research. It provides exploratory evidence. The assignment holdout is reserved.

Compute the 100 × 100 sample correlation of the preceding 104 weekly stock returns at each signal. This is the sample covariance of standardized returns. Reattach the trailing 52-week stock volatilities before portfolio optimization. The changing universe therefore needs no fixed stock identities. Only the matrix goes into each neural estimator. No alpha, future realized covariance or stock identifiers are inputs. The shrinkage target is the 104-week Ledoit–Wolf correlation for the same observed history. It is a teacher, not clean ground truth. Judge generalization by next-week returns independently of the reconstruction loss.

For selection, use the mean of annual forward QLIKE on 2008, 2011 and 2012, seed 42. Fit using expanding histories starting in 2002 with completed labels at the first signal of each year. Freeze the selected configuration and refit annually in 2013–2018. Average matrices across seeds 42, 1 and 2 before scoring or optimizing. Use the same training schedule and architecture for each matched deterministic control. Inference is paired across weeks, with 4,000 circular block draws, 12-week blocks and 8/26-week sensitivities. Adjust the primary neural-versus-control QLIKE and calibrated net-return tests together with Holm within each experiment. Other comparisons are exploratory.

The corrected maximum-Sharpe strategy uses 2% stock and 25% sector limits, a 10 bp fee per dollar traded, drift-adjusted turnover and an expanding alpha slope using completed observations only. Record a zero-alpha sensitivity. Annual net is 52 times mean weekly net. Matrix standardized RMS measures realized relative to predicted risk. The low 25, middle 74 and largest directions use forecast over realized RMS in the common LW104 eigenbasis. One is ideal for each ratio.

## Option B — matrix VAE

The encoder eigendecomposes each input matrix and compresses the leading sample loadings into a Gaussian latent array with one row per stock. A shared neural network learns posterior mean rescaling and log variance using each eigenvalue, eigenvector concentration, top eigenvalue and component index. Means depend on the stock's signed principal loadings. Posterior variances are shared across stocks within a component. Reparameterized training minimizes full matrix reconstruction MSE plus 0.00001 times mean KL to a standard normal. At inference use the posterior mean.

The decoder receives only the latent array. A second shared network rescales each latent column using its squared norm, then forms its Gram matrix, adds strictly positive stock-specific diagonal variance and normalizes to correlation. This gives a positive-definite matrix. The construction cancels eigenvector signs and a numerical stock permutation check passed. The PCA comparator uses unmodified leading loadings and the same diagonal rule. This structure is deliberately constrained. It cannot freely learn arbitrary stock exposures or retain arbitrary residual dependence.

Both self-reconstruction and shrinkage reconstruction initially preferred eight over 24 factors and 160 over 40 updates. Before later scoring, expand to 2, 4, 8 and 24 factors and 40, 160 and 320 updates. Both selected four factors, compressing 4,950 off-diagonal entries to 400 latent coordinates. Self-reconstruction selected 320 updates and shrinkage selected 160. Early standardized QLIKE was 0.70478 versus 0.65995, respectively. The primary VAE comparison uses shrinkage. Its matched deterministic control independently favored the same rank and schedule. These early scores exclude the common volatility log term included in the later tables.

### Later development results

| Model | QLIKE ↓ | Pair MSE ↓ | Standardized RMS | Low / middle / top | Hedge RMS bp | Annual net | Volatility | Sharpe | Portfolio RMS |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Zero correlation | −5.87437 | 1.94333 | 1.060 | 1.377 / 1.065 / 0.172 | 348.66 | 13.67% | 11.45% | 1.157 | 5.730 |
| Constant correlation | −6.18606 | 1.85308 | 1.048 | 1.179 / 0.919 / 0.886 | 304.18 | 13.80% | 11.07% | 1.209 | 1.277 |
| Sample, 104 weeks | 62.05449 | 1.84527 | 8.407 | 0.202 / 1.004 / 0.998 | 1587.07 | 13.73% | 10.85% | 1.226 | 1.186 |
| LW104 | −5.77170 | 1.84663 | 1.429 | 0.517 / 1.010 / 0.939 | 332.10 | 13.70% | 10.87% | 1.222 | 1.274 |
| Four-factor PCA | −6.23566 | 1.84428 | 1.164 | 0.942 / 0.911 / 1.004 | 290.79 | 13.49% | 10.89% | 1.183 | 1.193 |
| Self AE | −6.25169 | 1.84388 | 1.140 | 0.963 / 0.911 / 0.997 | 290.50 | 13.48% | 10.88% | 1.200 | 1.193 |
| Self VAE | −6.25125 | 1.84377 | 1.141 | 0.962 / 0.910 / 0.998 | 290.51 | 13.48% | 10.88% | 1.200 | 1.192 |
| Shrinkage AE | −6.28011 | 1.84448 | 1.076 | 1.026 / 0.932 / 0.933 | 290.01 | 13.51% | 10.88% | 1.203 | 1.275 |
| Shrinkage VAE | −6.28032 | 1.84412 | 1.075 | 1.028 / 0.932 / 0.933 | 289.99 | 13.51% | 10.88% | 1.204 | 1.275 |
| Sector-adjusted multiscale | −6.32616 | 1.84271 | 1.031 | 0.916 / 1.000 / 0.843 | 280.62 | 13.37% | 10.85% | 1.193 | 1.301 |
| Sector-adjusted with HAR | −6.34560 | 1.83687 | 1.011 | 0.940 / 1.028 / 0.869 | 280.62 | — | — | — | — |

The last row is matrix-only. The raw sample was positive definite but its median condition number was about 245,047. With 104 returns for 100 names, inverse-based losses were dominated by near-zero directions. The shrinkage VAE reduced the median condition number to 78. The sample comparison alone would greatly exaggerate the case for neural learning.

| VAE vs comparator | QLIKE gain [paired 95% interval] | Annual net gain in bp [paired 95% interval] |
|---|---|---|
| Shrinkage vs matched AE | +0.000203 [−0.000664, +0.001098] | +0.25 [−0.50, +0.99] |
| Shrinkage vs four-factor PCA | +0.04465 [+0.02652, +0.06226] | +1.95 [−10.07, +13.35] |
| Shrinkage vs LW104 | +0.50862 [+0.41546, +0.60946] | −18.71 [−48.56, +11.96] |
| Shrinkage vs sector-adjusted | −0.04584 [−0.06920, −0.02554] | +14.24 [−65.65, +94.61] |
| Self vs matched AE | −0.000438 [−0.000964, +0.000056] | +0.35 [−0.25, +0.91] |

Both primary Holm-adjusted p-values were 1.00. The shrinkage VAE beat PCA on QLIKE in six of six years and lost to sector-adjusted in six of six. Its gain versus sector-adjusted with HAR was −0.06529 [−0.09601, −0.03751]. Posterior standard deviations averaged 0.0035 for self and 0.0069 for shrinkage across annual seed fits. The small posterior spread and near-identical deterministic results suggest little benefit from latent sampling under this KL weight. This is a direct matrix reconstruction test of Option B. It shows useful compression but gives no evidence that stochastic training helped.

[Selection grid](results/trials/direct_matrix_v1/vae_early.csv) · [Seed checks](results/trials/direct_matrix_v1/vae_diagnostics.csv) · [Matrix results](results/trials/direct_matrix_v1/vae_matrix.csv) · [Trading](results/trials/direct_matrix_v1/vae_performance.csv) · [Paired tests](results/trials/direct_matrix_v1/vae_paired.csv)

## Option A — paused after early diffusion validation

Condition on the sample correlation. Corrupt the 4,950 unique entries of the difference between the target and the sample, scaled by ten, with Gaussian noise on a cosine schedule. Predict the clean difference. The prior network learns a convex combination of the sample, normalized square root, four-factor reconstruction, constant correlation and identity. A time-dependent network uses the noisy matrix residual and sample information to adjust this prediction. The matched control trains the same prior without corruption or the reverse correction. Generate four Gaussian starts per date, perform eight DDIM reverse transitions, reconstruct symmetric matrices with unit diagonal, floor eigenvalues below 0.001, renormalize, then average. The guard applies separately to each draw. Matrix-valued noise here can change individual entries freely, whereas the deterministic prior is restricted to combinations of valid correlation matrices.

| Target | Updates | Diffusion standardized QLIKE | Matched deterministic QLIKE | Draws triggering floor |
|---|---:|---:|---:|---:|
| LW104 | 320 | 1.41588 | 1.54388 | 0% |
| Sector-adjusted correlation | 40 | 0.79930 | 0.69140 | 75.0% |
| Sector-adjusted correlation | 160 | 0.77904 | 0.66762 | 96.6% |
| Sector-adjusted correlation | 320 | 0.77795 | 0.67806 | 86.2% |

These are early selection scores, before the volatility log term. The lowest diffusion loss used the sector-adjusted target at 320 updates. Its floor rates were 97.1% in 2008, 61.5% in 2011 and 100% in 2012. No matched control triggered the floor. This threshold includes small positive eigenvalues. The log does not distinguish negative from small positive values or quantify the size of the repair. It would be premature to interpret this as a failure of diffusion in general.

**Stop decision.** No late diffusion forecasts or trading comparisons were run. The automatically saved early choice is diagnostic only. Before restarting, use a symmetric matrix-log representation with a common input floor. Diffuse the log-matrix difference including the diagonal and map the clean prediction back with the matrix exponential and correlation normalization. Apply the same representation to the deterministic control. Verify round trips, conditioning, pre-repair minimum eigenvalues and change in Frobenius norm. Repeat the early screen in a new namespace before continuing. Retain the original results for comparison. Do not switch to the weaker target simply because it avoids the guard.

[Early diffusion results](results/trials/direct_matrix_v1/diffusion_early.csv) · [VAE code](scripts/covariance_matrix_vae.py) · [Evaluation](scripts/covariance_matrix_report.py) · [Diffusion code](scripts/covariance_matrix_diffusion.py)

### Commands run with the project Python environment

```powershell
python scripts/covariance_matrix_vae.py --matched early
python scripts/covariance_matrix_vae.py --matched late
python scripts/covariance_matrix_report.py --matched vae
python scripts/covariance_matrix_diffusion.py --matched early
```
