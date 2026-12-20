# Neural covariance trials

**Update** — The trading results below predate the total-return alpha correction. Use the [corrected trading comparison](covariance_rotation.md) for decisions. Run the baseline trading stage before statistics, or use the combined replay documented there.

**Experiments 1–3 complete on development data.** The corrected residual run is `residual_107e4456353c`. The earlier run `residual_e1616afa630c` remains invalid and excluded. The assignment evaluation is pending review.

Development data end October 26, 2018. These follow-up experiments address the [adequacy audit](neural_adequacy_audit.md). The later development period informed the design. All results are exploratory. No assignment evaluation is included.

## Analysis rules

Use the matched rolling panel of 100 stocks. Keep the same 52-week marginal scales and next-week realized products. Compare per-stock QLIKE as the primary forecast loss. Lower is better. Use identical time blocks to compare forecasts, and pair the net performance of the corresponding portfolios. Average forecast matrices before optimization. Treat repeated seeds as a sensitivity check. All bootstrap inference conditions on fitted paths. The study does not estimate uncertainty from repeating the entire search.

For the two primary comparisons, take the lower pre-2013 validation loss of the residual AE and VAE versus the lower of identity and linear correction. Use the model choices and stopping epochs from earlier data, then compare five-seed forecast means on the 304 later weeks. Compare the same two models on annualized mean net return using calibrated alpha, original caps and weekly maximum Sharpe. Apply Holm adjustment across these two two-sided tests with centered 12-week circular block bootstrap errors. Report 8- and 26-week sensitivity and year omissions. All other comparisons, including the old factor VAE, are descriptive. Use the audit's proposed margins of 25 bp annual net return and 10 bp annual volatility, with 90% paired intervals required inside the respective margin for equivalence. These are research thresholds, not estimated preferences.

Screen 12 settings on 2008, 2011 and 2012 with two seeds. Confirm two finalists over 2006–2012 with five seeds. Refit each January using completed labels. Full-batch AdamW eliminates shuffle noise. Linear and constant models start at zero and train deterministically, so duplicate seeds are unnecessary. Select settings and epochs separately using average annual validation QLIKE. Check stopping boundaries and one further width and decay where applicable. Pre-2013 results are tuning diagnostics, especially since conventional starting parameters were previously selected on early data. Evaluate the final neural forecasts with seeds 42, 1, 2, 7 and 19. The original comparator averages its three available seeds.

## Experiment 1

The factor networks use the original 45 FF5 covariance features and learn a triangular transform on five systematic factors with full residual risk fixed. Initialize at identity. Check the efficient matrix-inverse formula and derivatives against direct Cholesky-equivalent scoring. The new schedule uses full batches, zero initialization of the output layer and a broader joint search, so changes from the older result cannot be attributed solely to epochs. The VAE selected 16 hidden units, 4 latent dimensions, 12 epochs, learning rate 0.003, decay 0.01 and KL weight 0.0001. The AE selected 64 hidden units, 8 latent dimensions, 24 epochs, learning rate 0.001 and decay 0.1. Both used expanding history. Training longer often hurt validation, notably in 2010.

| Model | QLIKE | Pair MSE | Standardized RMS | Low 25 | Middle 74 | Top |
|---|---:|---:|---:|---:|---:|---:|
| Zero correlation | −5.87437 | 1.94333 | 1.060 | 1.377 | 1.065 | 0.172 |
| Constant correlation | −6.18606 | 1.85308 | 1.048 | 1.179 | 0.919 | 0.886 |
| Learned constant transform | −6.30373 | 1.85066 | 1.051 | 0.904 | 0.991 | 0.862 |
| Linear transform | −6.28887 | 1.84429 | 1.100 | 0.859 | 0.962 | 0.940 |
| Factor AE | −6.30537 | 1.85113 | 1.045 | 0.910 | 0.994 | 0.853 |
| Factor VAE | −6.29618 | 1.84642 | 1.079 | 0.877 | 0.974 | 0.909 |
| Sector-adjusted multiscale | −6.32616 | 1.84271 | 1.031 | 0.916 | 1.000 | 0.843 |

The last three columns compare predicted to realized RMS in the same LW104 eigenvectors. VAE minus AE QLIKE was +0.00918 [0.00224,0.01656]. Against the deterministic network using the VAE settings it was +0.00248. Freezing the VAE state at its training mean improved QLIKE by 0.00039. Averaging 16 posterior draws improved it by 0.00258. Removing KL improved it by 0.00029 and using fixed Gaussian noise improved it by 0.00032. None closed the gap to sector-adjusted multiscale. These are mechanism checks, not a new selection round.

## Experiment 2 design

### Audit finding before the trading test

The intended design below requires exact recovery at zero. The first implementation divided each adjusted matrix by its own marginal standard deviations, setting the diagonal to one. The stock beta correction changes marginal variances in common 52-week units. On 304 weeks the starting marginal standard deviations ranged from 0.90755 to 1.17912 with mean absolute departure 0.01749. On the 2006–2012 validation years, equal-year standardized QLIKE was 0.560998 for the original starting matrix and 0.565893 for the normalized version. The previous linear score of 0.565606 beat only the latter. On later weeks the original scored −6.326156, the normalized zero correction −6.319589 and the affected VAE −6.319515. The normalization accounts for nearly all the apparent loss against the original. These diagnostic figures are not a valid ranking of learned corrections.

The rerun scales each row and column of adjusted matrix A by the square root of B_ii divided by A_ii, where B is the starting forecast. The inverse scale enters both terms of the fast loss. All 930 zero-correction matrices reproduced B exactly in training precision. Maximum absolute difference from double-precision dense QLIKE was below 0.000001. Nonzero adjustments passed gradient, diagonal and dense loss checks. Synthetic checks, search, model selection and forecasts ran again in a new directory. The identity score improved after the fix, but the linear model also improved and retained its validation lead.

### Intended specification

Use the same sector-adjusted multiscale covariance for every candidate. Regenerate missing early stock beta corrections each year from completed weeks beginning in 2003 and verify the later values against the cache. Start residual learning in 2004. In common standardized units, remove the market component and rescale the four largest and two smallest positive residual eigenvalues by exp(2 tanh(output)), retaining the remaining directions. This is a positive congruence on the residual subspace. Add the unchanged market block and restore the benchmark diagonal. Zero output exactly recovers the starting matrix. This test cannot rotate eigenvectors arbitrarily.

For each direction, supply eigenvalue, concentration, sector alignment, volatility and projected residual variance and correlation features over 13, 52 and 104 weeks. Scale features with 2004 only. The shared nonlinear encoder and linear control receive identical inputs and use the same bounded output transform. A separate synthetic test replaces one feature with independent Gaussian data. Under a strong nonlinear absolute-value response, QLIKE gains were 0.09761 AE, 0.09712 VAE and 0.02467 linear. Under a zero response the AE lost 0.00135 and the other two were indistinguishable from zero. This is a detection check under one simulated path, not a power analysis.

## Experiment 2 results

Validation QLIKE over 2006–2012, omitting the common scale term, was 0.560752 linear, 0.560930 VAE, 0.560998 unchanged and 0.561395 AE. This fixed the VAE and linear comparison before later scoring. All selected fits used expanding training histories. The VAE used width 32, latent dimension 2, learning rate 0.01, KL weight 0.001 and six epochs. The AE used width 8, latent dimension 4, learning rate 0.003 and 12 epochs. The linear control trained for six epochs at 0.001.

| Later development model | QLIKE | Pair MSE | Standardized RMS | Low 25 | Middle 74 | Top |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged sector-adjusted multiscale | −6.326156 | 1.842708 | 1.0308 | 0.9163 | 0.9999 | 0.8426 |
| Linear correction | −6.325661 | 1.842626 | 1.0288 | 0.9203 | 0.9989 | 0.8432 |
| Deterministic AE | −6.325833 | 1.842777 | 1.0304 | 0.9174 | 0.9999 | 0.8421 |
| VAE | −6.326044 | 1.842720 | 1.0301 | 0.9176 | 0.9995 | 0.8428 |

The zero and constant correlation controls in experiment 1 apply unchanged. On 304 weeks the VAE gained 0.000383 QLIKE [−0.000184, 0.000865] over linear, Holm-adjusted p = 0.277. Against the AE the gain was 0.000211 [−0.000016, 0.000440]. Against unchanged it was −0.000112 [−0.000384, 0.000159]. Freezing the latent state improved QLIKE by 0.000066, with the interval spanning zero. Across individual seeds the VAE's gains against unchanged ranged from −0.000410 to +0.000087. Pair MSE rose 0.000094 versus linear. Independently computed stock hedge RMS fell from 280.619 to 280.585 bp versus unchanged. The paired hedge MSE gain of 0.024% [0.004%, 0.047%] is small even though the pointwise interval excludes zero. Linear achieved 280.582 bp. All saved seed and ensemble diagonals matched the reference.

## Experiment 3 results

Keep the updated forward-residual ensemble, 52-week warm-up, signed expanding alpha conversion, current eligible names, 2% name cap, 25% sector cap, drift and 10 bp one-way fee. Annual net is 52 times mean weekly net return. Volatility uses annualized sample standard deviation. Portfolio standardized risk is RMS gross return divided week by week by forecast standard deviation. Ensemble portfolios use the mean matrix before optimization. Individual seed runs use calibrated alpha and the no-alpha sensitivity uses ensemble matrices. The original seed-42 portfolios reproduced the prior saved paths.

| Calibrated alpha | Annual net | Annual vol | Sharpe | Weekly turnover | Standardized risk |
|---|---:|---:|---:|---:|---:|
| Zero correlation | 13.610% | 11.433% | 1.154 | 7.02% | 5.726 |
| Constant correlation | 13.658% | 11.066% | 1.196 | 12.67% | 1.282 |
| LW52 raw | 14.221% | 10.827% | 1.275 | 16.31% | 1.514 |
| Sector-adjusted multiscale | 12.982% | 10.851% | 1.158 | 19.98% | 1.307 |
| Original factor AE | 13.599% | 10.827% | 1.217 | 15.51% | 1.475 |
| Original factor VAE | 13.680% | 10.829% | 1.225 | 15.51% | 1.482 |
| Tuned factor AE | 13.639% | 10.838% | 1.220 | 15.52% | 1.443 |
| Tuned factor VAE | 13.582% | 10.824% | 1.216 | 15.59% | 1.334 |
| Residual linear | 13.002% | 10.845% | 1.160 | 19.96% | 1.305 |
| Residual AE | 12.990% | 10.848% | 1.159 | 20.04% | 1.307 |
| Residual VAE | 12.995% | 10.849% | 1.159 | 19.99% | 1.307 |

**Primary trading comparison.** Residual VAE minus linear was −0.72 bp annual net [−4.49, 2.92] at 95%, Holm-adjusted p = 0.682. The 90% interval [−3.75, 2.24] fell inside ±25 bp. Annual volatility changed by +0.37 bp with 90% interval [0.01, 0.75], inside ±10 bp. Equivalence held at 8, 12 and 26 week blocks. Removing any one year gave net gaps between −1.21 and +0.12 bp. After the alpha warm-up the gap was −0.93 bp [−4.39, 2.48] at 90%. Zero alpha gave +0.10 bp [−3.49, 3.88]. The VAE earned +1.27 bp [−1.63, 4.69] versus unchanged and +0.53 bp [−1.66, 2.85] versus AE at 95%.

**Original favorable result.** The three-seed factor VAE earned 69.79 bp more than sector-adjusted multiscale [3.18, 138.72] at 95%, including 23.29 bp in fee savings. It gained 8.09 bp [−15.22, 31.01] over its matched AE and lost 54.05 bp [−182.67, 81.32] against LW52. The 69.79 bp comparison is secondary and reuses prior dates. Excluding warm-up, even its 90% interval includes zero. The tuned factor VAE lost 5.70 bp [−28.17, 16.83] versus its AE. That pair narrowly passed the 90% return equivalence test with 12-week blocks but failed with eight. Do not generalize residual equivalence to every model.

**Precision and scope.** Simulating 104 weeks by resampling development blocks gives approximate 90% net-return interval half-widths of 5 bp for residual VAE versus linear, 33 bp for tuned factor VAE versus AE and 93 bp for original factor VAE versus sector-adjusted multiscale. These are illustrative under historical dependence. Future regime changes could widen them. The evidence supports little incremental trading value for this residual correction in the tested strategy. It cannot establish that all neural architectures or alpha models are equivalent.

## Reproduction and artifacts

Run the following scripts from the project root with the existing Python environment. Each command uses the matched development panel. Keep the three searches in separate processes. Reuse the unaffected factor checkpoint folder from experiment 1.

```powershell
python scripts/covariance_synthetic.py --matched
python scripts/covariance_residual_search.py --matched linear
python scripts/covariance_residual_search.py --matched ae
python scripts/covariance_residual_search.py --matched vae
python scripts/covariance_residual_lock.py --matched
python scripts/covariance_trial_verify.py --matched
python scripts/covariance_trial_trade.py --matched old
python scripts/covariance_trial_trade.py --matched factor
python scripts/covariance_trial_trade.py --matched residual
python scripts/covariance_trial_statistics.py --matched
```

[Forecast diagnostics](results/trials/residual_107e4456353c/summary.csv) · [Seed checks](results/trials/residual_107e4456353c/seed_checks.csv) · [Trading metrics](results/trials/residual_107e4456353c/historical_price_only/performance.csv) · [Paired inference](results/trials/residual_107e4456353c/historical_price_only/inference.csv) · [Precision](results/trials/residual_107e4456353c/historical_price_only/precision.csv)
