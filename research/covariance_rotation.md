# Broader tests of neural covariance forecasting

## Development protocol set before scoring the later years

The original residual experiment changed six eigenvalues. This study asks whether a model that can change the orientation of the residual covariance can improve on both a strong starting estimate and a conventional learner with the same inputs. These dates have already been used for development. The new comparison does not provide independent confirmation.

**Starting estimate.** Use the verified sector-adjusted multiscale covariance from the corrected residual trial. Keep the tracking portfolio's market covariance and variance unchanged. Whiten by the initial Cholesky factor L and separate the market exposure in whitened space. In its orthogonal complement diagonalize the trailing 104 weekly second moments with exponential weights of half-life 26 weeks. Denote these 99 orthonormal columns by U. Predict scale s for each and return

    C_new = C_start + L U diag(s − 1) U' L'

The model can change all 99 residual scales in this moving basis. It can rotate eigenvectors of the original covariance. The basis is chosen by trailing data, so the networks cannot learn arbitrary rotations. Positive scales guarantee positive definiteness. The primary test allows changes to stock variances. A secondary calculation restores the starting diagonal by congruence to isolate correlation performance. That secondary normalization can also change market exposures.

**Information.** Each direction uses the same 17 sign-invariant features. These include the trailing eigenvalue, loading size, concentration, sector clustering, volatility, and recent energy, peak share and overall residual energy over 4, 13, 52 and 104 weeks. Scale inputs on 2004 only, clip to ±5 standard deviations. Training begins in 2004. At each annual refit use labels completed by the first signal. The earlier multiscale benchmark was itself designed using development data. Early scores are tuning evidence only.

**Estimators.** Learn the second moment of the next projected whitened return. Scalar QLIKE differences summed over directions and divided by 100 equal full matrix QLIKE differences. Verify that identity numerically and check the market projection. The baseline s = 1 leaves the original covariance untouched.

- Linear predictor of bounded log variance and a two-hidden-layer network of width 32 trained on QLIKE. Both use 1.25 tanh on output log variance.
- Boosted trees using gamma deviance on squared projected returns. Its model-dependent terms match QLIKE. Test 4 and 12 leaves, 20 and 80 boosting rounds, learning rate 0.05, minimum leaf size 250, L2 penalty 10 and the same log variance bounds.
- A conditional two-component zero-mean Gaussian mixture trained by likelihood. The network predicts total variance, tail probability and component variance ratio.
- The identical mixture network trained by diffusion denoising. Draw t uniformly from zero to one, set a = cos²(πt/2) and corrupt y to z = √a y + √(1−a) ε with standard Gaussian ε. Each conditional component of variance v becomes Gaussian with variance av + 1−a. Predict noise as √(1−a) z times the posterior mean reciprocal noisy variance. Train by squared noise error. This is a restricted conditional diffusion score model with an analytic clean second moment. There is no Monte Carlo reverse sampling error. It tests the training objective within a tractable family. It does not test a general joint diffusion generator over 100 stocks.

Use identical batches of 1,024 observations, AdamW at 0.003 and five seeds for the differentiable models. Compare 32, 128 and 512 updates. Average forecasts across seeds before scoring. Each method has the same choices of 1/8, 1/4, 1/2 and full correction. An endpoint optimum remains a limitation of this finite study.

**Decision rule.** Select settings on pooled 2006–2012 walk-forward QLIKE. Compare the best early neural model against the strongest early conventional choice among unchanged, linear and boosted trees. Keep the unchanged benchmark visible. Carry all models to 2013 through October 26, 2018 for transparent comparisons. Use paired circular blocks of 12 weeks with 4,000 draws and 8- and 26-week sensitivities. Adjust three neural-versus-selected-control tests with Holm within each primary metric. The diffusion-versus-likelihood contrast isolates the training objective. Report secondary losses, hedge errors, calibration, seed and window sensitivity. Economic comparisons use the rebuilt total-return alpha, identical costs and constraints, with no retuning. No assignment holdout evaluation.

**Interpretation.** A reliable gain over the unchanged estimate alone demonstrates the value of a correction. A neural-specific claim also requires an advantage over a conventional model with the same information. Small or imprecise differences do not establish a universal performance ceiling.

## Results on 304 later development weeks

The strongest early conventional choice was linear (+0.007046 QLIKE gain) and the strongest early neural choice was diffusion (+0.006957), followed by likelihood (+0.006659) and direct QLIKE (+0.004138). The tree lost 0.002136. All differentiable models selected half strength. Linear selected 512 updates and the networks selected 32. At 512 updates and half strength the three networks all lost to the unchanged estimate in early validation. Longer training clearly did not resolve generalization. The tree chose four leaves, 20 rounds and one-eighth strength.

| Model | QLIKE ↓ | Pair MSE ↓ | Standardized RMS | Low 25 | Middle 74 | Top | Hedge RMS bp ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero correlation | −5.87437 | 1.94333 | 1.060 | 1.377 | 1.065 | 0.172 | 348.66 |
| Constant correlation | −6.18606 | 1.85308 | 1.048 | 1.179 | 0.919 | 0.886 | 304.18 |
| Multiscale | −6.32080 | 1.84518 | 1.033 | 0.915 | 0.999 | 0.839 | 281.05 |
| Sector-adjusted multiscale | −6.32616 | 1.84271 | 1.031 | 0.916 | 1.000 | 0.843 | 280.62 |
| Boosted trees | −6.32771 | 1.84272 | 1.027 | 0.921 | 1.003 | 0.843 | 280.58 |
| Linear | **−6.33474** | 1.84286 | 1.002 | 0.963 | 1.020 | 0.843 | 280.27 |
| Direct network | −6.33464 | 1.84291 | 0.999 | 0.965 | 1.023 | 0.843 | 280.40 |
| Likelihood network | −6.33374 | 1.84293 | 0.980 | 0.980 | 1.043 | 0.843 | 280.35 |
| Diffusion | −6.32997 | 1.84302 | 0.963 | 1.017 | 1.056 | 0.843 | 280.27 |

Standardized RMS measures realized risk relative to predicted risk across the whole matrix. The three common-basis columns are forecast over realized RMS in the LW104 eigenbasis. One is ideal. The low directions improved appreciably while the top direction remained underpredicted. Pair MSE worsened slightly. The linear hedge MSE improvement over sector-adjusted was 0.246% [0.041%, 0.449%], only 0.35 bp of weekly hedge RMS. The direct network's improvement was 0.158% [−0.016%, 0.325%]. All matrices passed positive-definiteness checks.

### What is attributable to neural learning?

Paired 95% intervals use 12-week blocks. Positive gain means the candidate reduces QLIKE. The last column gives Holm-adjusted p-values for the three comparisons against linear.

| Candidate | Gain vs unchanged | Gain vs linear | Years beating linear | Adjusted p |
|---|---:|---:|---:|---:|
| Linear | +0.008581 [0.001430, 0.016048] | — | — | — |
| Direct network | +0.008489 [0.001814, 0.015664] | −0.000092 [−0.001611, 0.001597] | 1/6 | 1.000 |
| Likelihood network | +0.007588 [−0.000120, 0.015747] | −0.000993 [−0.004783, 0.002816] | 2/6 | 1.000 |
| Diffusion | +0.003812 [−0.006113, 0.014216] | −0.004769 [−0.010874, 0.001108] | 1/6 | 0.351 |

Both linear and direct neural corrections beat the unchanged model in each calendar year, including partial 2018. Gains across individual seeds were 0.00787–0.00906 and 0.00756–0.00821 respectively. Diffusion ranged from −0.00036 to +0.00390. The identical likelihood-trained mixture beat diffusion every year, by 0.003776 on average [0.001098, 0.006593]. This secondary comparison isolates the objective at the selected common schedule. It says little about a more expressive score network.

**How much upside remains compatible with these data?** A post hoc simultaneous one-sided 95% block bootstrap bound across the three neural alternatives puts maximum plausible gains over linear at 0.00149 for direct, 0.00273 for likelihood and 0.00110 for diffusion. The largest bound is 0.00293 using eight-week blocks and 0.00274 using 26. These are approximate limits conditional on the fitted paths, using the 95th percentile of the maximum standardized centered bootstrap error with reversed sign. They cover the three alternatives jointly within this study, not the full research history. The sample still allows small advantages. QLIKE has no automatic conversion to trading profits.

### Does the improvement survive a stronger volatility benchmark?

Restoring each stock's initial variance leaves positive gains of 0.00437 for linear, 0.00368 for direct, 0.00386 for likelihood and 0.00342 for diffusion. Variance restoration also changes implied market exposure, so this is a sensitivity rather than an additive decomposition.

Two **post hoc** tests use the earlier selected HAR multiplier based on trailing 1-, 4- and 13-week realized standardized risk. First, applying the same multiplier to the fixed-diagonal matrices removed the apparent gains. All four QLIKE intervals versus scaled sector-adjusted included zero. Ridge scaling gave a similar result. Second, to avoid penalizing models trained on a different target, regenerate HAR forecasts back to 2004 from completed weeks only, verify them against the existing 2008 onward forecasts, then refit the same settings and seeds on HAR-standardized responses. Allow individual variances to move again.

| HAR refit | QLIKE | Pair MSE | Standardized RMS | Low / middle / top | Gain vs linear and 95% interval |
|---|---:|---:|---:|---|---|
| Sector-adjusted | −6.345603 | 1.836867 | 1.011 | 0.940 / 1.028 / 0.869 | −0.001101 [−0.002827, 0.000582] |
| Linear | −6.346704 | 1.836860 | 0.999 | 0.972 / 1.032 / 0.869 | — |
| Direct | −6.346390 | 1.836893 | 0.999 | 0.974 / 1.031 / 0.869 | −0.000314 [−0.001073, 0.000500] |
| Likelihood | −6.345760 | 1.836975 | 0.984 | 0.983 / 1.050 / 0.869 | −0.000944 [−0.002587, 0.000935] |
| Diffusion | −6.344898 | 1.837008 | 0.985 | 0.982 / 1.050 / 0.869 | −0.001806 [−0.003274, −0.000296] |

The basic HAR upgrade to sector-adjusted multiscale alone gained 0.01945 QLIKE, more than twice the gain of the broader direct neural correction over unscaled sector-adjusted. With HAR in training, the gain over the scaled starting estimate shrinks to 0.00110 for linear and 0.00079 for direct. Both intervals include zero. The benchmark choice materially changes the headline. A common scalar leaves maximum-Sharpe weights invariant in exact arithmetic, though training against a scaled target can change subsequent relative forecasts.

[Early settings](results/trials/rotation_v1/lock.json) · [Tree search](results/trials/rotation_v1/tree_early.csv) · [Matrix diagnostics](results/trials/rotation_v1/summary.csv) · [Paired inference](results/trials/rotation_v1/pairs_q.csv) · [Seeds](results/trials/rotation_v1/seeds.csv) · [Simultaneous bounds](results/trials/rotation_v1/bounds.csv) · [HAR refits](results/trials/rotation_v1/har_refit.csv)

## Alpha correction and strategy replay

Both risk and alpha now use split-adjusted prices with distributions reinvested on the ex-date, the study's Ford adjustment and no cross-week price fill. The historical QCOM adjustment predates the alpha sample. The changed price series feeds technical indicators, FF5 fits, forward residual targets, eligibility, weekly model training and subsequent expanding calibration. The 104-week training rule and Elastic Net, random forest and XGBoost ensemble were unchanged. All 912 fits ran from scratch with zero forecast cache hits in 2,029 seconds of fitting. The development cutoff was October 26, 2018.

- The 981 × 495 returns panel matched risk data to 1e−12 including missingness. Independent share accounting reproduced all seven extreme gaps using the supplied distributions. This verifies consistent treatment, rather than an external audit of the vendor.
- There were 29,827 eligible stock-weeks compared with 29,835 previously. On the new eligible set, discrepancies over 1 bp fell from 1,850 to zero. The original review found 1,851 on its original sample. Independently refitting lagged 52-week FF5 regressions reproduced every eligible label within 1.7e−16.
- Mean weekly rank IC was 0.0100 [−0.0018, 0.0216]. The slope was 2.90 bp per cross-sectional score SD [−2.81, 8.72]. The prior readings were 0.0054 and 3.14 bp. The change in score quality remains uncertain. All following books use the corrected signal calibrated with completed observations only.
- Annual net means 52 times weekly arithmetic return after 10 bp per dollar traded. Weekly turnover includes initial purchases, exits and portfolio drift. Name and sector caps remain 2% and 25%. Risk is portfolio realized over predicted RMS. The alpha correction does not change matrix-only scores.

| Model | Annual net | Volatility | Sharpe | Turnover | Risk |
|---|---:|---:|---:|---:|---:|
| Zero correlation | 13.667% | 11.447% | 1.157 | 7.09% | 5.730 |
| Constant correlation | 13.802% | 11.072% | 1.209 | 13.04% | 1.277 |
| LW52 raw | 14.265% | 10.887% | 1.272 | 16.32% | 1.518 |
| Multiscale | 13.373% | 10.837% | 1.195 | 15.46% | 1.399 |
| Sector-adjusted | 13.367% | 10.851% | 1.193 | 19.73% | 1.301 |
| Original factor AE | 13.654% | 10.854% | 1.219 | 15.19% | 1.472 |
| Original factor VAE | 13.739% | 10.845% | 1.228 | 15.33% | 1.478 |
| Tuned factor AE | 13.714% | 10.840% | 1.226 | 15.29% | 1.436 |
| Tuned factor VAE | 13.670% | 10.814% | 1.225 | 15.39% | 1.325 |
| Six-direction linear | 13.383% | 10.848% | 1.195 | 19.68% | 1.299 |
| Six-direction AE | 13.357% | 10.848% | 1.193 | 19.77% | 1.301 |
| Six-direction VAE | 13.378% | 10.849% | 1.194 | 19.72% | 1.300 |
| Rotating linear | 13.354% | 10.854% | 1.192 | 19.67% | 1.297 |
| Rotating direct | 13.344% | 10.857% | 1.190 | 19.74% | 1.297 |
| Rotating likelihood | 13.353% | 10.859% | 1.191 | 19.79% | 1.295 |
| Rotating diffusion | 13.366% | 10.860% | 1.192 | 19.76% | 1.294 |
| Rotating trees | 13.364% | 10.851% | 1.193 | 19.73% | 1.300 |

**What changed.** The original factor VAE advantage over sector-adjusted multiscale fell from 69.79 to 37.14 bp annually [−32.78, 109.10]. It earned 8.53 bp [−14.72, 33.43] over its AE and −52.60 bp [−162.09, 71.85] against raw LW52. The tuned factor VAE earned −4.40 bp [−25.91, 17.30] versus its AE. The six-direction VAE earned −0.51 bp [−5.12, 3.50] versus linear. Active share averaged 0.287% and tracking error was 4.18 bp annually for that pair. Return and volatility equivalence survived all three block lengths.

**Broader test.** Relative to rotating linear, the direct network earned −0.99 bp [−4.61, 2.20], likelihood −0.08 bp [−4.96, 4.54] and diffusion +1.24 bp [−4.04, 6.47]. Versus leaving sector-adjusted unchanged, diffusion earned −0.12 bp [−11.07, 10.66]. All three 90% intervals against linear fell within the earlier ±25 bp net and ±10 bp volatility margins at 8, 12 and 26 weeks. These are individual equivalence checks. The study measured no reliable incremental trading advantage. The table covers the locked rotation models. HAR refitting was a secondary matrix-only sensitivity.

**Scope.** We can detect forecast improvements and reproduce most of the gains with a small conventional learner. We have stronger evidence against a large neural advantage in this strategy. The repeated use of development years, uncertain alpha, fixed exposure construction, short neural schedules, constrained scalar diffusion family and one trading rule limit generalization. A joint nonlinear generator remains untested. The best next evidence would be an independent evaluation of frozen choices after review. The assignment window remains untouched.

[Corrected alpha diagnostics](results/headroom/total_alpha_v1/alpha_check.csv) · [Reinvestment checks](results/headroom/total_alpha_v1/reinvestment.csv) · [Corrected performance](results/trials/residual_107e4456353c/trading_total_v1/performance.csv) · [Paired trading tests](results/trials/residual_107e4456353c/trading_total_v1/inference.csv) · [Position overlap](results/trials/residual_107e4456353c/trading_total_v1/review_overlap.csv) · [Rotating performance](results/trials/rotation_v1/trading_total_v1/summary.csv) · [Rotating comparisons](results/trials/rotation_v1/pairs_net.csv)

## Reproduction

From the project root with the existing project environment and matched development inputs from [the corrected trials](covariance_trials.md), run the following. Keep existing frozen settings and results together. Use a fresh output namespace for changes to inputs, settings or code. The alpha check uses the historical price-only panel solely to identify changed observations.

```powershell
python scripts/covariance_alpha.py --matched --prepare
python scripts/covariance_rotate.py --matched prepare
python scripts/covariance_rotate.py --matched early
python scripts/covariance_rotation_tree.py --matched early
python scripts/covariance_rotation_tree.py --matched late
python scripts/covariance_rotate.py --matched late
python scripts/covariance_rotation_report.py --matched
python scripts/covariance_rotation_bounds.py --matched
python scripts/covariance_rotation_calibrated.py --matched
python scripts/covariance_total_replay.py --matched
```
