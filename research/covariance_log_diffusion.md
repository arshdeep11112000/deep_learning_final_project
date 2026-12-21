# Matrix diffusion in logarithmic coordinates

## What changed

The [first direct matrix experiment](covariance_matrix_experiments.md) needed an eigenvalue floor on 86.2% of the selected model's validation draws. This restart uses a separate cache. It preserves the original changing universe, development cutoff, training windows, candidate targets, seed schedule and optimizer. The [total-return alpha](covariance_rotation.md) is used only for trading.

For each signal, compute the sample correlation of the last 104 weekly returns. This is the sample covariance of standardized returns. The network sees only statistics and matrix filters of this sample. For each input and teacher matrix, apply the natural logarithm to its eigenvalues and recombine with its eigenvectors. The 5,050 unique entries include the diagonal. Divide diagonal entries by √2 so that squared Euclidean distance is half the squared Frobenius distance between symmetric log matrices.

Train the conditional model to recover the difference between the teacher and sample in these coordinates, scaled by ten. A shared network combines five log matrices derived from the sample, its normalized square root, four-factor approximation with unit diagonal, constant correlation and identity. A second network adjusts the estimate using the noisy difference, time and summary statistics. Training corrupts the difference with Gaussian noise on a cosine schedule. At inference, start from four independent Gaussian draws, run eight DDIM reverse transitions, add the decoded correction to the log sample, exponentiate the symmetric matrix, then normalize to unit diagonal. Average the resulting correlation matrices across draws and seeds. No output clipping or eigenvalue repair is used.

Two controls distinguish the source of performance. The matched deterministic network learns the same mixture directly without the noisy branch. The second control uses the trained diffusion model's own mixture with reverse sampling switched off. The first compares training pipelines. The second isolates what the reverse path adds for a fixed fit. The diffusion branch has additional parameters. Both share a restricted five-filter representation, so the results do not cover arbitrary diffusion architectures.

## Validation before later scoring

Maximum sample log–exp round-trip entry error was 1.0 × 10⁻¹⁴. The largest sample Frobenius error was 4.1 × 10⁻¹³. The 10⁻⁸ input safeguard never activated, including on the teacher matrices. The minimum sample eigenvalue was 4.34 × 10⁻⁶. All 3,744 early diffusion draws cleared the old 0.001 output threshold before averaging. The smallest eigenvalue for the selected model was 0.1087, and its worst condition number was 318. The corresponding matched control had minimum 0.1221 and worst condition number 279.

| Teacher | Updates | Diffusion QLIKE ↓ | Deterministic QLIKE ↓ |
|---|---:|---:|---:|
| Ledoit–Wolf 104 | 40 | 1.012755 | 1.020491 |
| Ledoit–Wolf 104 | 160 | 1.096032 | 1.126434 |
| Ledoit–Wolf 104 | 320 | 1.056862 | 1.118263 |
| Sector-adjusted correlation | 40 | 0.675541 | 0.676491 |
| Sector-adjusted correlation | 160 | 0.670876 | 0.662525 |
| Sector-adjusted correlation | 320 | 0.675084 | 0.666530 |

Both selected the sector-adjusted teacher and 160 updates. Selection used mean standardized annual validation QLIKE in 2008, 2011 and 2012, seed 42. The early score omits the common volatility log term included in later tables. The early screen is exploratory. The teacher itself was developed using historical data. The later development years have been used repeatedly in this project.

The frozen comparison uses annual refits with expanding data since 2002 and seeds 42, 1 and 2. Inputs use completed histories. Forecasts cover 304 holding weeks from January 2013 through October 26, 2018. Stock volatility comes from the trailing 52 weeks. The sector teacher comparison uses its correlation with the same volatilities. Also report the full sector-adjusted benchmark and its HAR volatility calibration. The latter is matrix-only since its common scale does not change maximum-Sharpe weights in exact arithmetic.

## Results on later development weeks

All 3,648 diffusion draws cleared the old threshold. The smallest eigenvalue was 0.1146 and worst condition number was 277. Across 912 deterministic predictions the corresponding figures were 0.1208 and 257. All ensemble correlation matrices passed symmetry, unit diagonal and positive-definiteness checks. The early screen and later fits took about 194 and 235 seconds inside the experiment script, respectively, plus 54 seconds for evaluation and process startup overhead separately.

| Forecast | QLIKE ↓ | Pair MSE ↓ | Standardized RMS | Low 25 | Middle 74 | Top | Hedge RMS bp ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero correlation | −5.87437 | 1.94333 | 1.060 | 1.377 | 1.065 | 0.172 | 348.66 |
| Constant correlation | −6.18606 | 1.85308 | 1.048 | 1.179 | 0.919 | 0.886 | 304.18 |
| Sample | 62.05449 | 1.84527 | 8.407 | 0.202 | 1.004 | 0.998 | 1587.07 |
| Ledoit–Wolf 104 | −5.77170 | 1.84663 | 1.429 | 0.517 | 1.010 | 0.939 | 332.10 |
| Shrinkage VAE | −6.28032 | 1.84412 | 1.075 | 1.028 | 0.932 | 0.933 | 289.99 |
| Log diffusion | −6.29037 | 1.85781 | 0.995 | 0.932 | 1.029 | 0.758 | 291.14 |
| Diffusion without reverse sampling | −6.29272 | 1.85737 | 0.995 | 0.927 | 1.028 | 0.762 | 290.54 |
| Matched deterministic | −6.29323 | 1.85710 | 0.994 | 0.929 | 1.027 | 0.763 | 290.20 |
| Sector teacher with common stock volatility | −6.31959 | 1.84285 | 1.035 | 0.916 | 0.997 | 0.842 | 280.88 |
| Sector-adjusted multiscale | −6.32616 | 1.84271 | 1.031 | 0.916 | 1.000 | 0.843 | 280.62 |
| Sector-adjusted with HAR | −6.34560 | 1.83687 | 1.011 | 0.940 | 1.028 | 0.869 | 280.62 |

Standardized RMS measures realized risk relative to forecast risk across all directions. Low, middle and top give forecast over realized RMS in a common Ledoit–Wolf 104 eigenbasis. One is ideal. Diffusion's aggregate calibration looks accurate, yet it predicts only 76% of the realized RMS in the largest direction. Its pair error also exceeds the raw sample's. The sample has a median condition number around 245,000, which explains why inverse-sensitive QLIKE is so extreme.

### Portfolio comparison

Annual arithmetic returns are net of 10 bp per dollar traded. The corrected alpha signal, maximum-Sharpe rule, 2% name and 25% sector caps and drift-adjusted weekly turnover are common. Portfolio risk is realized over predicted RMS.

| Model | Annual net | Annual vol | Sharpe | Weekly turnover | Portfolio risk |
|---|---:|---:|---:|---:|---:|
| Zero correlation | 13.667% | 11.447% | 1.157 | 7.09% | 5.730 |
| Constant correlation | 13.802% | 11.072% | 1.209 | 13.04% | 1.277 |
| Sample | 13.726% | 10.850% | 1.226 | 16.51% | 1.186 |
| Ledoit–Wolf 104 | 13.697% | 10.869% | 1.222 | 16.47% | 1.274 |
| Shrinkage VAE | 13.510% | 10.876% | 1.204 | 15.95% | 1.275 |
| Log diffusion | 13.159% | 10.838% | 1.176 | 17.35% | 1.505 |
| Diffusion without reverse sampling | 13.265% | 10.842% | 1.185 | 16.17% | 1.498 |
| Matched deterministic | 13.272% | 10.840% | 1.186 | 16.17% | 1.494 |
| Sector teacher with common stock volatility | 13.350% | 10.830% | 1.194 | 18.65% | 1.317 |
| Sector-adjusted multiscale | 13.367% | 10.851% | 1.193 | 19.73% | 1.301 |

### Paired uncertainty

Positive gains favor diffusion. Intervals are pointwise 95% paired circular bootstrap intervals over weeks, with 4,000 draws and 12-week blocks. The two primary tests compare diffusion against its deterministic control. Other contrasts are exploratory.

| Comparator | QLIKE gain [95% interval] | Annual net gain in bp [95% interval] |
|---|---|---|
| Matched deterministic | −0.002854 [−0.004036, −0.001695] | −11.23 [−23.78, +1.46] |
| Same fit without reverse sampling | −0.002347 [−0.003612, −0.001131] | −10.60 [−23.58, +2.48] |
| Sector teacher with common stock volatility | −0.029215 [−0.041280, −0.016417] | −19.03 [−104.54, +66.01] |
| Sector-adjusted multiscale | −0.035782 [−0.047255, −0.023475] | −20.81 [−110.05, +70.59] |
| Sector-adjusted with HAR | −0.055229 [−0.074954, −0.034443] | — |
| Shrinkage VAE | +0.010056 [−0.007249, +0.028550] | −35.05 [−92.28, +20.29] |

**Forecasting.** Diffusion lost to the deterministic control in all six calendar years, including partial 2018. Holm-adjusted p = 0.00050. The 95% intervals also exclude zero at eight and 26 weeks. Pair MSE increased by 0.000703 [0.000097, 0.001483] and hedge MSE by 0.65% [0.32%, 1.00%]. The estimated QLIKE advantage over the VAE remains uncertain.

**Trading.** The primary net difference has Holm-adjusted p = 0.0815. Extra turnover costs account for approximately 6.14 bp of the 11.23 bp annual shortfall. Annual volatility changed by −0.23 bp [−2.39, +1.76]. The 90% net interval [−21.65, −0.55] and volatility interval [−2.06, +1.43] fit inside the study's ±25 bp and ±10 bp equivalence margins. Both margins also held at eight and 26 weeks. A smaller economically relevant penalty remains plausible. The zero-alpha sensitivity gave −20.24 bp net [−33.14, −8.10], so the trading conclusion depends on the signal.

**Decision.** The logarithmic representation resolved the numerical failure. There is no advantage to reverse sampling in this implementation. Four draws per seed leave Monte Carlo error, so the comparison cannot distinguish finite sampling error from a weaker learned distribution. The diffusion model sees less information than its sector-adjusted teacher. It cannot directly observe the teacher's sector labels or daily history. The matched control is the appropriate comparison for isolating the method. Large-sample generalization, all diffusion architectures and untested strategies remain open. Keep the conventional benchmark and report the negative neural result. The assignment holdout was not evaluated.

## Artifacts and reproduction

[Screen](results/trials/direct_matrix_v1/log_v1/early.csv) · [Selection](results/trials/direct_matrix_v1/log_v1/selection.json) · [Later diagnostics](results/trials/direct_matrix_v1/log_v1/late.csv) · [Matrix calibration](results/trials/direct_matrix_v1/log_v1/log_matrix.csv) · [Weekly results](results/trials/direct_matrix_v1/log_v1/log_weekly.csv) · [Portfolio results](results/trials/direct_matrix_v1/log_v1/log_performance.csv) · [Paired tests](results/trials/direct_matrix_v1/log_v1/log_paired.csv)

From the project root with the existing matched VAE study and corrected alpha cache, use the project environment. Keep the earlier entrywise run separate.

```powershell
python scripts/covariance_matrix_log.py --matched early
python scripts/covariance_matrix_log.py --matched late
python scripts/covariance_matrix_report.py --matched log
```
