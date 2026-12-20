# Covariance forecast evaluation

See [direct matrix experiments](covariance_matrix_experiments.md) for Option B and the original Option A validation stop. The [log-matrix diffusion restart](covariance_log_diffusion.md) completed Option A development scoring and trading with no output repair. Keep the original entrywise screen and earlier scalar diffusion experiment separate.

**Current results** — [Total-return alpha, residual rotations and diffusion](covariance_rotation.md). This supersedes all price-only alpha trading numbers below. Use the corrected total-return signal in `headroom/total_alpha_v1` and books in `trading_total_v1`. The old price series is for discrepancy checks only. Alpha-independent matrix results remain valid.

See the [development evidence review](covariance_evidence_review.md) for the full comparison, portfolio overlap, alpha return conventions and open issues before final evaluation.

See [neural covariance trials](covariance_trials.md) for the corrected residual normalization, updated factor experiments and matched trading equivalence tests. Exclude the superseded residual_e1616afa630c run.

See the [neural adequacy audit](neural_adequacy_audit.md) for archive verification, factor training curves, seed ensembles, limits on interpretation and proposed confirmatory experiments.

Run from the project root using the project environment and CPU PyTorch (tested with 2.16.0). The scripts also look in outputs/covariance_env for the isolated installation.

```powershell
python scripts/covariance_study.py prepare
python scripts/covariance_models.py
python scripts/covariance_vae.py search
python scripts/covariance_replay.py
python scripts/covariance_latent.py calibrate
python scripts/covariance_latent.py controls
python scripts/covariance_latent.py later
python scripts/covariance_latent.py report
```

## Residual correlations

Append `--residual` to each of the first four commands to prepare, benchmark, tune and replay FF5 residuals. The separate cache is under `outputs/covariance_study/residual`. For week t, subtract RF and the five realized factor returns multiplied by slopes estimated on the previous 52 weeks. Fit with an intercept and retain it in the residual return, as in the alpha target. The project regression requires 26 valid observations. Use distribution-corrected stock returns and the same compounded weekly factors throughout. Require 104 complete historical residuals before the liquidity ranking. Use trailing 52-week residual volatility for every estimator.

The extra exposure history leaves 930 snapshots and 878 annual walk-forward forecasts per model. The later comparison covers 304 weeks with an average of 99.4 common names per week versus the total-return experiment. Score each target against its own benchmarks. Differences in scale and membership preclude ranking targets by raw QLIKE.

## Matched total-return experiments

After building the total and residual panels and residual benchmarks, run the following from the project root. Outputs are under `outputs/covariance_study/matched/<panel hash>/objectives`. Use a fresh cache when changing the model or optimizer settings.

```powershell
python scripts/covariance_factor.py --matched
python scripts/covariance_variants.py --matched
python scripts/covariance_objectives.py --matched
python scripts/covariance_systematic.py --matched
python scripts/covariance_spectrum.py --matched
python scripts/covariance_compare.py --matched
```

All methods use total returns on the residual-eligible names, with identical 52-week marginal volatilities. FF5 uses 52-week betas, 104-week factor covariance and full residual covariance from 104-week LW correlations and 52-week residual volatilities. Long re-estimates both betas and the historical one-step residual series with up to 104 prior weeks and a 26-observation minimum. Cross uses the original betas and an empirical trailing 104-week factor–residual cross block. Whiten each side by its model covariance, halve singular values, cap at 0.95 and reverse the whitening to ensure positive definiteness. No future cross terms enter training.

Select the conventional model on 2008, 2011 and 2012 QLIKE. The same years select FactorScale from 0.1 to 1.5 in 0.1 steps and FixedShrink from 10% to 100% in ten-point steps. FactorScale multiplies the factor covariance before adding the full residual covariance and normalizing. FixedShrink blends 104-week sample correlation with identity. Long won the conventional comparison. FactorScale selected 0.6 and FixedShrink selected 50%.

For the matched objective comparison refit each January for the three earlier years and 2013–2018. Use 260 weekly examples, 12 epochs, AdamW at 0.001, weight decay 0.0001, batches of 52 and gradient norm clipping at one. This is a controlled comparison with a common schedule, separate from the earlier tuned training runs. Stock architectures retain their selected widths and KL weights. Direct minimizes next-week per-stock QLIKE using common standardized returns. Hybrid adds five times mean squared error against current LW104. Reconstruction uses that MSE alone. VAEs add their KL penalties. Training includes only outcomes available by the first signal date. Seed 42 is common to all models. Factor models also run seeds 1 and 2 for sensitivity.

The factor network uses 13-, 52- and 104-week factor covariance features and a four-dimensional latent state to adjust the 104-week Cholesky factor with a learned lower triangular matrix with positive diagonal. Exposures and full residual risk come from Long. Spectrum learns a positive multiplier on each half-shrunk eigenvalue from its size, rank, largest eigenvalue share and spectral concentration. It keeps the sample eigenvectors before correlation normalization. The summary reports 304 later development weeks and 76 nonoverlapping four-week blocks. Gains are reference loss minus candidate loss. The paired intervals are exploratory and unadjusted for multiple comparisons.

### Residual results

On the 304 later weeks, LW104 reduced QLIKE by 0.05130 (paired 95% interval 0.03596–0.06823) and off-diagonal error by 0.002525 (0.001679–0.003502) versus zero correlation. The pairwise VAE captured about 80% and 77% of those gains. Its loss minus LW104 was +0.01013 (−0.00014 to +0.01948) for QLIKE and +0.000581 (+0.000147 to +0.001043) for off-diagonal error. Neither VAE showed a clear advantage over its deterministic control. LW104 led on four-week QLIKE and in the earlier retrospective period as well.

The mean LW104 correlation was −0.00119 and the mean absolute correlation was 0.03871. Along the largest forecast-date LW104 eigenvector, predicted RMS divided by realized RMS was 0.449 for identity, 0.777 for the pairwise VAE and 0.861 for LW104. On the lowest 25 directions those ratios were 1.111, 1.037 and 0.895. A common correlation captured little of the improvement. The estimates support modeling residual dependence, with LW104 as a reference for future residual-risk experiments. They do not establish portfolio performance.

## Headroom and economic value

Run after matched forecasts. Files are in the matched cache's `headroom` directory. The oracles are hindsight diagnostics and must stay out of all tuning and predictive features.

```powershell
python scripts/covariance_oracles.py --matched
python scripts/covariance_oracle_checks.py --matched
python scripts/covariance_multiscale.py --matched
python scripts/covariance_economics.py --matched
python scripts/covariance_value.py economic --matched
python scripts/covariance_value.py compare --matched
python scripts/covariance_errors.py --matched
python scripts/covariance_encompass.py --matched
```

The prior is FactorScale. Update factor and residual second moments separately with 5, 20 or 60 daily observations using current exposures, weekly scaling by five and prior strengths of 5 and 100 daily observations respectively. Keep the systematic multiplier at 0.6 and normalize to correlation. Select the horizon and weight by pooled 2002–2012 weekly QLIKE over weights 0, 5%, 10%, 25%, 50% and 100%. The winner blends 25% of the 60-day update into the prior. Later development was previously inspected during method design. On 304 weeks the QLIKE improvement is 0.01383 and pairwise MSE improvement is 0.00560. The common-basis predicted/realized RMS ratios for the lowest 25, middle 74 and top direction are 0.915, 0.999 and 0.839. All matrices are positive definite.

For 291 common weeks, replace the historical update with the following 60 trading days starting after signal close (overlap) or after holding close (delayed). Use the same 25% blend. Also change the factor block, residual block or projected eigenvalues alone. Overlap embeds realized shocks. Delayed measures future persistence and is neither an achievable forecast nor a formal bound. Score gains use paired circular 12-week blocks with 4,000 draws. Overlapping windows may leave longer dependence.

Hedge each dollar stock position with the other names or their equal-weight basket. Test minimum variance fully invested with unrestricted, long-only and 150% gross limits. Generate 32 common hypothetical scores in each of six families per week. Use one unit of score exposure, with scores scaled to unit cross-sectional RMS. Average squared gross P&L across probes before aggregating over weeks. The hypothetical families use different exposure scales from funded portfolios. Static sector metadata and survivorship are limitations.

Economic value uses 2.5 times the annual reduction in mean squared gross P&L less incremental turnover costs (risk aversion 5, equal expected returns, 10 bps per dollar traded). Use L1 changes of target dollar holdings including initial positions and exits, without mark-to-market drift. For individual hedges, track continuing targets and include hedge-instrument exits. This proxy omits borrowing, financing and nonlinear impact. It is not realized alpha or net strategy P&L.

Annual ridge and shallow-tree fits use only completed outcomes since 2002. Compare squared error to an expanding historical mean. A common variance adjustment clips one plus predicted standardized risk error to [0.5,2]. Its QLIKE gain of 0.02290 leaves scale-invariant weights unchanged. For forecast combinations, minimize prior 52-week QLIKE over neural weights 0, 0.1, 0.25, 0.5, 0.75 and 1, scoring 252 weeks. Also report fixed 25% blends. High volatility means trailing 13-week equal-weight volatility above the expanding prior 75th percentile. Only 26 high weeks occur on the common oracle dates. Results are exploratory and intervals are unadjusted for multiple comparisons.

## Dynamic variance and turnover diagnostics

Run `scripts/covariance_volatility.py --matched` after the headroom tests. Refit annually from 2002 onward. Predict realized squared Mahalanobis distance per stock and clip the variance multiplier to [0.5, 2]. Use 2008–2012 to select among constant, EWMA, variance-targeted GARCH-style recurrence, HAR, ridge and an ensemble of three small neural regressors trained on QLIKE. HAR uses lagged 1-, 4- and 13-week averages. It won selection and improved 2013–October 2018 QLIKE by 0.01999. Ridge and neural gains were 0.02290 and 0.02285. Common scaling leaves pure minimum-variance weights unchanged.

Run `scripts/covariance_turnover.py --matched`, then repeat with `--audit` for trade attribution. Compare minimum-variance books with drifted prior weights, including openings and exits. Smooth correlations with equal weights on current and previous smoothed estimates and identity for entrants. The penalty uses 10 bps per dollar against one week of variance at risk aversion 5. Net value is annualized risk benefit less incremental transaction costs, with equal expected returns assumed. These diagnostic books have no stock or sector caps. Count trades exceeding one basis point of capital. The forced turnover floor is absolute exited weight plus the absolute net amount to redistribute. In the long-only penalty book only 3 of 303 subsequent weeks traded more than one basis point above that floor. The maximum holding reached 19.6%. Reassess the penalty horizon and include a minimum-trading control before strategy integration.

## Comparisons

- Use trailing liquidity and 104 complete weekly returns to select 100 stocks each week. The course list may have survivorship bias. Reinvest recorded distributions with the QCOM and Ford exceptions in the preparation script. The audit covered extreme outliers and could miss smaller data errors.
- Use the same 52-week sample volatilities and a zero conditional mean for every estimator. Refit annually on prior snapshots. Report 2002–2012 as retrospective and 2013 through October 26, 2018 as later development. The latter has been inspected and is exploratory for subsequent changes. Keep the assignment holdout separate.
- Compare against identity correlation, a common off-diagonal equal to that week's LW104 mean, 52- and 104-week Ledoit–Wolf and OAS on standardized returns, and matched deterministic models. The neural objective reconstructs contemporaneous LW104 correlations. Judge performance on future returns.
- Report weekly QLIKE per stock (log determinant plus squared Mahalanobis distance, divided by stock count). Lower is better. Use paired differences in original score units. Check persistence with four nonoverlapping weeks of returns per frozen forecast using the original names and scales. Report the square root of average squared Mahalanobis distance per stock. One indicates aggregate calibration and can conceal opposing errors.
- Report mean squared off-diagonal error against next week's standardized return products. Compare gains over zero and constant correlation. Normalize by the LW104 gain over zero when positive and appreciable. This gives a reference scale, not a fraction of true correlation error eliminated.
- Group the forecast-date LW104 correlation eigenvectors into the 25 smallest, middle 74 and largest. Divide pooled forecast RMS by pooled realized RMS within each group using the same directions for all models. These directions specifically stress-test LW104. Include minimum eigenvalue, condition number and top-five eigenvalue share as diagnostics.
- Use paired circular eight-week blocks, 4,000 resamples and percentile 95% intervals. In summary.csv the low/high columns are model minus LW104 and constant_gain columns are constant minus model. Treat tests as exploratory given selection and multiple comparisons. Evaluate portfolio consequences separately.

## Recorded development evidence

Across 304 weeks, pairwise VAE QLIKE improved by 0.43517 over LW104. Constant correlation captured 95% of that gain. The remaining 0.02110 advantage had a 95% interval of 0.01326–0.02853. Pairwise VAE off-diagonal error rose 0.00961 versus LW104, about 10% of LW104's 0.09600 gain over zero. Shared VAE error fell 0.00522 with an interval spanning zero.

| Model | Standardized RMS | Lowest 25 | Middle 74 | Largest |
|---|---:|---:|---:|---:|
| LW104 | 1.428 | 0.517 | 1.011 | 0.939 |
| LW52 | 1.361 | 0.707 | 1.029 | 0.848 |
| Shared VAE | 1.139 | 1.028 | 0.925 | 0.947 |
| Pairwise VAE | 1.043 | 1.149 | 0.920 | 0.901 |

### Duration of risk savings and compulsory trades

Run `scripts/covariance_horizons.py --matched` with and without `--caps`. Rebalance weekly throughout. Minimize 2.5 H times forecast weekly variance plus 10 bp per dollar traded, where H is 1, 4, 13 or 26. H represents assumed persistence of the variance benefit. The unpenalized control drops fees from optimization only. Minimum trading minimizes L1, breaking ties toward diversified weights. For long-only portfolios after inception the minimum is twice the fraction of drifted wealth that cannot be retained. Clip surviving weights to each name cap, sum by sector, then clip each sector to its limit. Verify the minimum-trading solution attains that bound. Include entry in fees and exclude it from discretionary trade counts. Use paired 12-week circular block intervals on the same 304 development weeks. All intervals are pointwise.

Without caps H=13 reduced weekly turnover from 14.07% to 2.76% while annualized RMS moved from 10.04% to 10.18%. Minimum trading alone delivered 13.25% RMS. With 2% stock and 25% sector limits, minimum trading had 12.77% RMS versus 10.97% unpenalized. H=1,4,13,26 traded over one bp above compulsory turnover in 3,75,207,247 of 303 weeks. Respective annual risk benefits after costs versus unpenalized were 20,25,20,18 bp under equal expected returns. These figures measure risk and costs only.

For the alpha test, run `scripts/covariance_alpha.py --matched --prepare` then omit `--prepare`. Use the partner top-100 forward FF5 residual ensemble, training on 104 completed labels per signal date. Keep its price and feature conventions. Match scores and history to the rolling covariance universe and evaluate on the study's corrected total returns. Add 25 bp per cross-sectional standard deviation of score to the objective for one week only. Compare realized net returns less 2.5 times squared gross returns, annualized. H changes the risk weight relative to both alpha and fees. Assess alpha calibration separately before drawing conclusions from this objective.

#### Alpha calibration stop before strategy integration

The 912 fits took 1,712 seconds for signal dates 2012-12-28 through 2018-10-19. The development forecast parquet and individual caches are in `outputs/covariance_study/matched/754eb5f771e3/headroom`. Average overlap was 98.14 names. Average weekly Spearman IC was 0.0054 [−0.0081, 0.0195]. Regress the realized next-week residual on the standardized score with an intercept within each week. The mean slope was 3.14 bp [−2.74, 9.21] versus the assumed 25 bp. Across the full scored universe the mean score times residual was 2.82 bp. The 25 bp convention may express an intentional tilt, but the observed residuals do not support it as a calibrated forecast.

In the capped diagnostic using this tilt, H=4 versus unpenalized saved 239 bp annually in trading fees, lost 57 bp gross and gained 45 bp from lower squared risk. Combined gain was 227 bp [66,392]. Versus minimum trading the gain was −22 bp [−332,318]. H=1,4,13,26 weekly turnover was 27.58%,23.01%,16.29%,11.76%. See `alpha_check.csv` and `alpha_horizons.csv`. Pause before strategy integration. Keep 25 bp as a policy sensitivity and compare with zero and a strictly lagged, expanding estimate using completed labels. Avoid fitting a constant on all 304 weeks and treating it as out of sample.

### Alpha specifications and covariance integration

Run `scripts/covariance_strategy.py --matched` followed by the same command with `--models`. Run `scripts/covariance_strategy_checks.py --matched` and `scripts/covariance_strategy_pairs.py --matched` for diagnostic and paired tables. Keep development inputs fixed across these steps. Reuse the 304 cached signal dates and the same eligible names for all controls. Zero alpha means zero cross-sectional expected return differences. Fixed uses 25 bp per standardized score. Calibrated uses zero until 52 completed weekly slope estimates, then the signed expanding arithmetic mean through the signal date. The first 52 weeks are common to zero and calibrated. Report all 304 weeks and separately the last 252, retaining drifted holdings. The mean live slope after warm-up was 2.04 bp, negative on 58 weeks.

Primary comparison uses partner maximum Sharpe, with a common 156-week market excess mean, positive throughout. Check selected fixed portfolios against the partner optimizer and zero against minimum variance. Secondary H4 uses four weeks of risk savings with one week of expected alpha and a turnover penalty. Apply both caps and charge 10 bp per dollar traded to both methods. LW52raw estimates covariance on the full matched 100-name total-return panel before subsetting to eligible names. This differs from refitting after subsetting. All other matrices share trailing 52-week sample standard deviations. Compare eight models without global rescaling. Maximum-Sharpe weights are invariant to common scale. H4 weights can change.

Report annual arithmetic average net return, annualized net standard deviation, realized Sharpe using weekly RF, and weekly L1 turnover. Portfolio standardized risk is RMS of weekly gross return divided by its own forecast standard deviation. Matrix diagnostics use common 52-week units and weekly LW104 eigenvectors. Paired 95% intervals use 4,000 circular 12-week block resamples of weekly differences, conditional on the fitted forecasts and trading paths. Results are exploratory with multiple comparisons. Files in the headroom directory include strategy_rates, strategy_specs, strategy_models, strategy_pairs and strategy_diagnostics CSVs.

#### Integration findings

Multiscale maximum-Sharpe net annual returns were 13.42%, 12.74% and 13.22% for zero, fixed and calibrated alpha. Weekly turnover was 7.77%, 49.99% and 15.75%. The corresponding H4 returns were 14.03%, 14.23% and 13.56%. Neither signal beat zero reliably under either method, including after warm-up. The maximum-Sharpe calibrated VAE earned 49 bp more than multiscale [−6,107] and 15 bp more than the deterministic model [−18,49]. The latter comparison for zero alpha was +33 bp [2,65], falling to +6 bp [−35,47] under H4. Scale beat multiscale by 35 bp [7,66] under calibrated maximum Sharpe, but lost 5 bp [−33,25] under H4. No stable neural benefit emerged.

Multiscale had the best full-matrix QLIKE and a standardized matrix RMS of 1.033. Its calibrated maximum-Sharpe portfolio had standardized RMS 1.406 [1.150,1.698]. The VAE had 1.491 [1.183,1.845]. These are RMS values of weekly ratios. Investigate common market and portfolio direction calibration before using absolute forecasts for risk limits. Do not fit a correction on these same weeks and treat it as prospective.

### Portfolio risk attribution and calibration

Run covariance_direction.py, covariance_selection.py and covariance_portfolio_calibration.py in scripts, in order with --matched. Use the calibrated-alpha maximum-Sharpe portfolios on 304 development weeks. Each model's reconstructed holdings must reproduce its cached gross returns and forecast variances. Use the same 12-week paired intervals as above. These are pointwise exploratory comparisons conditional on fitted paths.

1. Track the FF market total return with a fully invested linear combination of the 100 stocks fitted on the preceding 104 weeks, using ridge toward equal weights with penalty equal to the mean diagonal of the centered cross-product matrix. The proxy's realized correlation with the market was 0.990. Check equal weights and the leading LW104 standardized direction as alternatives. Project the portfolio on the proxy using the forecast covariance. Write its realized return as fitted market exposure plus remainder. Forecast cross covariance is zero by construction. Split squared return minus forecast variance into the market and remainder squared errors and twice their realized product, each divided by portfolio forecast variance. These components measure forecast errors, not causal shares or directly observed FF factor exposures.

2. Multiscale's average standardized variance error was 0.976. Market error accounted for 0.500 [0.078,1.065], the cross term 0.404 [0.186,0.726] and the remainder 0.073 [0.024,0.140]. The first two combined accounted for 90–93% across proxies. Compare with the same scores, market mean and caps using identity covariance for allocation. Multiscale standardized RMS was 1.406 versus 1.240. Mean squared standardized difference was 0.439 [0.191,0.813], of which 0.409 came from the cross term. Keeping sector sums and shuffling weights within sector 64 times gave RMS 1.265. Predicted versus realized annualized second moment savings against identity allocation were 0.00443 and 0.00393. Their difference includes zero. The selection CSV multiplies annual second moments by 10,000, giving squared percentage points. Other optimized books also showed elevated forecast errors under multiscale. This supports a shared exposure problem and gives limited evidence of model-specific exploitation.

3. Keep holdings fixed and start scoring on 2014-01-03, after 52 observations. Multiply current variance by the expanding mean of past squared returns divided by their respective variance forecasts. Apply the same procedure to the HAR-adjusted forecast separately. Market-only adjusts just the fitted market variance. Joint calibration estimates the three historical second moments of the two standardized components including their cross product. All estimates end at the signal cut. Score log variance plus realized squared return divided by variance.

Multiscale annualized RMS forecasts were 8.06% raw, 9.41% market-only, 10.69% direct, 10.66% joint and 10.82% HAR plus direct versus 11.12% realized. Direct reduced standardized RMS from 1.451 to 1.115 [0.890,1.366]. Its QLIKE gain was 0.327 [0.003,0.795]. HAR plus direct gained 0.098 [−0.047,0.290] over direct. Direct lost 0.170 in 2017 and gained 1.293 in partial 2018. Excluding the five largest absolute portfolio moves from scoring only reduced its overall gain to 0.126. Keep the full sample as primary. A portfolio-specific scalar cannot establish improved stock covariance, new weights or better realized returns. See market_attribution.csv, direction_selection.csv and portfolio_calibration.csv under headroom.

### Stock beta predictability and cross-stock error structure

Run covariance_beta.py, covariance_beta_pairs.py and covariance_beta_portfolio.py under scripts with --matched, in that order. Use the same market tracker and 304 development weeks. Implied beta is covariance with the tracker divided by tracker variance. Fit on 2003 onward through the previous calendar year by minimizing next-week squared market-hedged returns with a 1% diagonal ridge penalty. Center changes so the tracker's beta remains one. No single weekly return identifies true beta. Checking realized hedges against the external FF market gives a sensitivity check. Keep beta_predictions.npz for reuse. Earlier multiscale hyperparameters were selected on development data.

Simple shrinkage toward one averaged 24.8%. Sector shrinkage adds the sector mean gap. Ridge adds log volatility, historical beta differences at 13, 52 and 104 weeks, short volatility change, beta curvature and a sector beta change. Weekly stock hedge MSE reductions against multiscale were 0.470%, 0.544% and 0.636%, respectively. The ridge improvement over simple shrinkage was 0.167 percentage points [−0.149,0.540] of baseline MSE. On fixed optimized weights residual market exposure fell from 0.090 to 0.014 with ridge.

Freeze names, betas and tracker for 4 or 13 weeks. For each pair, average products of market times hedged return using distinct weeks, normalized by trailing market variance squared. Divide pooled moments by the corresponding pooled products of squared market returns. This targets persistent error co-movement, including predictable mean errors, and can also capture changing betas or serial dependence. It cannot isolate latent beta covariance. Score outer products of predicted corrections and annual pooled regressions on sector, model residual covariance in standardized units and beta deviations. Use only completed windows, 12 or 26 week circular blocks and linearized ratio intervals. Ridge residual fits begin with 2013 forecasts and score from 2014. The 13-week within-minus-between sector gap fell from 0.0101 [0.0028,0.0180] to 0.0044 [−0.0048,0.0142] in squared beta units. The four-week gap was inconclusive. Neither fitted structure reliably improved on zero after ridge correction.

For the one-week portfolio tests subtract the old market rank-one term and add the corrected one at unchanged market variance. Retain the full residual covariance and verify positivity and implied beta. Reoptimize maximum Sharpe for each alpha specification. Sector shrinkage improved QLIKE by 0.00536 [0.00225,0.00922] and standardized off-diagonal MSE by 0.00247 [0.00061,0.00472]. Under calibrated alpha standardized portfolio RMS fell from 1.406 to 1.307 and residual beta from 0.090 to 0.028. Weekly turnover rose from 15.75% to 19.98%. Net return changed by −24 bp annually [−76,28]. Realized volatility was 10.85% versus 10.81%. Keep shrinkage as a forecast benchmark. No reliable incremental economic benefit established. Comparisons are exploratory. Use strategy_diagnostics.csv for the unchanged zero, constant and matched neural controls and beta_portfolio.csv for corrections on the same dates and common basis.

### Sensitivity to stock and sector constraints

Run `scripts/covariance_caps.py --matched original no_sector no_stock uncapped five` and `scripts/covariance_caps_report.py --matched`. Outputs are under headroom/constraints. The run reuses completed model files in that folder, so use a fresh output directory for any changed data or optimizer. Keep maximum Sharpe, long-only full investment, 304 development dates, eligibility, costs, drift and three alpha paths fixed. Reproduce all original net return paths within 1e-7. Remove one or both caps, then include a 5% stock limit with the original 25% sector cap. Sector as a model label denotes sector-adjusted multiscale, independently of the portfolio sector constraint. Effective holdings are the median inverse sum of squared weights. Turnover is weekly L1 and fees are 10 bp per dollar including both buys and sells.

Compare model minus reference in each setting and subtract the corresponding original gap. Recompute annualized net return, volatility, fees, gross return and net return less 2.5 times gross squared returns with the same 4,000 circular 12-week bootstrap draws for all arms. Return and volatility differences are in bp annually. Lower volatility favors the first model. Intervals are exploratory, pointwise and conditional on realized forecast and trading paths. Consult strategy_diagnostics.csv and beta_portfolio.csv for the unchanged forecast matrices, standardized risk and common-basis eigenvalue calibration. The constraint summary includes portfolio standardized RMS.

#### Constraint findings

All 27 original return paths matched. With calibrated alpha, lifting the sector limit alone changed annual net returns by under 4 bp for every model. For sector-adjusted multiscale, the sector limit bound in 6.25% of weeks with the stock cap versus 84.87% without it. Removing both caps reduced median effective holdings from 53 to 14 and increased the maximum stock and sector weights to 32.8% and 66.8%. Annual net return declined 266 bp including 101 bp more fees. Annualized volatility fell from 10.85% to 10.22%. The 5% stock cap with 25% sector cap gave 26 effective names, 11.54% return and 10.33% volatility.

| Calibrated annual net return | Original | No sector cap | 5% stock cap | No stock cap | Neither |
|---|---:|---:|---:|---:|---:|
| Sector-adjusted multiscale | 12.98% | 12.95% | 11.54% | 10.77% | 10.32% |
| Multiscale | 13.22% | 13.22% | 11.62% | 10.57% | 10.04% |
| LW52 | 14.22% | 14.23% | 13.03% | 11.90% | 11.73% |
| LW104 | 13.46% | 13.46% | 11.83% | 10.91% | 10.09% |
| FactorScale | 13.57% | 13.57% | 11.52% | 10.61% | 9.92% |
| Factor VAE | 13.71% | 13.71% | 11.64% | 10.93% | 10.22% |
| Factor AE | 13.56% | 13.55% | 11.37% | 10.78% | 10.03% |
| Constant correlation | 13.66% | 13.66% | 12.09% | 11.05% | 10.42% |
| Zero correlation | 13.61% | 13.61% | 13.32% | 13.32% | 13.32% |

Removing both caps changed the VAE minus AE return gap by +4 bp [−53,59] and volatility gap by −0.6 bp [−9.0,7.3] under calibrated alpha. Return gap changes were −27 bp [−74,20] under zero alpha and +51 bp [2,100] under fixed alpha. The fixed-alpha volatility gap moved −13 bp [−24,−3]. These pointwise results depend on the assumed tilt and were drawn from many comparisons. Under zero alpha the VAE lost 99 bp relative to sector-adjusted multiscale [−199,−5]. Under calibrated alpha zero correlation gained 237 bp relative to sector-adjusted multiscale [−95,563], including 97 bp in relative fee savings, while its volatility disadvantage grew by 51 bp [2,103]. Its uncapped standardized risk was 5.70. The evidence supports a concentration and turnover effect and no robust incremental advantage for variational training.

## Market-state diagnostics

Keep local stock encodings and pairwise features fixed. Replace each week's posterior mean with the average encoding of the training sample or zero. Measure weekly RMS changes across off-diagonal correlations and paired loss changes. Compare the mean forecast with the average of 16 decoded posterior draws. Record total KL in nats, posterior scale and the number of coordinates whose weekly mean varies with variance above 0.01 within each annual fit. The coordinate threshold is descriptive. A nonzero KL can coexist with negligible forecast sensitivity.

Compare KL multipliers 0.01, 1 and 100 on 2008, 2011 and 2012 with seeds 1 and 42. Check matched deterministic encoders separately. A gain from a time-varying state can also occur with a deterministic network. Require improvement against that control before attributing gains to variational training. Use the original seed 42 for later development and check that refitted forecasts reproduce the annual cache. Latent CSV loss columns omit the common volatility log term, which cancels in paired comparisons.

### Findings

Across the later 304 weeks, the pairwise and shared VAEs had mean total KL of 0.899 and 0.766 nats. Their average posterior standard deviations were 0.438 and 0.628. The posterior differed from the prior, yet the decoder was largely insensitive to weekly variation in the market state. Freezing it changed correlations by 0.00027 and 0.00142 on average (weekly RMS). Corresponding QLIKE changes were +0.0000002 and +0.0000137, both intervals spanning zero. Averaging draws changed QLIKE by −0.000078 and +0.000843 respectively. Only the latter interval excluded zero, in the unfavorable direction.

In 2008, freezing the pairwise state increased QLIKE by 0.421 and 0.242 across seeds, with similar increases of 0.451 and 0.265 for the deterministic pairwise model. The effect was small in 2011 and 2012. This is one historical episode and cannot establish a general crisis effect.

| KL multiplier | Pairwise standardized QLIKE | Shared standardized QLIKE |
|---|---:|---:|
| 0.01 | 0.79929 | 0.76763 |
| 1 | 0.79586 | 0.76394 |
| 100 | 0.81463 | 0.76618 |

Keep the original penalty and posterior-mean inference among these choices. The sweep covers three annual blocks and two seeds. No distinct forecast advantage from variational training has been established.
