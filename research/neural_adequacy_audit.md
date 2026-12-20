# Neural model adequacy audit

## Decision

The project supports a comparison of the models actually tested. The strongest neural covariance forecast beat simple benchmarks and lost to multiscale on every later development year. There is a smaller, fragile signal favoring variational training over the deterministic network. Trading results are too imprecise to establish economic equivalence. The highest-value missing test is whether a neural model adds information **given the same strong starting forecast and inputs**.

The scope is the covariance component of this strategy. The updated residual alpha ensemble is a common input to the trading test. These data do not settle whether deep learning can improve alpha prediction or trading generally. The [assignment](upstream/final_project_assignment.md) explicitly permits negative results and emphasizes validation, ablations and analysis.

## What the audit verified

I checked all 234 annual matched neural archives from 18 architecture/objective combinations and 26 combinations including seeds, covering 2008, 2011, 2012 and 2013–18. Dates matched, the recorded training cutoff equaled the first signal date, matrices were finite, symmetric and unit-diagonal, Cholesky scoring succeeded, and recomputed weekly losses matched the saved scores. This checks internal consistency. It cannot prove that every historical input was available at the assumed close. The design assumes same-close factor availability, static sector metadata and a course universe subject to survivorship bias.

The 304 later weeks end October 26, 2018. They have informed many research decisions. Treat every interval below as exploratory and conditional on the fitted paths. I did not use the assignment holdout or the superseded alpha results. The [methodology](covariance_methodology.md) describes the matched panel and earlier tests.

| Area | Evidence | Remaining limitation |
|---|---|---|
| Stock networks | Separate total and residual searches screened 12 shared and 12 pairwise configurations each on 2010, then two finalists per family on three years and two seeds. Widths 16–96, ranks 2–32, 52/104 weeks and multiple training histories were tried. | Screening used one seed and six epochs. Winner settings for reconstruction informed direct forecasts. Pairwise rank 2 and shared rank 32 sit on opposite boundaries. The pair network aggregates correlation-weighted embeddings into low-rank loadings. It cannot express arbitrary pair corrections. |
| Matched objectives | Stock networks used reconstruction, direct and hybrid losses. Factor and spectral models used direct and hybrid. AdamW, 260 weekly examples, 12 epochs and 52 examples per batch produced 60 updates. | A shared schedule controls a comparison but gives no assurance of equal optimization. Stock and spectral runs have one matched seed. Hybrid weight 5 was fixed. Overlapping histories make 260 weeks a small training set. |
| Factor network | 45 factor covariance features feed a width-32 encoder, four latent coordinates and a triangular five-factor adjustment. Three seeds per loss. Full residual covariance retained. | One architecture, KL multiplier 0.0001, fixed stock exposures and fixed residual block. It lacks the benchmark's daily updates and stock beta correction. Direct training uses a supervised stochastic bottleneck with KL regularization. Describe the objective explicitly rather than presenting it as a full generative likelihood. |
| Variational mechanism | Stock-network latent freezing, KL sweeps and posterior sampling found little benefit in later weeks. | These interventions did not cover the factor VAE used for portfolio comparisons. The deterministic encoder lacks the variance head. Identical seeds do not guarantee identical initializations or minibatch order after stochastic draws. |
| Other methods | The spectral network retained sample directions. A separate neural variance multiplier improved QLIKE by 0.02285 versus raw, nearly identical to ridge at 0.02290. | A common multiplier cannot change maximum-Sharpe weights. These results do not establish equivalence. |
| Economic evidence | Nine covariance models, three alpha paths and five cap configurations, with drift and fees. | The 135 paths reuse the same dates. Trading comparisons use seed 42 for neural matrices. Portfolio variants are sensitivity checks, not independent replications. |

## New audit results

### Learning curves

I replayed the direct factor models with seeds 1, 2 and 42 on 2008, 2011 and 2012. All 18 epoch-12 forecasts reproduced the original archive within tolerance. The replay took about 205 seconds of script time. Entries are average standardized QLIKE across the nine fits per architecture, with the common volatility log term omitted. Lower is better.

| Epoch | VAE train | VAE validation | AE train | AE validation |
|---:|---:|---:|---:|---:|
| 0 | 0.6563 | 0.6785 | 0.6682 | 0.6862 |
| 6 | 0.6413 | 0.6690 | 0.6379 | 0.6683 |
| 12 | 0.6358 | 0.6663 | 0.6224 | 0.6637 |
| 24 | 0.6114 | 0.6672 | 0.5897 | 0.6658 |
| 48 | 0.5857 | 0.6588 | 0.5813 | 0.6694 |

At epoch 12 the AE led. At 48 the VAE led. All three VAE seeds improved from 12 to 48 in 2008 and 2012 and deteriorated in 2011. The mean change is driven by 2012. Both models kept reducing training loss. Choosing 48 from this table would overfit these three years. The evidence warrants separately validated stopping rules and regularization.

### What averaging seeds changes

Average the three direct factor forecast matrices each week, then score that portfolio-independent forecast. The ensemble QLIKE was −6.30386. Gains are reference loss minus VAE loss. Intervals use 4,000 paired circular bootstrap draws over weeks.

| Reference | VAE QLIKE gain | 95% interval, 12-week blocks | Years won of six |
|---|---:|---:|---:|
| Zero correlation | +0.42948 | [0.35602, 0.51989] | 6 |
| Constant correlation | +0.11779 | [0.09431, 0.14061] | 6 |
| Factor AE ensemble | +0.00444 | [0.00018, 0.00934] | 3 |
| FactorScale | −0.00311 | [−0.00683, 0.00014] | 2 |
| Multiscale | −0.01694 | [−0.02405, −0.01064] | 0 |
| Sector-adjusted multiscale | −0.02230 | [−0.03212, −0.01425] | 0 |

The VAE versus AE interval widens to [−0.00047, 0.01083] with 26-week blocks. Averaging losses rather than matrices gives +0.00437. Omitting the most favorable year reduces that gain to +0.00055. On off-diagonal MSE the VAE ensemble trails the AE by 0.00112, with an interval spanning zero. There is no robust advantage across metrics. The benchmark gap remains clear at 26 weeks.

The original seed-42 forecasts provide a common calibration comparison. Standardized RMS targets one. Other columns are predicted over realized RMS in common LW104 eigenvectors.

| Model | Standardized RMS | Bottom 25 | Middle 74 | Top |
|---|---:|---:|---:|---:|
| Zero correlation | 1.060 | 1.377 | 1.065 | 0.172 |
| Constant correlation | 1.048 | 1.179 | 0.919 | 0.886 |
| Factor AE | 1.062 | 0.899 | 0.989 | 0.869 |
| Factor VAE | 1.046 | 0.911 | 0.997 | 0.847 |
| Multiscale | 1.033 | 0.915 | 0.999 | 0.839 |
| Sector-adjusted multiscale | 1.031 | 0.916 | 1.000 | 0.843 |

### Trading and headroom

With calibrated alpha and original caps, the seed-42 VAE earned 73 bp more annually than sector-adjusted multiscale [1,147]. About 25 bp came from lower trading costs and 48 bp from gross return [−24,123]. The net gap fell to 10 bp at a 5% name cap and −10 bp without either cap. Relative to the deterministic AE it earned 15 bp [−18,49], and relative to raw LW52 it earned −51 bp [−177,83]. These are annualized arithmetic differences. A favorable pointwise comparison among many tests merits replication. It does not establish reliable alpha or equivalence.

On 291 common weeks the delayed future-data proxy improved QLIKE by 0.0166 over multiscale. Updating the residual block alone gained 0.0163, while the factor-only update lost 0.0140. This proxy uses future data. It locates a candidate source of variation without measuring a feasible upper bound. The factor network cannot directly correct that residual block. Earlier fixed 25% and rolling blends with the VAE failed to improve multiscale, so repeating a generic blend is low priority.

## Recommended experiments in order

1. **Resolve the training and mechanism question.** Reuse the factor architecture. On expanding annual validation blocks ending by 2012, compare separately tuned deterministic and variational encoders with equal search budgets. Include a constant learned triangular transform and a linear feature-to-transform model on the same inputs. Use independent random streams for minibatches and latent noise. Compare posterior mean, frozen training-mean state, posterior averaging, zero KL with sampling and a deterministic noise or dropout control. Log train and next-block validation loss, gradient clipping, latent dispersion and changes in decoded matrices. Select stopping using only completed prior blocks. Keep the next scored year separate.
2. **Test incremental learning on equal information.** Start from sector-adjusted multiscale and permit an exact zero correction. Forecast a low-rank adjustment to the full residual block using lagged residual correlations, volatility and sector features at the same horizons. Preserve positive definiteness by a congruence transform initialized at identity, then restore the common marginal scales. Give the same inputs, output parameterization and dates to an identity control, regularized linear model, deterministic network and variational counterpart. Score one-week QLIKE first and hedge error, pairwise MSE and common-direction calibration second. A synthetic positive control with known nonlinear dynamics and a null with no predictable change should verify that the pipeline can detect an effect and avoid spurious gains. Never train on hindsight oracle features.
3. **Replicate the trading comparison once.** First replay the existing three-seed forecast averages. Then use locked finalists, the same updated development forecasts, original 2%/25% caps, 10 bp fees and calibrated alpha. Keep the no-alpha book as a risk diagnostic. Report results by seed, the average forecast, costs, gross/net differences and paired uncertainty. No additional portfolio parameter sweep is needed.

Suggested budget for the first two experiments is 12 configurations per trainable family on three earlier annual folds and two seeds, then two finalists on all eligible pre-2013 folds with five seeds. Include at least one shorter and one expanding training history, narrow and wide bottlenecks, learning rate, weight decay, KL strength and checkpoints through 96 epochs. Expand a boundary once if it wins consistently on earlier folds. These are proposed resource limits, not claimed optimal ranges. Benchmark the first batch before scheduling the full search. Save full configurations, code/data fingerprints and checkpoints. Existing cache names omit optimization settings and could silently reuse old predictions.

### Decision rules and final evaluation

- Specify the primary comparison before new fits. I recommend incremental neural versus best same-input conventional forecast on weekly QLIKE, with annualized net performance versus the same control as the primary trading endpoint. Compare VAE versus AE separately. Protect the small family of primary tests with Holm adjustment. Keep the other endpoints descriptive.
- Separate uncertainty over weeks from optimization noise. Average paired seed results within each week, report seed dispersion separately and use paired time blocks with 8, 12 and 26 week sensitivity. Include leave-one-year-out summaries. If reporting a tuned pipeline's development performance, repeat selection inside each past-only outer fold. The design choices already informed by later data make these results exploratory.
- Set economic margins before further comparison. Illustrative thresholds for discussion are 25 bp annual net return and 10 bp annualized volatility. For an equivalence claim require the paired 90% interval entirely inside both bounds for the relevant metric. For ruling out a material gain use a one-sided 95% upper bound. Do not equate lack of significance with equivalence. For example the existing VAE–AE net return interval still permits nearly 49 bp of upside. Estimate achievable interval width from development blocks for the planned holdout length before promising a definitive test.
- Freeze the candidate, rules, alpha treatment, benchmark and cost assumptions before a single authorized assignment evaluation. Preserve the designated assignment baseline and show a matched covariance-only substitution separately to isolate effects of any universe, return or alpha changes. Include CAGR, Sharpe, Sortino, drawdown, Calmar, win rate, turnover and uncertainty as requested by the assignment. Document any previously viewed assignment results. No new holdout evaluation was run here.

## Reproduction

From the project root use the existing project Python environment and run [archive checks](scripts/covariance_adequacy.py) and [learning curves](scripts/covariance_adequacy_curves.py) with `--matched`. The generated [inventory](results/objectives/audit_inventory.csv), [paired results](results/objectives/audit_pairs.csv) and [curves](results/objectives/audit_curves.csv) are separate from the original fits. The archive checker expects trusted local project archives containing serialized pandas timestamps.
