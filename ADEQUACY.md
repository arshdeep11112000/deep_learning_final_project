# Supplementary alpha audit

These are exploratory tests following the integrated submission. Keep its five primary comparisons, architecture names, costs and files fixed. The scope now includes earlier development dates as explicitly requested. No holding week after 2018-10-26. Stage order and decision rules follow.

1. For MLP, Cross, Temporal, Hybrid, GAT and GCN test memorization on one real date with dropout off. Train on a strong known signal plus noise and on within-date permutations. Use the first development split with 83 training weeks, 20 validation weeks and 26 later test weeks. Test real-label training and permutation controls with the same split. Plot training and validation paths. A single seed is a diagnostic, never a formal randomization test.
2. Compare raw MSE, standardized MSE and negative within-week Pearson correlation for Cross, Hybrid and GAT. Use the common 104-week clock, four-week refits and seeds 42, 123, 2024. Check raw training parity before reusing exact forecasts. No retuning on performance.
3. Change history, learning rate and regularization separately. Evaluate validation loss, stopping epoch and forward IC in matched blocks. Include both weaker and stronger regularization. Use the original raw task as the anchor.
4. Compare fixed causal exponential smoothing of UpdatedML scores to Hybrid. Match turnover only from past information. Report fees, gross and net differences.
5. Extend frozen UpdatedML and Hybrid (original raw, three starts) back to 2007. Report earlier and original results separately and pooled. Earlier years are retrospective robustness evidence. Do not choose a winner from stages 2–4 for the long test. Check practical equivalence at ±100 annual bp net and ±0.01 rank IC, with 90% paired intervals, alongside 95% uncertainty. These are illustrative thresholds.


## Stage 1

All six raw first-block predictions matched shipped forecasts exactly. In the one-split stress test five architectures recovered the strong planted signal with rank IC ≥0.99, yet real-label performance was close to the shuffled run. The GCN only reached 0.504, and its one-date fit explained 24% of squared error relative to zero. After committing that result, removing peer links alone improved planted IC to 0.989 and one-date fit to 99.8%. Dense graph smoothing impairs this stock-specific task. Keep the original GCN as a negative control and use GAT for the planned learning study. The synthetic label combines momentum, reversal, a nonlinear interaction and a lag with Gaussian noise. It does not establish weak-signal or peer-effect recovery. The forecast horizon here is a single frozen 26-week block, with seed 42. Permutations affect train and validation labels only and may give large chance correlations on persistent inputs.

## Before the historical run

Development coverage audit found complete weekly returns in 2007–2018 and at least 99 eligible stocks. The original homogeneous maximum Sharpe solver assumes positive mean expected excess. The rolling market premium is negative in parts of 2008–2010. For the entire extension floor the common forecast at 1 bp weekly, then check robustness to a fixed 10 bp common forecast. Use the same cap, tilt and cost assumptions throughout. Report both variants. The original comparison remains unchanged. Start holding returns January 12, 2007, one Friday after year start to align exactly 128 earlier four-week blocks to the original weekly panel. Do not screen out crisis weeks.

Stage 3 fixes the first seed at six origins every 20 weeks, each evaluated on four subsequent holding weeks per model. The same dates are used for each setting. History 78/104/208 weeks includes 20 validation weeks and a purge. Learning rates 0.0003/0.001/0.003. Dropout and decay pairs 0.05/0.0001, 0.15/0.001, 0.30/0.01. Do not concatenate nonconsecutive positions for turnover or bootstrap.

## Stage 2

Both new objectives collectively required 468 fits. The final worker finished at 06:34 after roughly four hours, including severe machine slowdown. For each stockwise Transformer, hybrid and masked graph attention model, use the same three starts and common weekly eligibility. Standardized MSE subtracts each label week's mean and divides by its cross-sectional SD. Correlation loss is one minus the within-week Pearson correlation of scores and residuals. Use the same loss for validation as training. The validation levels are on incompatible scales. Compare forward Spearman rank IC and net returns instead.

| Network | Mean rank IC, raw / standardized / correlation | Net change vs raw in bp/year, standardized / correlation |
|---|---|---|
| Cross | .0153 / .0126 / .0164 | +28 / +338 |
| Hybrid | .0052 / .0098 / .0026 | −183 / −46 |
| GAT | .0039 / .0094 / .0087 | +117 / +106 |

The 12-week paired intervals include zero for all six rank and all six net changes. The median selected epoch for correlation loss rose from two to 5.5–7. This rules out the claim that every objective immediately stops. It does not identify one best objective. See [full results](reports/adequacy/stage2.csv).

### Unplanned investigation of the largest change

The correlation-trained Cross ensemble beat UpdatedML by 312 bp/year [−31, 626], comprising 163 bp of residual exposure, 31 bp of systematic exposure and 118 bp in fee savings. The FF5 split is an accounting identity based on the lagged residual label. It is not a causal estimate of skill. Both halves were positive. Dropping its three strongest relative weeks still left +177 bp/year. Individual starts gave −61, +1 and +44 bp/year. We reran the same three signals with the averaging order reversed. The average of three sets of optimized weights beat ML by just 21 bp. The original standardized score ensemble moved 15% of capital relative to this weight average and gained 304 bp gross, paying 13 bp more in fees. The two operations do not commute under the nonlinear capped allocation rule. This is a post hoc explanation of a selected outcome, not evidence of a repeatable gain. No replacement of the registered historical models. See [attribution](reports/adequacy/cross_effects.csv) and [averaging](reports/adequacy/cross_averaging.csv).

## Stage 3

A one-factor sensitivity screen used 24 weeks at six origins and seed 42. The comparator is that same seed and subset, not the original full ensemble. Increasing history from 104 to 208 weeks changed mean IC by +0.0119 for Cross, +0.0174 for Hybrid and −0.0078 for GAT. No setting won consistently across architectures. Reducing dropout and weight decay together improved Hybrid in six of six blocks (+0.0287 IC). The higher learning rate improved Cross in five of six blocks (+0.0400 IC). Both are selected observations from 18 changes. Neither changes the frozen historical models. Use [the grid](reports/adequacy/stage3.csv) to distinguish direction from consistency. No disjoint-block turnover or significance estimates.

## Stage 4

The weekly ML signal is standardized before exponential smoothing and standardized again afterward. A missing name restarts at its new observation. Candidate current weights are 0.125, 0.25, 0.5, 0.75 and 1. The adaptive control starts at 0.5 and updates every 13 weeks using the closest average turnover from past trades, excluding inception and the previous week. It stayed at 0.5 throughout. Its identical result is one observation.

| Signal | Rank IC | Weekly turnover | CAGR | Sharpe |
|---|---:|---:|---:|---:|
| UpdatedML | 0.0138 | 55.25% | 13.11% | 1.07 |
| Past-matched smoothed ML | 0.0159 | 32.88% | 14.89% | 1.20 |
| Hybrid | 0.0052 | 30.82% | 13.85% | 1.13 |

Hybrid saved 11 bp in annual fees but lagged by 103 bp gross and 93 bp net [−473, 254] against the adaptive control. Trading persistence is achievable with a simple filter. This does not establish that the filter will outperform in other periods. [All fixed filters and paired results](reports/adequacy/smoothing.csv).

## Reproduction

Run from the integration repository with its full training dependencies and data. Use python scripts/audit_pipeline.py N N for stage N, or omit the numbers for the full sequence. Stage 2 and 3 packs check exact positions. Earlier source hashes create separate cache directories. Use python audit_attribution.py after stage 2 for the post hoc decomposition. Stage 5 uses four disjoint block workers and 896 caches for the earlier weeks. Preserve the history NPZ and weekly outputs for review. The resume_audit.py helper is only for an interrupted run with four active stage 2 workers. Evaluation and fitting are separated so paired estimates can be checked directly from weekly evidence.

## Stage 5

The primary robustness comparison covers 616 consecutive weeks from January 12, 2007 through October 26, 2018. All 896 new fits completed, including 512 weekly ML fits and 128 four-week Hybrid refits per seed. On the 512 earlier weeks Hybrid beat ML by 192 bp/year [18, 369]. The pooled net gain of 171 bp/year [10, 327] includes 135 bp lower annual costs. Rank IC changed by +0.0017 [−0.0105, +0.0139]. Neither illustrative equivalence criterion was met. The original subwindow reproduces the unmodified baseline. The new common-premium floor binds only in earlier years (121 weeks). See [weekly evidence](reports/adequacy/history_weekly.csv) and [annual changes](reports/adequacy/history_years.csv).

At commit 07ec3d7 this positive development result was frozen. We then checked the same fixed and adaptive filters as Stage 4 over all 616 weeks. The adaptive filter used 25% new score for 260 weeks and 50% for 356. Including actual implementation costs, Hybrid gained −32 bp [−200, 131] against adaptive ML. Positive evidence relative to raw weekly ML is not evidence of uniquely neural predictive skill. See the [control](reports/adequacy/long_control.csv) and [fee sensitivity](reports/adequacy/long_costs.csv). Overlapping windows and retrospective selection remain important even when a paired interval excludes zero.

After the five stages run python audit_followup.py, python audit_attribution.py and python audit_long_control.py with the same environment. The first two selected sensitivity checks are Cross with higher learning rate and Hybrid with weaker regularization. Never compare the three losses on their native numerical scales. Rebuild the notebook and package only after these steps.
