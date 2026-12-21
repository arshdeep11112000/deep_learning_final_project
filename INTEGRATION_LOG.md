# Integration log

## Source and design checkpoint

- Started from team main 61639f6 and fast-forwarded a local integration branch to the GNN contributor's 70ff9b6. Retain their original scripts and reference results for attribution. Prior studies used different conventions and may already have examined assignment dates. Do not pool their returns with the new comparison.
- Use the graph and transformer team's fixed 2002 top 100 by average daily share volume with at least 200 observations. Preserve the baseline's total-return treatment including Ford, Friday labels and no forward fills across weeks. Use static sector metadata with a survivorship caveat.
- Use information through Friday t−1 for a decision at Friday t and hold through Friday t+1. FF5 slopes are lagged consistently. Train on the next week's residual return. Use whole-week splits with two purges. All trading models receive the same dates, eligibility, costs, cash conventions and drift accounting.
- Development window ends October 26, 2018. Assignment comparison, if authorized, runs from November 9, 2018 to November 20, 2020. No optimization against the final window. Keep outputs and input-keyed intermediate caches separate.
- Primary alpha test is the equal-weight standardized combination of the updated ML baseline, cross-sectional, temporal and hybrid Transformers and sector-plus-correlation GAT versus updated ML, using 52-week Ledoit–Wolf. Primary risk tests replace only that covariance under ML with a matrix VAE or log diffusion. Also test both risk replacements with combined alpha. Evaluate annualized net arithmetic differences with paired calendar blocks and Holm across these five contrasts. Other contrasts are descriptive.
- Run the original attention and graph controls including sector-only, correlation-only, random graph, no neighbors, GCN and MLP. Preserve separate traditional baselines to distinguish model changes from a refit or target change. Use common 2%/25% caps, maximum Sharpe, 10 bp per dollar traded and the baseline's fixed 25 bp weekly tilt per cross-sectional standard deviation. Report a smaller tilt sensitivity. Holdout is reserved pending review.

## Development checkpoint 1 · 00:34 local

- User confirmed development only. Leave all final dates closed. No earlier alpha returns or saved diagnostic notebook benchmarks enter this study.
- Built 104 aligned weeks. Checked lagged FF5 targets independently against direct least squares. Trained 36 annual neural risk fits in about three minutes. QLIKE −6.268 for Sector vs −6.220 for diffusion and −6.184 for VAE. The small diffusion gain over Direct changes direction relative to prior research on a different universe. Keep all specifications frozen.
- Five integration tests passed. An inherited CSV replay test exposed a precision change affecting the legacy optimizer. Added round-trip parsing and exact prediction checks. All 22 graph tests now pass. Integrated data use binary arrays.
- Parallel CPU jobs cache each refit. By 00:33, UpdatedML had finished 19 of 104 weeks, the first temporal seed and several graph controls were complete.

## Development checkpoint 2 · 00:38 local

- Supersede the first Direct result at 06aceed. The integrated adapter passed an unrecognized string to the sampler, sending the direct regressor through an untrained reverse gate. The invalid comparison must be discarded. Refit the risk grid in 176 seconds with explicit dispatch, a fail-closed sampler and an exact zero draw-variation check. Direct now gets QLIKE −6.22174. Diffusion gain is −0.00191 [−0.00425, 0.00043]. This agrees in direction with prior evidence. Other risk estimates are unchanged.
- Tightened bundle checks to enforce weekly alignment, seed order, forecast dimensions and the same input key. Lightweight replay imports training packages only when needed. MatchedML began in its own worker so the sequential worker can reuse those checkpoints.

## Development checkpoint 3 · 00:43 local

- All 44 tests passed after correction. The notebook generator compiled 32 cells. Recorded setup, code ownership, legacy pitfalls, cache and rerun instructions in INTEGRATION.md.
- Rebuilt through October 27, 2017. The first check compared the extra initial price with a returns-length slice. Corrected the audit to align each array to its own length. All 929 overlapping return weeks, features, valid masks, observable targets and 668 overlapping sector teacher matrices agree. Daily reinvested returns compound to the weekly holding returns. The common screen retains 99–100 stocks per week. No missing realized return.
- At 00:43, 33/104 weekly baseline fits and 20/78 matched baseline fits were complete. First seed for all eight snapshot models is cached. Graph and time-series model jobs continue.

## Development checkpoint 4 · 00:52 local

- Committed primary methods and risk section in REPORT.md. Added gross and fee attribution, active share, tracking error and paired Sharpe intervals to separate forecast quality from implementation. Seven targeted integration tests passed.
- All first-seed neural fits are cached. The first four data and risk notebook code cells ran with tables and chart in a fresh kernel. The Windows kernel host returned nonzero after displaying all outputs. Verify actual serialized execution counts and images, not just process status, in the final test suite.
- Added independent log-NAV metric reconstruction, exact training coverage and edge-count checks, primary contrast and notebook validation for the final run. No additional model selection.

## Development checkpoint 5 · 01:12 local

- The matched conventional job finished in 1,369 seconds. All eight snapshot models finished in 2,898 seconds on the overlapping worker. Independently loaded their 702 combined fits. All dates, three seeds and eligibility masks agree. Every weekly score has nonzero cross-sectional dispersion. GAT and the randomized control match edge counts at every refit (median 965). The self-only model has zero peer edges.
- Median best epoch was two for most snapshot models and three for SelfGAT. Investigate short effective training in interpretation. Do not retune on evaluation outcomes. UpdatedML has passed 85 of 104 weekly fits. The last seed of Temporal and Hybrid is in progress.

## Development checkpoint 6 · 01:27 local

- Finished 962 alpha fits. Longest worker took 3,622 seconds. Packed all forecasts, ran 37 main portfolios, 22 reduced-tilt reruns and 24 single-seed runs. No primary gain. Hybrid's exploratory +66 bp net includes +127 bp from fees and −61 bp gross.
- The notebook's first full run identified a missing rankdata import. Added it and used a Windows selector loop for the kernel client. A fresh 33-cell run completed with process exit zero. Inspected the three figures. All 49 tests passed. This commit is a complete development submission checkpoint.
- Post hoc diagnostic proposed only after primary results. Refit the exact UpdatedML weekly estimator every four weeks using unchanged labels, hyperparameters, features and 104 training dates. Apply each refit to four evolving feature snapshots. Check the first prediction in each block against the weekly baseline. Compare costs and gross returns with Hybrid and weekly ML. No tuning or replacement of any primary result.

## Development checkpoint 7 · 01:36 local

- Ran 26 post hoc control fits in 431 seconds. On all common dates the original and four-week ML forecasts agree. Average weekly turnover fell from 55.3% to 51.0%, versus 30.8% for Hybrid. Relative to four-week ML, Hybrid saved 105 bp in annualized trading fees and gained 128 bp net with a wide [−296, 507] interval.
- All 50 repository tests passed. The final 35-cell submission ran from scratch with the portable forecast bundle and a fresh kernel. The CLI replay covers the primary grid, while the final notebook also replays the extra frequency control. Assignment holdout closed.
- Review ec6c61c for the submission before this post hoc comparison. Use the current notebook and REPORT.md for the full analysis. To create a fresh hand-in ZIP run python scripts/package_submission.py. The ZIP lives in ignored outputs/submission and contains the selected files only. Nothing published externally.

## Final five-stage audit

- The full 616-week study and all five requested stages finished on development data. See ADEQUACY.md for dates, controls and exploratory findings. The original 104-week experiment remains labeled separately.
- Stage 5 ran for about six hours under variable CPU and memory pressure. The clock and conventional smoother affect interpretation. Hybrid outperformed raw weekly ML mainly through lower fees. The difference from turnover-matched ML is inconclusive.
- Stopped the optional extension of the Stage 3 screen at user request. No partial follow-up evidence was included. Its temporary caches are ignored. No held-out observations were used.
- All 54 repository tests passed. Executed the 48-cell notebook in a fresh kernel. The new hand-in archive is outputs/submission/equity_strategy_audited.zip. The previous ZIP remains separate.
