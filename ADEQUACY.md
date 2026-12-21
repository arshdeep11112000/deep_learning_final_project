# Supplementary alpha audit

These are exploratory tests following the integrated submission. Keep its five primary comparisons, architecture names, costs and files fixed. The scope now includes earlier development dates as explicitly requested. No holding week after 2018-10-26. Stage order and decision rules follow.

1. For MLP, Cross, Temporal, Hybrid, GAT and GCN test memorization on one real date with dropout off. Train on a strong known signal plus noise and on within-date permutations. Use the first development split with 83 training weeks, 20 validation weeks and 26 later test weeks. Test real-label training and permutation controls with the same split. Plot training and validation paths. A single seed is a diagnostic, never a formal randomization test.
2. Compare raw MSE, standardized MSE and negative within-week Pearson correlation for Cross, Hybrid and GAT. Use the common 104-week clock, four-week refits and seeds 42, 123, 2024. Check raw training parity before reusing exact forecasts. No retuning on performance.
3. Change history, learning rate and regularization separately. Evaluate validation loss, stopping epoch and forward IC in matched blocks. Include both weaker and stronger regularization. Use the original raw task as the anchor.
4. Compare fixed causal exponential smoothing of UpdatedML scores to Hybrid. Match turnover only from past information. Report fees, gross and net differences.
5. Extend frozen UpdatedML and Hybrid (original raw, three starts) back to 2007. Report earlier and original results separately and pooled. Earlier years are retrospective robustness evidence. Do not choose a winner from stages 2–4 for the long test. Check practical equivalence at ±100 annual bp net and ±0.01 rank IC, with 90% paired intervals, alongside 95% uncertainty. These are illustrative thresholds.

