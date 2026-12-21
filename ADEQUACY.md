# Supplementary alpha audit

These are exploratory tests following the integrated submission. Keep its five primary comparisons, architecture names, costs and files fixed. The scope now includes earlier development dates as explicitly requested. No holding week after 2018-10-26. Stage order and decision rules follow.

1. For MLP, Cross, Temporal, Hybrid, GAT and GCN test memorization on one real date with dropout off. Train on a strong known signal plus noise and on within-date permutations. Use the first development split with 83 training weeks, 20 validation weeks and 26 later test weeks. Test real-label training and permutation controls with the same split. Plot training and validation paths. A single seed is a diagnostic, never a formal randomization test.
2. Compare raw MSE, standardized MSE and negative within-week Pearson correlation for Cross, Hybrid and GAT. Use the common 104-week clock, four-week refits and seeds 42, 123, 2024. Check raw training parity before reusing exact forecasts. No retuning on performance.
3. Change history, learning rate and regularization separately. Evaluate validation loss, stopping epoch and forward IC in matched blocks. Include both weaker and stronger regularization. Use the original raw task as the anchor.
4. Compare fixed causal exponential smoothing of UpdatedML scores to Hybrid. Match turnover only from past information. Report fees, gross and net differences.
5. Extend frozen UpdatedML and Hybrid (original raw, three starts) back to 2007. Report earlier and original results separately and pooled. Earlier years are retrospective robustness evidence. Do not choose a winner from stages 2–4 for the long test. Check practical equivalence at ±100 annual bp net and ±0.01 rank IC, with 90% paired intervals, alongside 95% uncertainty. These are illustrative thresholds.


## Stage 1

All six raw first-block predictions matched shipped forecasts exactly. In the one-split stress test five architectures recovered the strong planted signal with rank IC ≥0.99, yet real-label performance was close to the shuffled run. The GCN only reached 0.504, and its one-date fit explained 24% of squared error relative to zero. After committing that result, removing peer links alone improved planted IC to 0.989 and one-date fit to 99.8%. Dense graph smoothing impairs this stock-specific task. Keep the original GCN as a negative control and use GAT for the planned learning study. The synthetic label combines momentum, reversal, a nonlinear interaction and a lag with Gaussian noise. It does not establish weak-signal or peer-effect recovery. The forecast horizon here is a single frozen 26-week block, with seed 42. Permutations affect train and validation labels only and may give large chance correlations on persistent inputs.
