# Final assignment evaluation, December 21

The authorized scope was narrowed before scoring Part C. Parts A and B already have final results. This supersedes the earlier alpha cross in Git history. No further alpha fitting, model selection or portfolio tuning. The team has seen this period and its minimum-variance reference.

Use 107 weekly returns from November 9, 2018 to November 20, 2020. Reproduce Part B (gnn-alpha d33c5c2) with zero forecasts, 12-week feature eligibility, full investment, no shorts, 2% name and 25% sector caps and 10 bp on absolute dollars traded including inception and drift. Compare LW52, Zero, Constant, Sector, AE, VAE, Direct and Diffusion. Score full-panel covariance forecasts separately with LW104 as a common eigenbasis and additional teacher diagnostic.

Primary comparisons are realized annualized net volatility of VAE and diffusion against LW52 and their respective deterministic controls. Pair calendar weeks in 4,000 circular eight-week block bootstrap draws. Show pointwise 95% intervals, Holm-adjust the four primary tests and treat matrix scores, teacher comparisons and return gaps as descriptive. Keep all three starts per neural estimator.
