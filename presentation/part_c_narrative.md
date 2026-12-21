# Part C | Original pairwise VAE

## 10. The VAE turns returns into a covariance matrix

(0:55) The raw inputs are returns. We compute sample correlations inside the model to weight other stocks' features. For example, one bank can borrow information from other banks whose returns moved with it. We average stock features and learn a mean and spread for each of two market variables. Each stock's decoder gets 32 local features, 32 peer features and the two market values. It maps those 66 inputs to two exposures. Inner products of normalized exposures give correlations, and stock-specific risk fills the diagonal. Reattaching stock volatilities yields the covariance matrix.

## 11. QLIKE improved while pairwise error rose slightly

(0:45) The second term penalizes surprises in combinations that were supposed to be safe. The first stops us from predicting huge risks everywhere. Negative values are normal for decimal returns. All models use the same volatility estimates on a changing universe of 100 stocks. The VAE gained 0.021 over constant correlation, with a paired interval of 0.013 to 0.029. Its advantage over the same network without sampling was only 0.002 and the interval included zero.

## 12. Daily returns lowered QLIKE by 0.079

(0:40) The past-only blend is feasible in principle, and its gain shows that there was room to improve. We used it as the reference to change only the timing of the daily information. Neither future window is available to an investor. This experiment cannot tell us the best achievable score. We did not tune or trade the blend.

## 13. The VAE's better QLIKE did not lower realized volatility

(0:40) Here we switched from the changing development universe to Part B's fixed list of 100 names and its 52-week benchmark. The largest direction changes weekly. We compare predicted and realized root mean square moves in this common direction. This illustrates why aggregate accuracy can miss a risk relevant to a long-only investor. It does not identify the sole cause of the portfolio result.

## 14. Removing caps raised portfolio disagreement from 10.6% to 42.0%

(0:45) Think of moving 11 dollars out of 100 versus 42. This is same-day disagreement between optimizers, not weekly turnover. Two portfolios can have similar volatility individually but rise and fall on different dates. We used a common high-precision quadratic solver for all four checks. Its capped gap was 0.19 points versus 0.20 before rounding with the original solver. All paired volatility intervals included zero.

## 15. Extra trading cost 4.3 basis points a year

(0:30) Weekly turnover includes buys, sales, exits, the initial purchase and changes in holdings from price moves. Extra trading consumed a small part of the observed gain. The return interval is wide enough to include a loss, so we cannot conclude that the VAE reliably improved returns.

## 16. Simpler models held up across all three tests

(0:35) We tested whether attention, relationships between stocks and a learned risk matrix improved the strategy. Each had a promising result, but simpler controls often captured the gains. Our recommendation is specific to these implementations and this data.

## Supporting details

**Covariance reconstruction** Standardizing stock returns gives us correlations. We calculate the full correlation matrix inside the model to weight peer information. After reconstruction we multiply each correlation by the two stocks' volatilities to get their covariance.

**Sampling added little** The deterministic version performed similarly. It had slightly better QLIKE on the 107 weeks and almost identical annual volatility (21.72% versus 21.71%). We cannot credit sampling for the gains against Ledoit–Wolf.

**Benchmarks differ across studies** The original study compares correlations on 104 weeks of history. The later portfolio follows the team's 52-week baseline. The stock selection also differs. Compare models within each table.

[Detailed results](../reports/pair_followup/README.md)
