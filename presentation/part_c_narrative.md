# Part C | Original pairwise VAE

## 10. Data, stock selection and evaluation periods

(0:35) We score weekly forecasts from January 2013 to October 2018 on a changing universe selected using past dollar volume. For the portfolio comparison, we adopt Part B’s list based on 2002 share volume and follow its weekly eligibility rules. The portfolio is long only, uses no return forecast and charges the same costs for each covariance estimate. The follow-up covers an already reviewed period.

## 11. The VAE turns returns into a covariance matrix

(0:55) The raw inputs are returns. We compute sample correlations inside the model to weight other stocks' features. For example, one bank can borrow information from other banks whose returns moved with it. We average stock features and learn a mean and spread for each of two market variables. Each stock's decoder gets 32 local features, 32 peer features and the two market values. It maps those 66 inputs to two exposures. Inner products of normalized exposures give correlations, and stock-specific risk fills the diagonal. Reattaching stock volatilities yields the covariance matrix. We tested market summaries of 2, 4, 16 and 32 values for this model. The two-value finalist scored 0.786 on standardized validation QLIKE versus 0.812 for the 16-value finalist. Other settings varied in that search, so the result supports the chosen configuration. Two values summarize the market, while each stock still contributes 64 stock and peer features to the decoder.

## 12. QLIKE improved while pairwise error rose slightly

(0:45) The second term penalizes surprises in combinations that were supposed to be safe. The first stops us from predicting huge risks everywhere. Negative values are normal for decimal returns. All models use the same volatility estimates on a changing universe of 100 stocks. The VAE gained 0.021 over constant correlation, with a paired interval of 0.013 to 0.029. Its advantage over the same network without sampling was only 0.002 and the interval included zero.

## 13. The VAE's better QLIKE did not lower realized volatility

(0:40) Here we switched from the changing development universe to Part B's fixed list of 100 names and its 52-week benchmark. The largest direction changes weekly. We compare predicted and realized root mean square moves in this common direction. This illustrates why aggregate accuracy can miss a risk relevant to a long-only investor. It does not identify the sole cause of the portfolio result.

## 14. Removing caps raised portfolio disagreement from 10.6% to 42.0%

(0:45) Think of moving 11 dollars out of 100 versus 42. This is same-day disagreement between optimizers, not weekly turnover. Two portfolios can have similar volatility individually but rise and fall on different dates. We used a common high-precision quadratic solver for all four checks. The VAE's observed Sharpe was higher when the stock cap was present and lower when it was removed. The VAE had slightly higher volatility across all four rows, and all paired volatility intervals included zero.

## 15. Small turnover increase, little impact from fees

(0:30) Weekly turnover includes buys, sales, exits, the initial purchase and changes in holdings from price moves. Extra trading consumed a small part of the observed gain. The return interval is wide enough to include a loss, so we cannot conclude that the VAE reliably improved returns.

## 16. Other covariance models showed little added value

(0:30) These are separate development tests. The shared VAE trailed the pairwise model on QLIKE. For the factor, residual, PCA and diffusion experiments, the matched simpler alternatives performed about as well or better.

## 17. Simpler models held up across all three tests

(0:35) We tested whether attention, relationships between stocks and a learned risk matrix improved the strategy. Each had a promising result, but simpler controls often captured the gains. Our recommendation is specific to these implementations and this data.

## Supporting details

**Covariance reconstruction** Standardizing stock returns gives us correlations. We calculate the full correlation matrix inside the model to weight peer information. After reconstruction we multiply each correlation by the two stocks' volatilities to get their covariance.

**Sampling added little** The deterministic version performed similarly. It had slightly better QLIKE on the 107 weeks and almost identical annual volatility (21.72% versus 21.71%). We cannot credit sampling for the gains against Ledoit–Wolf.

**Benchmarks differ across studies** The original study compares correlations on 104 weeks of history. The later portfolio follows the team's 52-week baseline. The stock selection also differs. Compare models within each table.

[Detailed results](../reports/pair_followup/README.md)
