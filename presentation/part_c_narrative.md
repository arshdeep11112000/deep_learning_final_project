# Part C | Original pairwise VAE

## 10. Why risk matters

(0:30) In Part B the portfolio did quite well without an alpha signal. That made us ask whether we could improve the risk estimate instead. If two stocks always move together, splitting our money between them buys us no diversification. If we underestimate how closely they move together, we think we are safer than we really are.

## 11. How the model learns

(0:45) Imagine two banks. The network sees each bank's history, how closely it moved with other stocks and a summary of the whole market. It learns two exposures per stock. Similar exposures imply that two stocks tend to move together. The network learns these exposures directly. Only the two market values are sampled. The reconstruction target is a historical estimate, so we still have to check against future returns.

## 12. What QLIKE tells us

(0:45) The second term penalizes surprises in combinations that were supposed to be safe. The first stops us from predicting huge risks everywhere. Negative values are normal for decimal returns. All models use the same volatility estimates on a changing universe of 100 stocks. The VAE gained 0.021 over constant correlation, with a paired interval of 0.013 to 0.029. Its advantage over the same network without sampling was only 0.002 and the interval included zero.

## 13. How much room remains

(0:40) The past-only blend is feasible in principle, and its gain shows that there was room to improve. We used it as the reference to change only the timing of the daily information. Neither future window is available to an investor. This experiment cannot tell us the best achievable score. We did not tune or trade the blend.

## 14. Portfolio results

(0:40) This test returns to Part B's fixed universe and its 52-week Ledoit--Wolf benchmark. The VAE uses 104 weeks of history. The interval for the QLIKE gain was 0.023 to 0.364. QLIKE measures the full matrix, while this portfolio is one constrained combination of stocks. The return interval refers to the annualized average weekly difference, not compound growth. We would keep the simpler estimator for this mandate.

## If asked

**Where is the covariance matrix?** Standardizing stock returns gives us correlations. We calculate the full correlation matrix inside the model to weight peer information. After reconstruction we multiply each correlation by the two stocks' volatilities to get their covariance.

**Did sampling help?** The deterministic version performed similarly. It had slightly better QLIKE on the 107 weeks and almost identical annual volatility (21.72% versus 21.71%). We cannot credit sampling for the gains against Ledoit–Wolf.

**Why do the tables use different baselines?** The original study compares correlations on 104 weeks of history. The later portfolio follows the team's 52-week baseline. The stock selection also differs. Compare models within each table.

[Detailed results](../reports/pair_followup/README.md)
