# Part C speaking outline

**10. Why risk?** Part B gave us a puzzle. The optimizer earned a 0.58 Sharpe without a return forecast, ahead of the best individual forecast at 0.52. It still needed to predict which stocks would fall together. We wanted to know whether learning those relationships could improve the portfolio. Even with 104 observations, the raw matrix implied that the riskiest direction had about 245,000 times as much variance as the safest. We suspected some of that apparent safety was estimation noise.

**11. What could a network learn?** We trained an autoencoder to describe thousands of correlations with a few shared patterns and reconstruct a smoother matrix. The variational autoencoder represents uncertainty in each stock's exposure to those patterns. During training it tries plausible alternative exposures so the reconstruction can tolerate estimation error. Four patterns gave us 400 exposures and reduced the median condition number to 78. But a stable matrix can still be wrong.

**12. How would we tell?** We checked the next week's returns. The raw sample and VAE had nearly identical average errors across pairs, yet the raw matrix treated some moves as enormous surprises. We used Gaussian quasi-likelihood loss, or QLIKE, to penalize those misses while discouraging inflated risk forecasts. That gave the VAE a large win against the unstable sample. Would any reasonable smoothing method have done as well?

**13. Which part helped?** The VAE beat a simple four-component reconstruction but barely moved the score relative to the same network trained without sampling and its distribution penalty. The sector model did even better. When we held the return forecasts fixed and traded, the VAE gained just 0.25 basis points per year against its deterministic counterpart. We had two explanations to investigate. Perhaps little predictable information remained, or perhaps the portfolio could not use it.

**14. How much information might remain?** We deliberately gave a conventional model future data. Most of its apparent improvement disappeared when we excluded the very week being scored. A smaller gain remained, so we asked whether even that knowledge would matter to an investor. Neither diagnostic tells us how much we could actually predict.

**15. When would the information matter?** A correction to the overall level of risk improved QLIKE without changing minimum-variance weights. And the delayed hindsight information was worth about 22 basis points of modeled annual risk savings in stock hedges but only 2 in the long-only portfolio. That gave us a reason to check holdings and realized risk separately in Part B's portfolio.

**16. What happened in the final test?** We removed alpha and changed only the covariance estimate. Against Ledoit–Wolf, the VAE lowered QLIKE and moved about a tenth of capital, yet the annual volatility reduction was only 0.07 percentage points and its interval crossed zero. Against the deterministic network, only 0.06% of capital moved. The two comparisons explain why similar portfolio results can arise for different reasons.

**17. What would we use?** Both portfolios lost about 28% in the COVID sell-off. We would keep Ledoit–Wolf for this mandate. Our evidence supports denoising and gives little reason to pay for variational training here. The final window covers one shock and one constrained portfolio.

The development numbers come from the [matrix reconstruction study](../research/covariance_matrix_experiments.md), [hindsight diagnostics](../research/covariance_evidence_review.md) and [calibration tests](../research/covariance_methodology.md). The [final comparison](../reports/holdout/README.md) uses a different universe rule and objective.
