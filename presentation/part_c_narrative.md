# Part C | Option B speaking notes

## 10. Why the risk estimate matters

(0:30) In Part B the portfolio did quite well without an alpha signal. That made us ask whether we could improve the risk estimate instead. If two stocks always move together, splitting our money between them buys us no diversification. If we underestimate how closely they move together, we think we are safer than we really are.

## 11. How the VAE reconstructs covariance

(0:45) Imagine a broad market move that affects most stocks. PCA finds patterns like that in historical returns. The VAE learns how much weight to give each pattern and how much its estimated stock exposures might vary. We want the reconstruction to work even when those estimates are a little off. For trading we turn off the random variation. We trained on past estimates and judged the portfolios using subsequent returns.

## 12. What changed in the portfolio

(0:35) We gave each risk matrix to the same optimizer without return forecasts. About one dollar in ten was allocated differently on an average date, so the model did change the portfolio. But volatility barely moved and the Sharpe ratios were the same to two decimals. Over these two years we could not establish an advantage large enough to justify the extra complexity.

## If asked

**Why use Ledoit–Wolf for training and comparison?** We needed a smoother historical target because the true covariance is unknown. We trained the VAE to approximate a 104-week Ledoit–Wolf correlation matrix through four components. Our practical comparison was Part B's existing 52-week Ledoit–Wolf covariance. The lookbacks differ, so this tests replacing the risk model as a whole.

**What went into the optimizer?** For each pair, we multiplied the reconstructed correlation by both stocks' trailing 52-week volatilities. This gives a covariance. Repeating that for every pair gives the risk matrix.

**How do we know the change was small?** Annual volatility fell from 21.52% to 21.45%. We compared the portfolios on the same weeks. The uncertainty interval includes both a small increase and a reduction in risk.

[Full results and methods](../reports/holdout/README.md)
