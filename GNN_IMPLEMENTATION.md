# Graph neural network alpha models and ensembles (assignment 1, Option A)

> **Status, 21 December 2026.** The tables in `reports/gnn/` and the slides in
> `presentation/part_b_presentation.pdf` were rerun on the corrected total-return data and the
> shared ledger introduced in commit `f4467bf`. The numbers quoted in the text below predate
> that correction and have not yet been updated; the method description is unchanged. Where
> the two disagree, `reports/gnn/` is current.

This extends the Transformer suite (`IMPLEMENTATION.md`, `transformer_alpha.py`) with graph
models and with ensembles of graph and Transformer forecasts. Nothing in the Transformer code
is changed: the graph models reuse its panel, labels, split, optimizer and cost rules.

**The question.** The cross-sectional Transformer lets each of 100 stocks attend to all 99
others and has to learn that pattern from about 80 weekly cross-sections per refit. Does it
help to tell the network in advance who is related to whom, by sector and by co-movement?

**The short answer.** We find no evidence that it does. Forecast skill is measured by rank
IC: the Spearman correlation, across stocks in one week, between forecast and realised
residual return, averaged over the 107 test weeks. Across five seeds the GAT on the sector +
correlation graph has a rank IC of 0.015, against 0.021 for the same network with no edges,
0.021 with random edges and 0.023 for the all-pairs Transformer. In four of five seeds the
real graph is slightly worse than no graph. These gaps are smaller than the spread between
seeds. Compared week by week, a benefit of about 0.01 or more would have shown up as a clear
positive difference on 107 weeks; the observed difference is negative. Averaging the
three Transformers lifts rank IC to 0.031; adding the GAT lowers it to 0.028, because the GAT
is both a weaker forecaster than the Transformer and largely a copy of it (rank correlation
0.87). Against the classic ML baseline, the GAT has half the rank IC (0.015 against 0.031) and
a slightly higher Sharpe ratio (0.36 against 0.33); neither difference is statistically
distinguishable from zero. At the portfolio level every strategy here, graph or not, earns a
lower Sharpe ratio on average (0.30 to 0.38) than the same optimizer given no forecast at all
(0.47), and all are well below the market (0.71).

## Run

```sh
python -m unittest discover -s tests -v                    # 38 tests (22 for this extension)
python scripts/run_gnn.py --smoke                          # execution check, about a minute
python scripts/run_gnn.py --seeds 42 123 2024 3407 2025    # full walk-forward
python scripts/summarize_gnn.py results/gnn_suite/full --output reports/gnn
python scripts/reference_portfolios.py results/gnn_suite/full/seed_42 --output reports/gnn
python scripts/plot_gnn_results.py reports/gnn
```

`run_gnn.py` runs the notebook's preprocessing cells, refits the Transformer suite with the
same seed (so every model is evaluated on identical dates and stocks), fits the graph models,
forms the ensembles and backtests everything. Transformer-suite forecasts are cached per seed
(`seed_<n>/base_forecasts.csv`) and reused when the configuration is unchanged. One seed takes
30 to 45 minutes on two CPU cores; the graph models account for roughly a third of that.

The notebook has the same analysis for one seed as "Part 9". `scripts/add_gnn_section.py`
re-applies that section to any version of the notebook, and `--remove` takes it out.

No new dependencies: the graph layers are written in plain PyTorch. `results/` is ignored by
Git, so the per-seed outputs are not in the repository; the aggregates behind every table here
are in `reports/gnn/`.

## Method

**Graphs** are rebuilt at every four-week refit from the *training* rows of that refit only
(83 weeks ending 23 weeks before the refit, so 23 to 26 weeks before the four weekly decisions
that refit serves), so neither the validation weeks used for early stopping nor any evaluation
week influences an edge.

- *Sector edges*: two stocks share the supplied sector label (794 edges; the 31 technology
  names form one dense block).
- *Correlation edges*: each stock proposes its five most positively correlated peers in
  residual returns (pairwise-complete, at least 52 joint weeks); an edge exists if either
  stock proposes it. A residual return is the part of a stock's weekly excess return that its
  Fama-French five-factor exposures do not explain, which is also the label every model
  predicts. Using it for the graph makes edges describe co-movement beyond the common factors.

**Models.** All use the latest 21-feature snapshot, like the cross-sectional Transformer.

| Exported name | Message passing | Parameters |
|---|---|---:|
| GAT sector+corr | Attention over sector and correlation neighbours | 18,945 |
| GAT sector | Attention over sector neighbours | 18,945 |
| GAT corr | Attention over correlation neighbours | 18,945 |
| GAT no edges | Control: each stock attends only to itself | 18,945 |
| GAT random edges | Control: as many edges as sector+corr, placed at random at each refit | 18,945 |
| GCN sector+corr | Two Kipf-Welling layers, fixed degree-normalised neighbour weights | 3,969 |

The GAT is the Part 7 cross-sectional Transformer (width 32, two layers, four heads, same
regression head) with attention masked to a stock's neighbours and itself. With a complete
graph it returns that Transformer's predictions (tested at inference, to 1e-5). So *no edges ->
sector -> corr -> sector+corr -> Transformer (all pairs)* changes nothing but the attention
pattern, and the
random-edge control separates "a sparse graph helps" from "this particular graph helps".
Attention uses scaled dot products, not the additive scoring of the original GAT paper. The
GCN is a simpler model (no feed-forward or residual sublayers), so GAT versus GCN is a
comparison of two architectures, not a clean test of learned attention.

**Training** follows `fit_network` step for step: same seeding, 104-week window, 20 validation
weeks, purged boundaries, date-equal-weighted MSE on percentage-point residual returns, AdamW
(learning rate 0.001, weight decay 0.001), batches of 8 dates, dropout 0.15, gradient clipping
at norm 1, at most 60 epochs, early stopping after 8 epochs without a better validation MSE,
refit from scratch every four weeks. A test checks that `fit_snapshot_model` reproduces
`fit_network` bit for bit when given the Part 7 Transformer. All of these values are inherited
from the Transformer suite and none was tuned for the graph models; the graph's own settings
(five neighbours, 52 joint weeks) were set once.

**Ensembles** are equal-weight averages of forecasts; no weight is fitted to returns.

| Ensemble | Members |
|---|---|
| Transformer ensemble | Transformer, Temporal Transformer, Hybrid Transformer |
| Transformer + GAT ensemble | the three Transformers and GAT sector+corr |
| Transformer + GAT + ML ensemble | the above and the ElasticNet/RF/XGBoost ensemble |
| Transformer + GAT ensemble (z-scored) | as the second, each member standardised per date |

The first two differ only by the graph model, which isolates its marginal contribution. A
plain average lets the member with the most dispersed forecasts dominate, so the z-scored
variant is a robustness check with equal influence per member.

**Evaluation.** `backtest_forecasts` turns any forecast table into weekly portfolio returns
with the shared rules (residual-alpha mean-variance weights, Ledoit-Wolf covariance on the 52
weeks before execution, risk aversion 5, 2% stock cap, 25% sector cap, 10 bps on one-way traded
notional). It reproduces `run_comparison`'s returns from that function's own forecasts to
floating-point tolerance (tested, and asserted in the notebook). Its `covariance_fn` argument
swaps the risk model without refitting any alpha model: pass a function that maps the
pre-execution return history to a covariance matrix, and every stored forecast is re-evaluated
under it. That is the intended route for the experiment that pairs every alpha model with
every covariance estimator.

The four graph models with real edges, the GCN, the edge definitions (k = 5) and the three
plain ensembles were fixed after two-epoch smoke runs. The two controls (no edges, random
edges) and the z-scored ensemble were added on a code reviewer's suggestion while a first full
run of the original list was under way, before any of its results had been produced. Nothing
was added or changed after a full-run result was seen. The evaluation window itself was
already inspected for the Transformer suite, so all comparisons here are exploratory on it.

## Results

Five seeds (42, 123, 2024, 3407, 2025), 107 evaluation weeks realised 2018-11-09 to 2020-11-20,
on the Transformer notebook's own preprocessing (adjusted closes, universe fixed by 2002
volume), which is identical at commits `018ac81` and `61639f6`. Tables are in `reports/gnn/`; the figure is
`reports/gnn/gnn_results.png`. Values are means over seeds, with the standard deviation across
seeds in parentheses. Seeds share one market history: their spread measures training
randomness, not sampling uncertainty over time.

![Forecast skill and portfolio result by model](reports/gnn/gnn_results.png)

Each dot is one seed and each bar the mean of five, the statistic the tables report. Left:
mean weekly rank IC. Right: Sharpe ratio net of costs, with the market and the no-forecast
portfolio as reference lines. Drawn by `scripts/plot_gnn_results.py`.

### Performance

| Strategy | CAGR | Sharpe | Sortino | Max DD | Calmar | Win rate | Turnover | Rank IC | IC t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ML ensemble | 6.6% | 0.33 (0.03) | 0.43 | -34.5% | 0.19 | 60.9% | 0.36 | 0.031 (0.005) | 2.0 |
| Transformer | 7.8% | 0.38 (0.05) | 0.50 | -32.7% | 0.24 | 61.5% | 0.37 | 0.023 (0.011) | 1.4 |
| Temporal Transformer | 6.9% | 0.34 (0.06) | 0.46 | -33.2% | 0.21 | 61.3% | 0.32 | 0.024 (0.010) | 1.5 |
| Hybrid Transformer | 7.9% | 0.37 (0.08) | 0.50 | -33.7% | 0.23 | 61.1% | 0.35 | 0.025 (0.013) | 1.6 |
| MLP ablation | 7.8% | 0.37 (0.06) | 0.50 | -32.8% | 0.24 | 61.7% | 0.36 | 0.014 (0.014) | 0.9 |
| GAT sector+corr | 7.4% | 0.36 (0.03) | 0.48 | -31.9% | 0.23 | 62.2% | 0.36 | 0.015 (0.013) | 0.9 |
| GAT sector | 5.8% | 0.30 (0.06) | 0.40 | -32.7% | 0.18 | 61.9% | 0.36 | 0.014 (0.008) | 0.9 |
| GAT corr | 6.4% | 0.32 (0.08) | 0.42 | -33.2% | 0.19 | 62.4% | 0.37 | 0.017 (0.015) | 1.1 |
| GAT no edges | 6.7% | 0.33 (0.10) | 0.44 | -33.0% | 0.21 | 61.9% | 0.37 | 0.021 (0.014) | 1.3 |
| GAT random edges | 7.8% | 0.38 (0.04) | 0.50 | -32.4% | 0.24 | 62.2% | 0.38 | 0.021 (0.009) | 1.3 |
| GCN sector+corr | 6.5% | 0.34 (0.11) | 0.44 | -30.4% | 0.22 | 61.3% | 0.22 | -0.007 (0.020) | -0.4 |
| Transformer ensemble | 7.6% | 0.37 (0.05) | 0.49 | -33.2% | 0.23 | 62.1% | 0.33 | 0.031 (0.010) | 1.9 |
| Transformer + GAT ensemble | 6.9% | 0.34 (0.05) | 0.45 | -33.0% | 0.21 | 62.1% | 0.33 | 0.028 (0.012) | 1.7 |
| Transformer + GAT + ML ensemble | 7.5% | 0.36 (0.03) | 0.48 | -33.2% | 0.22 | 62.1% | 0.33 | 0.032 (0.008) | 2.0 |
| Transformer + GAT ensemble (z-scored) | 7.4% | 0.36 (0.05) | 0.48 | -32.7% | 0.22 | 62.1% | 0.33 | 0.024 (0.011) | 1.5 |
| Market (Benchmark) | 17.2% | 0.71 (0.00) | 0.98 | -32.3% | 0.53 | 61.7% | 0.00 | — | — |

Net of 10 bps per unit of turnover. Turnover is the weekly one-way traded fraction. "IC t" is
the mean weekly rank IC divided by its standard error over the 107 weeks, averaged over seeds;
that standard error is roughly 0.015 to 0.018 for every model.

Baseline against enhanced, in one line: the ML ensemble has the highest rank IC of any single
model (0.031) and nearly the lowest Sharpe ratio (0.33). Across the 15 strategies the
correlation between mean rank IC and mean Sharpe is only 0.26: at this level of skill,
forecast accuracy and portfolio outcome are barely connected.

### Does the graph help? The first six rows differ only in which stocks may attend to which

| Attention pattern | Rank IC, mean | Rank IC, seed range | Sharpe, mean | Sharpe, seed range |
|---|---:|---:|---:|---:|
| GAT no edges | 0.021 | 0.007 to 0.039 | 0.33 | 0.25 to 0.47 |
| GAT random edges | 0.021 | 0.008 to 0.030 | 0.38 | 0.33 to 0.44 |
| GAT sector | 0.014 | 0.004 to 0.026 | 0.30 | 0.22 to 0.37 |
| GAT corr | 0.017 | 0.001 to 0.036 | 0.32 | 0.22 to 0.41 |
| GAT sector+corr | 0.015 | -0.001 to 0.034 | 0.36 | 0.32 to 0.39 |
| Transformer | 0.023 | 0.012 to 0.035 | 0.38 | 0.30 to 0.44 |
| GCN sector+corr | -0.007 | -0.038 to 0.011 | 0.34 | 0.25 to 0.52 |

- The real graphs are not better than no graph or a random graph. On rank IC the order is
  all pairs (0.023), no edges and random edges (0.021), correlation (0.017), sector +
  correlation (0.015), sector (0.014), and every range overlaps every other.
- Paired week by week, the sector + correlation GAT has a lower rank IC than the no-edge GAT
  in four of five seeds (seed-averaged difference -0.007, t = -1.5), than the random-edge GAT
  in four of five (-0.006, t = -1.4), and than the Transformer in four of five (-0.009,
  t = -2.1). If anything the real graph hurts slightly; it does not help.
- The correlation graph does capture structure: 45% of its edges join stocks in the same
  sector, against 16% for the random graph with the same number of edges. That structure
  just does not improve one-week residual-return forecasts from these features.
- The GCN has no forecast skill (rank IC -0.007). Its forecasts are almost pure sector calls:
  96% of their cross-sectional variance is between sectors, against 21% to 36% for every other
  model and 19% for realised residual returns, and their spread is a third of the others' (6
  bps against 16 to 21). That is what averaging over about 20 neighbours does to
  stock-specific information. Its portfolio lies between minimum variance and the other alpha
  portfolios (turnover 0.22, volatility 22%), and its Sharpe ratio depends on which sectors a
  given seed happens to favour: it has the widest seed range of any model, 0.25 to 0.52.

Graph statistics. Edges, mean degree and sector share are averages over refits and seeds;
the largest degree is the maximum over all refits:

| Model | Edges | Mean degree | Largest degree in any refit | Share of edges within a sector |
|---|---:|---:|---:|---:|
| GAT sector+corr | 973 | 19.5 | 39 | 82% |
| GAT sector | 794 | 15.9 | 30 | 100% |
| GAT corr | 327 | 6.5 | 14 | 45% |
| GAT no edges | 0 | 0.0 | 0 | 0% |
| GAT random edges | 973 | 19.5 | 36 | 16% |
| GCN sector+corr | 973 | 19.5 | 39 | 82% |

### Do ensembles help?

Averaging helps forecast skill; the graph model is not what makes it help.

- Transformer ensemble: rank IC 0.031 against 0.023 to 0.025 for its members (five-seed
  means). Within a seed it beats the average of its members in all five seeds and its best
  member in one. It equals the ML baseline (0.031) and does not exceed it.
- Adding the GAT lowers rank IC in every seed, to 0.028 on average. Adding the GAT and the ML
  ensemble gives 0.032, the highest of the ensembles and the most stable of them across seeds
  (standard deviation 0.008).
- Standardising each member's forecasts before averaging does not raise rank IC (0.024
  against 0.028), so the plain average is not being distorted by one member having larger
  forecasts.
- The GAT is a poor ensemble member for two reasons: it is a weaker forecaster than the
  Transformer (0.015 against 0.023) and it is largely a copy of it. Mean cross-sectional rank
  correlation between forecasts:

| Model | ML | Transf. | Temporal | Hybrid | GAT s+c | GAT none | GAT rand | GCN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ML | 1.00 | 0.61 | 0.57 | 0.56 | 0.56 | 0.59 | 0.60 | 0.18 |
| Transf. | 0.61 | 1.00 | 0.56 | 0.55 | 0.87 | 0.81 | 0.93 | 0.17 |
| Temporal | 0.57 | 0.56 | 1.00 | 0.63 | 0.50 | 0.54 | 0.55 | 0.12 |
| Hybrid | 0.56 | 0.55 | 0.63 | 1.00 | 0.49 | 0.53 | 0.54 | 0.11 |
| GAT s+c | 0.56 | 0.87 | 0.50 | 0.49 | 1.00 | 0.79 | 0.84 | 0.26 |
| GAT none | 0.59 | 0.81 | 0.54 | 0.53 | 0.79 | 1.00 | 0.80 | 0.16 |
| GAT rand | 0.60 | 0.93 | 0.55 | 0.54 | 0.84 | 0.80 | 1.00 | 0.17 |
| GCN | 0.18 | 0.17 | 0.12 | 0.11 | 0.26 | 0.16 | 0.17 | 1.00 |

  The GAT and the random-edge GAT track the cross-sectional Transformer closely (0.87, 0.93):
  restricting attention to graph neighbours changes the forecasts only a little, and the
  models also start from the same initial weights. The temporal and hybrid models are the
  diverse members (about 0.55 with the Transformer).
- None of this reaches the portfolio: the three plain ensembles have Sharpe ratios of 0.34 to
  0.37, the same as their members.

### Statistical significance

Paired 8-week block bootstrap of the annualised mean net-return difference, computed
separately for each seed (2,000 resamples):

| Comparison (annualised mean net return) | Mean difference | Seed range | Seeds with 95% CI above / below zero |
|---|---:|---:|---:|
| Transformer vs ML ensemble | +1.0 pp | -1.3 to +2.9 pp | 0 / 0 of 5 |
| Temporal Transformer vs ML ensemble | +0.2 pp | -1.5 to +3.0 pp | 0 / 0 of 5 |
| Hybrid Transformer vs ML ensemble | +1.2 pp | -0.8 to +3.1 pp | 0 / 0 of 5 |
| MLP ablation vs ML ensemble | +0.9 pp | -1.7 to +3.3 pp | 0 / 0 of 5 |
| GAT sector+corr vs ML ensemble | +0.5 pp | -0.9 to +1.4 pp | 0 / 0 of 5 |
| GAT sector vs ML ensemble | -0.9 pp | -2.4 to +0.4 pp | 0 / 0 of 5 |
| GAT corr vs ML ensemble | -0.5 pp | -3.4 to +2.1 pp | 0 / 0 of 5 |
| GAT no edges vs ML ensemble | -0.1 pp | -2.5 to +3.3 pp | 0 / 0 of 5 |
| GAT random edges vs ML ensemble | +0.9 pp | -0.5 to +1.6 pp | 0 / 0 of 5 |
| GCN sector+corr vs ML ensemble | -0.7 pp | -3.6 to +4.3 pp | 0 / 0 of 5 |
| Transformer ensemble vs ML ensemble | +0.8 pp | -1.7 to +2.5 pp | 0 / 0 of 5 |
| Transformer + GAT ensemble vs ML ensemble | +0.1 pp | -2.3 to +1.6 pp | 0 / 0 of 5 |
| Transformer + GAT + ML ensemble vs ML ensemble | +0.7 pp | -1.0 to +2.2 pp | 0 / 0 of 5 |
| Transformer + GAT ensemble (z-scored) vs ML ensemble | +0.5 pp | -1.5 to +1.8 pp | 0 / 0 of 5 |
| Transformer + GAT ensemble vs Transformer ensemble | -0.7 pp | -1.8 to +0.6 pp | 0 / 1 of 5 |
| GAT sector+corr vs Transformer | -0.5 pp | -1.9 to +0.4 pp | 0 / 0 of 5 |
| GAT sector+corr vs GAT no edges | +0.6 pp | -2.2 to +2.4 pp | 0 / 0 of 5 |
| GAT sector+corr vs GAT random edges | -0.4 pp | -0.9 to +0.4 pp | 0 / 0 of 5 |

One of 90 seed-level intervals excludes zero, and it is negative (Transformer + GAT ensemble
against Transformer ensemble, seed 2025). The 90 are far from independent: they share the same
weeks, mostly the same baseline and the same resampling draws, so the count is not itself a
test. Even with no true differences, four or five exclusions would be expected on average.
The typical half-width is 3.8 percentage points a year, so two years of weekly data cannot
resolve differences of the size seen here. Allowing for that, no difference in this section
is statistically distinguishable from zero. Only mean-return differences are tested; rank-IC
differences are given as paired t-statistics above, and Sharpe differences are not tested.

### Why no model beats the no-forecast portfolio on average

Reference portfolios on the same weeks, stocks and cost model (they do not depend on the seed):

| Portfolio | CAGR | Volatility | Sharpe | Max DD | Turnover |
|---|---:|---:|---:|---:|---:|
| Same optimizer, all forecasts zero (minimum variance) | 9.5% | 21.4% | 0.47 | -27.7% | 0.10 |
| Equal weight over the eligible universe | 11.8% | 26.0% | 0.51 | -33.5% | 0.04 |
| Market | 17.2% | 25.0% | 0.71 | -32.3% | 0.00 |

One strategy-seed in 75 does beat it (the GCN in seed 2025, Sharpe 0.52); no five-seed mean does.

1. **The forecasts are close to noise.** Pooled over stock-weeks, the five-seed mean of
   out-of-sample R-squared against a zero forecast is between -0.19% and +0.03% for every
   model, and positive only for the plain ensembles. The best validation loss is at the first
   epoch in 24% to 48% of fits: in a quarter to a half of refits it never improves after one
   pass over 83 weeks of data.
2. **Trading on them costs money, and they earn nothing before costs either.** Alpha
   portfolios (the GCN aside) turn over 0.32 to 0.38 of the book each week against 0.10
   without forecasts. At 10 bps that is roughly 1.7 to 2.0 percentage points a year in costs
   against 0.5, so 1.2 to 1.5 points of the 1.7 to 3.7 point CAGR gap to the no-forecast
   portfolio is trading cost. The rest is not cost. Adding the costs back, the alpha
   portfolios return roughly 7.7% to 9.8% a year against roughly 10.0% for the no-forecast
   portfolio, and they carry about 24% volatility against 21.4%. The forecast tilt adds risk
   without adding return.
3. **About half the gap to the market is there before any model is involved.** The steps
   down are: market 17.2%; equal weight over the same eligible stocks 11.8%; the optimizer
   with no forecasts 9.5%; the models 5.8% to 7.9%. The first step, 5.4 points, mixes the
   universe (fixed by 2002 trading volume) with the weighting scheme (equal against
   value-weighted). A likely reason is that 2% position caps and an old liquidity universe
   cannot hold the concentrated large-cap exposure of a value-weighted market in 2019 and
   2020, but that is not tested here.
4. **Skill fades from the COVID crash onward** (a split chosen after seeing the results, so
   descriptive only). Mean rank IC by period of realisation, averaged over seeds:

   | Model | Through 2020-02-21 (68 weeks) | From 2020-02-28 (39 weeks) |
   |---|---:|---:|
   | ML ensemble | 0.041 | 0.014 |
   | Transformer | 0.034 | 0.004 |
   | GAT sector+corr | 0.023 | -0.001 |
   | GAT no edges | 0.036 | -0.003 |
   | GAT random edges | 0.033 | -0.002 |
   | Transformer ensemble | 0.035 | 0.025 |
   | Transformer + GAT ensemble | 0.033 | 0.019 |

   The graph conclusion holds in the calmer period too (0.023 with the real graph against
   0.033 to 0.036 for the controls and the Transformer). The single-snapshot neural models
   lose all skill in the second period; the ensembles, which include the two models that see
   12 weeks of history, keep more of it.

Training diagnostics, averaged over refits and seeds:

| Model | Parameters | Mean best epoch | Best validation loss at epoch 1 | Forecast spread (bps) | Out-of-sample R2 vs zero forecast |
|---|---:|---:|---:|---:|---:|
| ML ensemble | — | — | — | 21.4 | -0.035% |
| Transformer | 18,945 | 3.9 | 36% | 17.8 | -0.129% |
| Temporal Transformer | 19,329 | 5.6 | 24% | 19.9 | -0.082% |
| Hybrid Transformer | 36,417 | 5.2 | 33% | 20.9 | -0.041% |
| MLP ablation | 1,857 | 5.1 | 38% | 17.5 | -0.143% |
| GAT sector+corr | 18,945 | 2.6 | 44% | 16.3 | -0.131% |
| GAT sector | 18,945 | 2.4 | 48% | 15.9 | -0.132% |
| GAT corr | 18,945 | 2.5 | 40% | 16.8 | -0.168% |
| GAT no edges | 18,945 | 3.6 | 41% | 17.3 | -0.129% |
| GAT random edges | 18,945 | 3.7 | 33% | 17.9 | -0.143% |
| GCN sector+corr | 3,969 | 3.3 | 39% | 6.2 | -0.187% |
| Transformer ensemble | — | — | — | 17.0 | +0.014% |
| Transformer + GAT ensemble | — | — | — | 16.0 | +0.003% |
| Transformer + GAT + ML ensemble | — | — | — | 15.9 | +0.031% |
| Transformer + GAT ensemble (z-scored) | — | — | — | 15.9 | -0.037% |

Graph models with real edges reach their best validation loss earlier (mean best epoch 2.4
to 2.6) than the no-edge and random-edge controls (3.6, 3.7) and the Transformer (3.9), and
produce slightly less dispersed forecasts. One reading is that attention over genuine peers
fits sector- and cluster-level noise in the training weeks faster. That is a hypothesis; no
experiment here tests it. Training loss was not logged, so there are no learning curves.

### Changing the risk model moves one seed's result about as much as changing the alpha model (exploratory)

`backtest_forecasts(..., covariance_fn=...)` re-evaluated the stored seed-42 forecasts with a
diagonal covariance (each stock's own 52-week variance, no correlations) in place of
Ledoit-Wolf:

| Forecasts | Sharpe, Ledoit-Wolf | Sharpe, diagonal | CAGR, Ledoit-Wolf | CAGR, diagonal |
|---|---:|---:|---:|---:|
| ML ensemble | 0.32 | 0.46 | 6.4% | 10.9% |
| Transformer ensemble | 0.35 | 0.53 | 7.2% | 13.4% |
| Transformer + GAT ensemble | 0.37 | 0.52 | 7.8% | 13.0% |
| GAT sector+corr | 0.35 | 0.46 | 7.1% | 11.0% |

Changing the covariance moved the Sharpe ratio by 0.11 to 0.18 for these four. For scale,
the spread between alpha models is 0.08 between five-seed means and 0.22 within seed 42 (GAT
sector 0.22 to Hybrid Transformer 0.44), so the two effects are of similar size. Under
Ledoit-Wolf, adding forecasts lowers the Sharpe ratio (0.47 without, 0.32 to 0.37 with, seed
42). The diagonal results (0.46 to 0.53) are no better than equal weight (0.51), and no
diagonal no-forecast portfolio was run, so they do not show the forecasts earning anything
under either risk model. This is one seed on a holdout that has been looked at many times: a
lead for the covariance work to test, not a result. It also does not agree with the group's
covariance study, which uses a different optimizer and return convention on development weeks
only (2013 to October 2018): there a zero-correlation matrix gives a slightly lower Sharpe
ratio than Ledoit-Wolf (1.16 against 1.22, `research/covariance_matrix_experiments.md`). The
two are not comparable, and the larger, holdout-free study should carry more weight.

### Overfitting risks and what was done about them

- *Small sample, flexible model.* About 8,300 stock-weeks per fit for 18,945 parameters.
  Mitigation: dropout 0.15, weight decay, gradient clipping, early stopping on a purged
  chronological validation block, refits from scratch. Early stopping binds almost
  immediately (mean best epoch 2.4 to 5.6 of 60); the separate contribution of each
  regulariser was not tested.
- *Graph leakage.* Edges are estimated from training rows only; a test spies on the rows
  passed to graph construction and another checks forecasts are unchanged when every row at or
  after the decision is overwritten.
- *Selection on the holdout.* Architectures, k and ensembles were fixed before any full-run
  result (see Method); nothing was tuned afterwards and all five prespecified seeds are
  reported. The
  window itself had already been inspected for the Transformer suite, and 15 strategies are
  compared on it without a multiplicity adjustment, so even a "significant" gap here would
  have needed confirmation on fresh data.
- *Seed luck.* Single-seed conclusions would have been wrong in both directions: seed 42
  alone shows the GAT matching the Transformer on rank IC (0.034 against 0.035), seed 2025
  alone shows it with none (-0.001 against 0.012).

### What would be worth trying next

- Align the notebook with the corrected return convention, rerun, and then, once the team
  agrees to open the assignment window for it, repeat the covariance comparison across all
  seeds with the group's covariance estimators through `covariance_fn`.
- Add a turnover penalty or trade only when the forecast change is large: cost drag is the
  most direct lever at this level of skill.
- Give graph models the 12-week history the temporal models use, and test k and a
  point-in-time industry graph, on a period not yet inspected.

## Limitations specific to this extension

- **Two return conventions now coexist in the repository.** This extension follows the
  Transformer notebook (adjusted closes, fixed universe), so it is directly comparable with
  the Transformer suite and not with the forward-residual baseline in `backtest.py`, which
  reinvests distributions and uses a rolling universe. `RESEARCH_CHANGES.md` states that its
  correction does not change the Transformer notebook. Of the seven large distribution events
  it lists, one (BIIB, 2017-02-03) involves a stock in the fixed universe during a week these
  models train on, and none falls in the evaluation window; smaller dividend-sized
  discrepancies were not measured here. If the notebook's preprocessing is aligned with the
  corrected convention, every forecast here must be regenerated; the code needs no change.
- **Holdout use.** `RESEARCH_CHANGES.md` asks for development dates only until the team opens
  the assignment window. Like the Transformer suite, these runs were evaluated on that window
  (before that guidance reached `main`). No choice here was made from those results, but the
  window is no longer untouched for the models in this document.
- **One graph definition.** k = 5 and the 52-week minimum were set once and not tuned. No
  sensitivity analysis over k was run.
- **Stale edges.** The graph ends 23 to 26 weeks before each decision, the price of keeping
  validation rows out of it. Faster-moving relationships are missed.
- **Loss.** Models are trained on squared error of residual returns, like the Transformer
  suite, and judged on rank IC. A ranking loss was not tried.
- **One event dominates risk.** Every drawdown figure is the March 2020 crash.
- **Static sectors.** Sector labels are the supplied current classification, not point-in-time.
- **Snapshot inputs.** Graph models see one week of features. A temporal encoder followed by
  graph attention (the analogue of the Hybrid Transformer) was not built.
- **Significance.** Bootstrap intervals are per seed, on mean-return differences, without
  adjustment for the number of comparisons on a holdout that had already been inspected.
- **Environment.** Results were produced with Python 3.13, torch 2.16, numpy 2.5 and pandas
  3.0, which is newer than `requirements-transformer.txt` pins. All 38 tests pass there.
- **Notebook outputs.** Part 9 in the notebook covers one seed and, like the rest of the
  notebook, has no embedded outputs until someone executes it in Jupyter.

## Validation

`tests/test_gnn_alpha.py` (22 tests) covers: sector and correlation graph construction against
a pandas reference with missing data; the edge count of the random control; that walk-forward
graphs receive training rows only; equivariance to relabelling stocks together with the graph;
that stocks without features send no messages; finite outputs and train/inference agreement
under arbitrary missing-data patterns; the two-hop receptive field; equality of the
complete-graph GAT with the Part 7 Transformer; a hand-computed GCN layer; bit-identical
training parity with `fit_network`; independence of fits and forecasts from every row at or
after the decision; reproduction of `run_comparison`'s portfolio returns to floating-point
tolerance; a CSV round trip of forecasts; independence from ticker order; ensemble arithmetic;
and the covariance hook.

An independent review of the code before the final runs found no look-ahead and no incorrect
result. It did find a crash under a missing-data pattern that does not occur in this dataset;
that was fixed before the runs reported here. For seeds 42 and 123, the 13 strategies that
existed both before and after the fix have identical forecasts and metrics. A second
independent review then checked the numbers in this document against the stored results; the
statistics added afterwards at its suggestion (paired rank-IC differences, sector share of
forecast variance, the period split) were recomputed from the same stored results.
