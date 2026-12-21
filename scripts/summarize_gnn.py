"""Aggregate ``scripts/run_gnn.py`` outputs across seeds without pooling weekly observations.

    python scripts/summarize_gnn.py results/gnn_suite/full [more batch folders] --output reports/gnn

Each batch folder holds ``seed_<n>/`` folders. Seed dispersion measures sensitivity to training
randomness on one market history; it is not a time-series confidence interval. Those come from
the per-seed paired block bootstrap, which is summarised here but never averaged into one test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

PAIRS = [('GAT sector+corr', 'GAT no edges'), ('GAT sector+corr', 'GAT random edges'),
         ('GAT sector+corr', 'Transformer'), ('Transformer ensemble', 'ML ensemble'),
         ('Transformer + GAT ensemble', 'Transformer ensemble')]
PERIOD_SPLIT = '2020-02-21'  # Last realisation date before the COVID crash weeks; chosen post hoc.
METRICS = ['CAGR', 'Volatility', 'Sharpe', 'Sortino', 'Max Drawdown', 'Calmar', 'Win Rate',
           'Avg Turnover', 'Avg Cost (bps)', 'Mean Rank IC', 'Rank IC t-stat']


def seed_folders(batches):
    folders = sorted((p for b in batches for p in Path(b).glob('seed_*') if (p / 'config.json').exists()),
                     key=lambda p: int(p.name.split('_')[1]))
    if len({p.name for p in folders}) != len(folders):
        raise ValueError('The same seed appears in more than one batch folder')
    return folders


def comparable(config):
    experiment = {k: v for k, v in config['experiment'].items() if k != 'seed'}
    skip = ('experiment', 'python', 'torch', 'numpy', 'pandas', 'transformer_forecasts')
    return json.dumps({**{k: v for k, v in config.items() if k not in skip},
                       'experiment': experiment}, sort_keys=True)


def out_of_sample_r2(forecasts):
    """1 - SSE / sum(realized^2): accuracy against a zero forecast, pooled over stock-weeks."""
    frame = forecasts.dropna(subset=['realized_alpha'])
    error = (frame['predicted_alpha'] - frame['realized_alpha']) ** 2
    return 1 - error.groupby(frame['model'], sort=False).sum() / (frame['realized_alpha'] ** 2).groupby(
        frame['model'], sort=False).sum()


def paired_rank_ic(weekly):
    """Week-by-week rank-IC differences: per-seed means, and a t-statistic on the seed-averaged series."""
    ic = weekly.pivot_table(index=['seed', 'date'], columns='model', values='rank_ic')
    rows = []
    for first, second in PAIRS:
        difference = ic[first] - ic[second]
        by_seed = difference.groupby(level='seed').mean()
        series = difference.groupby(level='date').mean()
        rows.append({'model': first, 'versus': second, 'mean_difference': series.mean(),
                     't_stat': series.mean() / series.std(ddof=1) * np.sqrt(series.count()),
                     'seeds_negative': int((by_seed < 0).sum()), 'seeds': len(by_seed),
                     **{f'seed_{seed}': value for seed, value in by_seed.items()}})
    return pd.DataFrame(rows)


def rank_ic_by_period(weekly):
    ic = weekly.dropna(subset=['rank_ic']).copy()
    late = pd.to_datetime(ic['date']) > pd.Timestamp(PERIOD_SPLIT)
    ic['period'] = np.where(late, f'after {PERIOD_SPLIT}', f'through {PERIOD_SPLIT}')
    table = ic.groupby(['model', 'period', 'seed'], sort=False)['rank_ic'].mean().groupby(
        level=['model', 'period'], sort=False).mean().unstack('period')
    weeks = ic.loc[ic['seed'] == ic['seed'].iloc[0]].drop_duplicates('date').groupby('period')['date'].count()
    return table.rename(columns={name: f'{name} ({weeks[name]} weeks)' for name in table.columns})


def between_sector_share(forecasts, sectors):
    """Share of the cross-sectional variance of forecasts (and of realised alpha) that is between sectors."""
    frame = forecasts.assign(sector=forecasts['ticker'].map(sectors))
    realised = frame.loc[frame['model'] == frame['model'].iloc[0]].assign(model='Realised residual return')
    realised = realised.assign(predicted_alpha=realised['realized_alpha']).dropna(subset=['predicted_alpha'])
    frame = pd.concat([frame, realised], ignore_index=True)
    keys = [frame['model'], frame['decision_date']]
    total = frame.groupby(keys, sort=False)['predicted_alpha'].var(ddof=0)
    sector_mean = frame.groupby([*keys, frame['sector']], sort=False)['predicted_alpha'].transform('mean')
    between = sector_mean.groupby(keys, sort=False).var(ddof=0)
    return (between / total).groupby(level='model', sort=False).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('batches', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folders = seed_folders(args.batches)
    if not folders:
        raise SystemExit('No completed seed folders found')
    configs = [json.loads((f / 'config.json').read_text()) for f in folders]
    if len({comparable(c) for c in configs}) != 1:
        raise ValueError('Seed runs have different experimental configurations')
    seeds = [c['experiment']['seed'] for c in configs]
    args.output.mkdir(parents=True, exist_ok=True)

    metrics, bootstrap, correlation, graphs, training, r2, weekly, dispersion = [], [], [], [], [], [], [], []
    sector_share = []
    root = Path(__file__).resolve().parents[1]
    sectors = pd.read_csv(root / 'sp500_metadata.csv').set_index('ticker')['sector']
    for seed, folder in zip(seeds, folders):
        metrics.append(pd.read_csv(folder / 'performance_metrics.csv').assign(seed=seed))
        bootstrap.append(pd.read_csv(folder / 'paired_bootstrap.csv').assign(seed=seed))
        correlation.append(pd.read_csv(folder / 'forecast_rank_correlation.csv', index_col=0))
        graphs.append(pd.read_csv(folder / 'graph_log.csv').assign(seed=seed))
        training.append(pd.read_csv(folder / 'training_log.csv').assign(seed=seed))
        forecasts = pd.read_csv(folder / 'alpha_forecasts.csv')
        r2.append(out_of_sample_r2(forecasts).rename(seed))
        sector_share.append(between_sector_share(forecasts, sectors).rename(seed))
        dispersion.append(pd.read_csv(folder / 'forecast_dispersion.csv', index_col=0).iloc[:, 0].rename(seed))
        weekly.append(pd.read_csv(folder / 'weekly_returns.csv').assign(seed=seed))
    metrics = pd.concat(metrics, ignore_index=True)
    order = list(dict.fromkeys(metrics['Strategy']))
    weekly = pd.concat(weekly, ignore_index=True)
    if weekly.groupby(['seed', 'model'])['date'].apply(tuple).nunique() != 1:
        raise ValueError('Seed runs must have identical evaluation dates')

    long = metrics.melt(id_vars=['seed', 'Strategy'], value_vars=METRICS, var_name='metric')
    stats = long.groupby(['Strategy', 'metric'], sort=False)['value'].agg(['mean', 'std', 'min', 'max', 'count'])
    stats.reset_index().to_csv(args.output / 'metrics_summary_long.csv', index=False)
    stats['mean'].unstack('metric').loc[order, METRICS].to_csv(args.output / 'metrics_mean.csv')
    stats['std'].unstack('metric').loc[order, METRICS].to_csv(args.output / 'metrics_seed_std.csv')
    metrics.to_csv(args.output / 'metrics_by_seed.csv', index=False)

    bootstrap = pd.concat(bootstrap, ignore_index=True)
    bootstrap.to_csv(args.output / 'paired_bootstrap_by_seed.csv', index=False)
    pairs = bootstrap.groupby(['model', 'versus'], sort=False).agg(
        seeds=('seed', 'count'), mean_annual_difference=('annual_mean_difference', 'mean'),
        min_annual_difference=('annual_mean_difference', 'min'),
        max_annual_difference=('annual_mean_difference', 'max'),
        seeds_ci_above_zero=('ci_low', lambda v: int((v > 0).sum())),
        seeds_ci_below_zero=('ci_high', lambda v: int((v < 0).sum())))
    pairs.reset_index().to_csv(args.output / 'paired_bootstrap_summary.csv', index=False)

    (sum(correlation) / len(correlation)).to_csv(args.output / 'forecast_rank_correlation_mean.csv')
    graphs = pd.concat(graphs, ignore_index=True)
    graphs.groupby('model', sort=False)[['edges', 'mean_degree', 'max_degree', 'isolated', 'same_sector_share']].agg(
        ['mean', 'min', 'max']).to_csv(args.output / 'graph_summary.csv')
    training = pd.concat(training, ignore_index=True)
    training.groupby('model', sort=False).agg(
        fits=('best_epoch', 'count'), mean_best_epoch=('best_epoch', 'mean'),
        share_best_epoch_1=('best_epoch', lambda v: float((v == 1).mean())),
        mean_validation_mse_pct=('validation_mse_pct', 'mean'),
        parameters=('parameter_count', 'first')).to_csv(args.output / 'training_summary.csv')
    r2 = pd.concat(r2, axis=1)
    r2.assign(mean=r2.mean(axis=1), min=r2.min(axis=1), max=r2.max(axis=1)).to_csv(args.output / 'out_of_sample_r2.csv')
    pd.concat(dispersion, axis=1).mean(axis=1).rename('mean_cross_sectional_std').to_csv(
        args.output / 'forecast_dispersion.csv')

    paired_rank_ic(weekly).to_csv(args.output / 'paired_rank_ic.csv', index=False)
    rank_ic_by_period(weekly).to_csv(args.output / 'rank_ic_by_period.csv')
    pd.concat(sector_share, axis=1).mean(axis=1).rename('between_sector_share').to_csv(
        args.output / 'forecast_between_sector_share.csv')
    costs = weekly.groupby(['model', 'seed'], sort=False)[['return', 'cost']].mean().groupby(level='model', sort=False).mean() * 52
    volatility = weekly.groupby(['model', 'seed'], sort=False)['return'].std().groupby(level='model', sort=False).mean() * np.sqrt(52)
    costs.assign(volatility=volatility).rename(columns={'return': 'annual_mean_net_return', 'cost': 'annual_cost'}).to_csv(
        args.output / 'cost_and_volatility.csv')
    # Seed-mean weekly returns per model: a descriptive curve, not an investable strategy.
    mean_weekly = weekly.groupby(['model', 'date'], sort=False)['return'].mean().unstack('model')[order]
    mean_weekly.to_csv(args.output / 'weekly_returns_seed_mean.csv')
    (args.output / 'summary_config.json').write_text(json.dumps({
        'seeds': seeds, 'folders': [str(f) for f in folders],
        'evaluation_weeks': configs[0]['evaluation_weeks'],
        'first_realized': configs[0]['first_realized'], 'last_realized': configs[0]['last_realized']}, indent=2))
    table = stats['mean'].unstack('metric').loc[order, ['CAGR', 'Sharpe', 'Max Drawdown', 'Avg Turnover',
                                                         'Mean Rank IC', 'Rank IC t-stat']]
    print(f'Seeds: {seeds}; weeks: {configs[0]["evaluation_weeks"]}')
    print(table.round(3).to_string())


if __name__ == '__main__':
    main()
