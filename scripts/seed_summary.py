"""Aggregate matched-seed experiment metrics without pooling weekly observations."""
import json
from pathlib import Path

import pandas as pd


def summarize_seeds(batch_dir, seeds, baseline='ML ensemble'):
    batch_dir = Path(batch_dir)
    metric_frames, ic_rows = [], []
    reference_dates = None
    reference_config = None
    reference_models = None
    for seed in seeds:
        folder = batch_dir / f'seed_{seed}'
        config = json.loads((folder / 'config.json').read_text())
        if config['experiment']['seed'] != seed:
            raise ValueError(f'Seed mismatch in {folder}')
        comparable = {**config, 'experiment': dict(config['experiment'])}
        comparable['experiment'].pop('seed')
        comparable.pop('forecast_source', None)
        if reference_config is None:
            reference_config = comparable
        elif comparable != reference_config:
            raise ValueError('Seed runs have different experimental configurations')
        frame = pd.read_csv(folder / 'performance_metrics.csv')
        frame.insert(0, 'seed', seed)
        metric_frames.append(frame)
        model_names = frame['Strategy'].tolist()
        if reference_models is None:
            reference_models = model_names
        elif set(model_names) != set(reference_models):
            raise ValueError('Seed runs must compare identical model sets')
        for name in model_names:
            filename = name.split()[0].lower() + '_weekly.csv'
            weekly = pd.read_csv(folder / filename)
            dates = weekly['date'].tolist()
            if reference_dates is None:
                reference_dates = dates
            elif dates != reference_dates:
                raise ValueError('Seed runs must have identical evaluation dates')
            ic_rows.append({'seed': seed, 'Strategy': name,
                            'Mean Rank IC': weekly['rank_ic'].mean()
                            if 'rank_ic' in weekly else float('nan')})
    metrics = pd.concat(metric_frames, ignore_index=True).merge(
        pd.DataFrame(ic_rows), on=['seed', 'Strategy'], validate='one_to_one')
    long = metrics.melt(id_vars=['seed', 'Strategy'], var_name='metric', value_name='value')
    summary = long.groupby(['Strategy', 'metric'])['value'].agg(
        ['count', 'mean', 'std', 'min', 'max']).reset_index()
    # Match each model to its own seed's baseline; seed dispersion is not a time-series CI.
    paired = []
    for seed in seeds:
        table = metrics.loc[metrics['seed'] == seed].set_index('Strategy')
        for model in reference_models:
            if model == baseline or model.endswith('(Benchmark)'):
                continue
            row = {'seed': seed, 'model': model}
            for metric in ['CAGR', 'Sharpe', 'Sortino', 'Max Drawdown', 'Mean Rank IC']:
                row[metric + ' difference'] = table.loc[model, metric] - table.loc[baseline, metric]
            paired.append(row)
    differences = pd.DataFrame(paired)
    diff_long = differences.melt(id_vars=['seed', 'model'], var_name='metric', value_name='value')
    difference_summary = diff_long.groupby(['model', 'metric'])['value'].agg(
        count='count', mean='mean', std='std', min='min', max='max',
        fraction_positive=lambda values: (values > 0).mean()).reset_index()
    metrics.to_csv(batch_dir / 'metrics_by_seed.csv', index=False)
    summary.to_csv(batch_dir / 'metrics_summary.csv', index=False)
    differences.to_csv(batch_dir / 'baseline_differences_by_seed.csv', index=False)
    difference_summary.to_csv(batch_dir / 'baseline_differences_summary.csv', index=False)
    return summary
