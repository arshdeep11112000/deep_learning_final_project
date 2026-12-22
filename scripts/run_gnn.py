"""Run the graph-model extension: GAT/GCN forecasts, ensembles with the Transformer suite, backtests.

Preprocessing comes from the notebook cells that precede its experiment cell, exactly as
``scripts/run_notebook.py`` does, so both runners see identical features, labels and returns.

    python scripts/run_gnn.py --smoke                       # execution check only
    python scripts/run_gnn.py --seeds 42 123 2024 3407 2025 # full walk-forward, five seeds
    python scripts/run_gnn.py --transformer-forecasts results/transformer_suite/full/alpha_forecasts.csv

Without ``--transformer-forecasts`` the Transformer suite is refit here with the same seed, so
ensembles and comparisons use forecasts made on identical dates and stocks. Its forecasts are
written to ``seed_<n>/base_forecasts.csv`` as soon as they exist and reused on a rerun when the
stored configuration matches, so changing only graph code does not repeat the expensive part.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import re
import sys


def read_forecasts(source):
    """Preserve the exact floats handed to the optimizer on replay."""
    import pandas as pd
    return pd.read_csv(source, parse_dates=['decision_date'], float_precision='round_trip')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--smoke', action='store_true', help='Five evaluation weeks and two training epochs')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42])
    parser.add_argument('--history-weeks', type=int, default=12,
                        help='Shared eligibility window; keep equal to the Transformer suite (default 12)')
    parser.add_argument('--graph-k', type=int, default=5, help='Correlation neighbours proposed per stock')
    parser.add_argument('--start', default='2018-11-01')
    parser.add_argument('--transformer-forecasts', type=Path,
                        help='alpha_forecasts.csv from run_notebook.py for the SAME single seed (the file '
                             'does not record its seed, so this cannot be verified); skips refitting it')
    parser.add_argument('--output', type=Path, help='Output folder (default results/gnn_suite/<mode>)')
    args = parser.parse_args()
    if args.transformer_forecasts is not None and len(args.seeds) != 1:
        parser.error('--transformer-forecasts belongs to one seed')
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('--seeds must be unique')
    return args


def slug(name):
    return re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(root / '.mplconfig'))
    sys.stdout.reconfigure(line_buffering=True)
    import torch  # Before other OpenMP users, as in the notebook.
    import numpy as np
    import pandas as pd
    from IPython.display import display
    from transformer_alpha import (ExperimentConfig, NEURAL_ARCHITECTURES, run_comparison,
                                   paired_block_bootstrap)
    from gnn_alpha import (ENSEMBLES, GRAPH_ARCHITECTURES, STANDARDIZED_ENSEMBLES, add_ensembles,
                           backtest_forecasts, forecast_correlation, forecast_dispersion, graph_forecasts)
    base_models = ['ML ensemble', *NEURAL_ARCHITECTURES]

    notebook = json.loads((root / 'systematic_equity_strategy_alpha.ipynb').read_text())
    sources = [''.join(c['source']) if c['cell_type'] == 'code' else None for c in notebook['cells']]
    boundary = [i for i, s in enumerate(sources) if s and 'from transformer_alpha import ExperimentConfig, run_comparison' in s]
    metrics_cell = [i for i, s in enumerate(sources) if s and 'def compute_performance_metrics' in s]
    if len(boundary) != 1 or len(metrics_cell) != 1:
        raise ValueError('Cannot identify the notebook experiment or metrics cell')
    namespace = {'__name__': '__main__', 'display': display}
    for i in [*range(boundary[0]), metrics_cell[0]]:
        if sources[i]:
            exec(compile(sources[i], f'notebook-cell-{i}', 'exec'), namespace)
    import matplotlib.pyplot as plt
    plt.close('all')
    features = {name: frame.shift(1) for name, frame in namespace['tech_features_zscore'].items()}
    target, returns = namespace['target_alpha'], namespace['weekly_returns']
    factors, sectors = namespace['ff_weekly'], namespace['sector_map']
    metrics_fn = namespace['compute_performance_metrics']

    mode = 'smoke' if args.smoke else 'full'
    batch = args.output or root / 'results' / 'gnn_suite' / mode
    batch.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    for seed in args.seeds:
        config = ExperimentConfig(seed=seed, history_weeks=args.history_weeks,
                                  epochs=2 if args.smoke else 60, patience=2 if args.smoke else 8)
        limit = 5 if args.smoke else None
        out = batch / f'seed_{seed}'
        out.mkdir(parents=True, exist_ok=True)
        print(f'\n=== seed {seed} ({mode}) ===', flush=True)
        base_key = json.dumps({'experiment': asdict(config), 'start': args.start, 'max_periods': limit,
                               'universe': list(namespace['universe'])}, sort_keys=True)
        cached = out / 'base_forecasts.csv'
        if args.transformer_forecasts is not None:
            base = read_forecasts(args.transformer_forecasts)
            base_log, base_source = pd.DataFrame(), f'external file {args.transformer_forecasts}'
        elif cached.exists() and (out / 'base_config.json').read_text() == base_key:
            base = read_forecasts(cached)
            base_log = pd.read_csv(out / 'base_training_log.csv')
            base_source = 'reused from an earlier run with this exact configuration'
            print(f'Reusing {cached}', flush=True)
        else:
            _, base_log, base = run_comparison(features, target, returns, factors, sectors,
                                               config, start=args.start, max_periods=limit)
            base.to_csv(cached, index=False)
            base_log.to_csv(out / 'base_training_log.csv', index=False)
            (out / 'base_config.json').write_text(base_key)
            base_source = 'refit here'
        base = base.loc[base['model'].isin(base_models)]
        if set(base['model']) != set(base_models):
            raise ValueError(f'Transformer-suite forecasts must cover exactly {base_models}')
        graph_key = json.dumps({'base': base_key, 'graph_k': args.graph_k}, sort_keys=True)
        graph_cache = out / 'graph_forecasts.csv'
        if graph_cache.exists() and (out / 'graph_config.json').exists() \
                and (out / 'graph_config.json').read_text() == graph_key:
            graph = pd.read_csv(graph_cache, parse_dates=['decision_date'])
            graph_log = pd.read_csv(out / 'graph_training_log.csv')
            graphs = pd.read_csv(out / 'graph_log.csv')
            print(f'Reusing {graph_cache}', flush=True)
        else:
            graph, graph_log, graphs = graph_forecasts(features, target, returns, sectors, config,
                                                       start=args.start, max_periods=limit, k=args.graph_k)
            # Saved before the backtest so a later failure does not cost the training time.
            graph.to_csv(graph_cache, index=False)
            graph_log.to_csv(out / 'graph_training_log.csv', index=False)
            graphs.to_csv(out / 'graph_log.csv', index=False)
            (out / 'graph_config.json').write_text(graph_key)
        forecasts = add_ensembles(pd.concat([base, graph], ignore_index=True))
        results = backtest_forecasts(forecasts, target, returns, factors, sectors, config)

        dates = results['ML ensemble'].index
        rf_annual = factors.loc[dates, 'RF'].mean() * 52
        rows = []
        for name, frame in results.items():
            row = {'Strategy': name, **metrics_fn(frame, rf_annual=rf_annual, rf_returns=factors.loc[frame.index, 'RF'])}
            if 'rank_ic' in frame:
                ic = frame['rank_ic']
                row['Mean Rank IC'] = ic.mean()
                row['Rank IC t-stat'] = ic.mean() / ic.std(ddof=1) * np.sqrt(ic.count())
            rows.append(row)
        metrics = pd.DataFrame(rows).set_index('Strategy')
        comparisons = [(name, 'ML ensemble') for name in results
                       if name not in ('ML ensemble', 'Market (Benchmark)')]
        comparisons += [('Transformer + GAT ensemble', 'Transformer ensemble'),
                        ('GAT sector+corr', 'Transformer'), ('GAT sector+corr', 'GAT no edges'),
                        ('GAT sector+corr', 'GAT random edges')]
        bootstrap = pd.DataFrame([{'model': a, 'versus': b, **paired_block_bootstrap(
            results[a]['return'], results[b]['return'], seed=42)} for a, b in comparisons
            if a in results and b in results])

        metrics.to_csv(out / 'performance_metrics.csv')
        bootstrap.to_csv(out / 'paired_bootstrap.csv', index=False)
        pd.concat([base_log, graph_log], ignore_index=True).to_csv(out / 'training_log.csv', index=False)
        graphs.to_csv(out / 'graph_log.csv', index=False)
        forecasts.to_csv(out / 'alpha_forecasts.csv', index=False)
        forecast_correlation(forecasts).to_csv(out / 'forecast_rank_correlation.csv')
        forecast_dispersion(forecasts).rename('mean_cross_sectional_std').to_csv(out / 'forecast_dispersion.csv')
        pd.DataFrame({name: frame['equity'] for name, frame in results.items()}).to_csv(out / 'equity_curves.csv')
        weekly = pd.concat({name: frame for name, frame in results.items()}, names=['model'])
        weekly.to_csv(out / 'weekly_returns.csv')
        (out / 'config.json').write_text(json.dumps({
            'experiment': asdict(config), 'smoke_test': args.smoke, 'start': args.start,
            'graph_k': args.graph_k, 'graph_architectures': {k: list(map(str, v)) for k, v in GRAPH_ARCHITECTURES.items()},
            'ensembles': {k: list(v) for k, v in ENSEMBLES.items()},
            'standardized_ensembles': list(STANDARDIZED_ENSEMBLES),
            'transformer_forecasts': base_source,
            'universe': list(namespace['universe']), 'evaluation_weeks': len(dates),
            'first_realized': str(dates[0].date()), 'last_realized': str(dates[-1].date()),
            'python': platform.python_version(), 'torch': torch.__version__,
            'numpy': np.__version__, 'pandas': pd.__version__}, indent=2))
        print(metrics[['CAGR', 'Sharpe', 'Max Drawdown', 'Avg Turnover', 'Mean Rank IC', 'Rank IC t-stat']].round(4).to_string())
        all_metrics.append(metrics.reset_index().assign(seed=seed))

    by_seed = pd.concat(all_metrics, ignore_index=True)
    by_seed.to_csv(batch / 'metrics_by_seed.csv', index=False)
    long = by_seed.melt(id_vars=['seed', 'Strategy'], var_name='metric', value_name='value')
    summary = long.groupby(['Strategy', 'metric'], sort=False)['value'].agg(['count', 'mean', 'std', 'min', 'max'])
    summary.reset_index().to_csv(batch / 'metrics_summary.csv', index=False)
    print('SMOKE TEST ONLY - not research results' if args.smoke else f'Saved to {batch}')


if __name__ == '__main__':
    main()
