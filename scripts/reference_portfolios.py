"""Reference portfolios and a covariance-hook demonstration on stored forecasts.

    python scripts/reference_portfolios.py results/gnn_suite/full/seed_42 --output reports/gnn

Writes two tables for the evaluation weeks, stocks and cost model of that seed folder:

* ``reference_portfolios_seed<n>.csv``: the shared optimizer with every forecast set to zero
  (minimum variance under the same constraints), an equal-weight portfolio of the eligible
  stocks, and the market. None depends on the training seed.
* ``covariance_hook_demo_seed<n>.csv``: selected stored forecasts re-evaluated with a diagonal
  covariance instead of Ledoit-Wolf, through ``backtest_forecasts(covariance_fn=...)``.
"""
import argparse
import json
import os
from pathlib import Path
import sys

DEMO_MODELS = ['ML ensemble', 'Transformer ensemble', 'Transformer + GAT ensemble', 'GAT sector+corr']


def diagonal_covariance(history):
    import numpy as np
    import pandas as pd
    return pd.DataFrame(np.diag(history.var().to_numpy()), index=history.columns, columns=history.columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('seed_folder', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    seed_folder, output = args.seed_folder.resolve(), args.output.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(root / '.mplconfig'))
    import torch  # noqa: F401  (before other OpenMP users, as in the notebook)
    import pandas as pd
    from IPython.display import display
    from transformer_alpha import ExperimentConfig, settle_portfolio
    from gnn_alpha import backtest_forecasts

    notebook = json.loads((root / 'systematic_equity_strategy_alpha.ipynb').read_text())
    sources = [''.join(c['source']) if c['cell_type'] == 'code' else None for c in notebook['cells']]
    boundary = [i for i, s in enumerate(sources) if s and 'from transformer_alpha import ExperimentConfig, run_comparison' in s]
    metrics_cell = [i for i, s in enumerate(sources) if s and 'def compute_performance_metrics' in s]
    namespace = {'__name__': '__main__', 'display': display}
    for i in [*range(boundary[0]), metrics_cell[0]]:
        if sources[i]:
            exec(compile(sources[i], f'notebook-cell-{i}', 'exec'), namespace)
    target, returns = namespace['target_alpha'], namespace['weekly_returns']
    factors, sectors = namespace['ff_weekly'], namespace['sector_map']
    metrics_fn = namespace['compute_performance_metrics']

    stored = json.loads((seed_folder / 'config.json').read_text())
    config = ExperimentConfig(**stored['experiment'])
    forecasts = pd.read_csv(seed_folder / 'alpha_forecasts.csv', parse_dates=['decision_date'])
    zero = forecasts.loc[forecasts['model'] == 'ML ensemble'].assign(
        model='No alpha (minimum variance)', predicted_alpha=0.)
    reference = backtest_forecasts(zero, target, returns, factors, sectors, config)

    aligned = returns.reindex(index=target.index, columns=target.columns)
    rows, previous = [], pd.Series(dtype=float)
    for date, group in zero.groupby('decision_date'):
        pos = target.index.get_loc(date)
        weights = pd.Series(1 / len(group), index=group['ticker'].to_numpy())
        ledger, previous = settle_portfolio(previous, weights, aligned.iloc[pos + 1],
                                            float(factors.loc[target.index[pos + 1], 'RF']), config)
        rows.append({'date': target.index[pos + 1], 'return': ledger['return_'],
                     'turnover': ledger['turnover'], 'cost': ledger['cost']})
    equal = pd.DataFrame(rows).set_index('date')
    equal['equity'] = (1 + equal['return']).cumprod()
    reference['Equal weight, eligible universe'] = equal

    rf_annual = factors.loc[equal.index, 'RF'].mean() * 52
    output.mkdir(parents=True, exist_ok=True)
    seed = stored['experiment']['seed']
    table = pd.DataFrame({name: metrics_fn(frame, rf_annual=rf_annual, rf_returns=factors.loc[frame.index, 'RF']) for name, frame in reference.items()}).T
    table.to_csv(output / f'reference_portfolios_seed{seed}.csv')
    print(table[['CAGR', 'Volatility', 'Sharpe', 'Max Drawdown', 'Avg Turnover']].round(3).to_string())

    alternative = backtest_forecasts(forecasts.loc[forecasts['model'].isin(DEMO_MODELS)], target, returns,
                                     factors, sectors, config, covariance_fn=diagonal_covariance)
    baseline = pd.read_csv(seed_folder / 'performance_metrics.csv', index_col=0)
    demo = pd.DataFrame({
        'Sharpe, Ledoit-Wolf': baseline.loc[DEMO_MODELS, 'Sharpe'],
        'Sharpe, diagonal': [metrics_fn(alternative[m], rf_annual=rf_annual, rf_returns=factors.loc[alternative[m].index, 'RF'])['Sharpe'] for m in DEMO_MODELS],
        'CAGR, Ledoit-Wolf': baseline.loc[DEMO_MODELS, 'CAGR'],
        'CAGR, diagonal': [metrics_fn(alternative[m], rf_annual=rf_annual, rf_returns=factors.loc[alternative[m].index, 'RF'])['CAGR'] for m in DEMO_MODELS]})
    demo.to_csv(output / f'covariance_hook_demo_seed{seed}.csv')
    print(demo.round(3).to_string())


if __name__ == '__main__':
    main()
