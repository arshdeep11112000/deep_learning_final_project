"""Run the IVV-anchored net-Sharpe strategy, with independent seeded fits."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 123, 2024, 3407, 2025])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--active-gross-cap', type=float, default=.60)
    parser.add_argument('--publication-lag-business-days', type=int, default=5)
    parser.add_argument('--data-dir', type=Path, default=Path('data/index_proxy'))
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error('Seeds must be unique integers in [0, 2**32)')
    root = Path(__file__).resolve().parents[1]
    os.chdir(root); sys.path.insert(0, str(root))
    os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('MPLBACKEND', 'Agg'); os.environ.setdefault('MPLCONFIGDIR', str(root / '.mplconfig'))
    import torch  # Load before other OpenMP users on Intel macOS.
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display
    from index_portfolio import IndexConfig, run_index_backtest
    from transformer_alpha import ExperimentConfig
    from scripts.seed_summary import summarize_seeds
    cfg = IndexConfig(epochs=2 if args.smoke else args.epochs, active_gross_cap=args.active_gross_cap,
                      publication_lag_business_days=args.publication_lag_business_days)
    for filename in ['holdings.csv', 'ivv_prices.csv', 'sources.json']:
        if not (args.data_dir / filename).exists():
            parser.error(f'Missing {filename}; first run scripts/download_index_data.py')
    holdings = pd.read_csv(args.data_dir / 'holdings.csv')
    prices = pd.read_csv(args.data_dir / 'ivv_prices.csv', parse_dates=['date']).set_index('date').adj_close
    # Do not forward-fill missing price weeks.
    weekly_prices = prices.resample('W-FRI').last()
    weekly_prices = weekly_prices.loc[weekly_prices.index <= prices.index.max()]
    ivv_returns = weekly_prices.pct_change(fill_method=None)
    batch = root / 'results/index_portfolio_suite' / ('smoke' if args.smoke else 'full') / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    batch.mkdir(parents=True)
    manifest = dict(status='running', seeds=args.seeds, completed_seeds=[], smoke_test=args.smoke,
                    objective='net_sharpe_vs_cash', index_config=asdict(cfg),
                    source_data=json.loads((args.data_dir / 'sources.json').read_text()),
                    representation='100% IVV core plus zero-net signed stock overlay',
                    availability='assumed business-day publication lag; not verified publication timestamps')
    path = batch / 'manifest.json'
    path.write_text(json.dumps(manifest, indent=2))
    print(f'Outputs: {batch}', flush=True)
    try:
        notebook = json.loads((root / 'systematic_equity_strategy_alpha.ipynb').read_text())
        namespace = {'__name__': '__main__', 'display': display}
        for i, cell in enumerate(notebook['cells']):
            source = ''.join(cell['source'])
            if 'from transformer_alpha import ExperimentConfig, run_comparison' in source:
                break
            if cell['cell_type'] == 'code':
                exec(compile(source, f'preprocessing-{i}', 'exec'), namespace)
        plt.close('all')
        returns, factors = namespace['weekly_returns'], namespace['ff_weekly']
        features = {k: v.shift(1) for k, v in namespace['tech_features_zscore'].items()}
        # Reuse the notebook's exact reported metric formulas.
        metric_cell = next(c for c in notebook['cells'] if c['cell_type'] == 'code' and
                           'def compute_performance_metrics(' in ''.join(c['source']))
        exec(''.join(metric_cell['source']), namespace)
        metric_fn = namespace['compute_performance_metrics']
        for seed in args.seeds:
            exp = ExperimentConfig(seed=seed, patience=2 if args.smoke else 8)
            out = batch / f'seed_{seed}'
            result, base = run_index_backtest(features, returns, factors, namespace['sector_map'],
                holdings, ivv_returns, exp, cfg, out, max_periods=5 if args.smoke else None)
            metrics = {}
            for name, frame in [('Index Overlay Sharpe', result), ('IVV (Benchmark)', base)]:
                metrics[name] = metric_fn(frame, rf_returns=factors.RF.reindex(frame.index))
                metrics[name]['Avg Turnover'] = frame.turnover.mean()
                metrics[name]['Avg Cost (bps)'] = frame.cost.mean()*10000
            pd.DataFrame(metrics).T.rename_axis('Strategy').to_csv(out / 'performance_metrics.csv')
            (out / 'config.json').write_text(json.dumps(dict(experiment=asdict(exp), index_config=asdict(cfg),
                overlay_universe=list(returns.columns), metrics_version='weekly_excess_sharpe_v2'), indent=2))
            pd.DataFrame({'Index Overlay Sharpe': result.equity, 'IVV (Benchmark)': base.equity}).plot(
                title=f'IVV core + learned adjustments (seed {seed})', ylabel='Net wealth, start=1')
            plt.tight_layout(); plt.savefig(out / 'equity_curves.png', dpi=150); plt.close('all')
            manifest['completed_seeds'].append(seed); path.write_text(json.dumps(manifest, indent=2))
        summary = summarize_seeds(batch, args.seeds, baseline='IVV (Benchmark)')
        manifest['status'] = 'complete'; path.write_text(json.dumps(manifest, indent=2))
        print(summary.loc[summary.metric.isin(['CAGR', 'Sharpe', 'Max Drawdown'])].to_string(index=False))
    except Exception as exc:
        manifest.update(status='failed', error=str(exc)); path.write_text(json.dumps(manifest, indent=2))
        raise


if __name__ == '__main__':
    main()
