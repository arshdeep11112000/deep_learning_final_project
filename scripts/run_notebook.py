"""Execute the notebook, optionally repeating evaluation with multiple random seeds."""
import faulthandler
faulthandler.enable()
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true', help='Five evaluation weeks and two training epochs')
    parser.add_argument('--history-weeks', type=int, default=12,
                        help='Historical weekly feature snapshots for temporal/hybrid models (default: 12)')
    parser.add_argument('--portfolio-mode', choices=['long_only', 'long_short', 'selective_ls'], default='long_only')
    parser.add_argument('--tail-fraction', type=float, default=.20, help='Selective: top/bottom fraction eligible (default: 0.20)')
    parser.add_argument('--alpha-cutoff-bps', type=float, default=20., help='Selective: minimum absolute weekly alpha in bps')
    parser.add_argument('--net-exposure-cap', type=float, default=.25, help='Selective: maximum absolute net exposure')
    parser.add_argument('--gross-exposure', type=float, default=1., help='Fixed L/S gross target or selective gross cap (default: 1)')
    parser.add_argument('--short-borrow-bps', type=float, default=100., help='Annual fee on short notional in bps (default: 100)')
    parser.add_argument('--cash-rate-fraction', type=float, default=1., help='Fraction of FF RF earned on cash/collateral (0 to 1)')
    parser.add_argument('--direct-portfolio', action='store_true', help='Add an end-to-end net-Sharpe portfolio network')
    parser.add_argument('--direct-architecture', choices=['cross_sectional','temporal','hybrid','mlp'], default='cross_sectional')
    parser.add_argument('--direct-epochs', type=int, default=60, help='Maximum direct-training epochs per refit (smoke uses 2)')
    parser.add_argument('--direct-vol-floor-bps', type=float, default=10., help='Training-only weekly volatility floor for Sharpe stability')
    parser.add_argument('--forecast-batch', type=Path, help='Completed source batch to replay without training')
    parser.add_argument('--seeds' , type=int, nargs='+',
                        help='Run every supplied seed and summarize results; default is one run with seed 42')
    args = parser.parse_args()
    import math
    if args.direct_portfolio and (args.portfolio_mode != 'selective_ls' or args.net_exposure_cap <= 0):
        parser.error('--direct-portfolio requires --portfolio-mode selective_ls and a positive net cap')
    if args.direct_epochs < 1:
        parser.error('--direct-epochs must be positive')
    if not math.isfinite(args.direct_vol_floor_bps) or args.direct_vol_floor_bps <= 0:
        parser.error('--direct-vol-floor-bps must be finite and positive')
    if not 0 < args.tail_fraction <= .5:
        parser.error('--tail-fraction must be in (0, 0.5]')
    if not math.isfinite(args.alpha_cutoff_bps) or args.alpha_cutoff_bps < 0:
        parser.error('--alpha-cutoff-bps must be finite and nonnegative')
    if not 0 <= args.net_exposure_cap <= 1:
        parser.error('--net-exposure-cap must be in [0, 1]')
    if not 0 < args.gross_exposure <= 2:
        parser.error('--gross-exposure must be in (0, 2]')
    if not math.isfinite(args.short_borrow_bps) or args.short_borrow_bps < 0:
        parser.error('--short-borrow-bps must be finite and nonnegative')
    if not 0 <= args.cash_rate_fraction <= 1:
        parser.error('--cash-rate-fraction must be in [0, 1]')
    if args.forecast_batch:
        args.forecast_batch = args.forecast_batch.resolve()
        try:
            source = json.loads((args.forecast_batch / 'manifest.json').read_text())
        except (OSError, ValueError) as exc:
            parser.error(f'Cannot read forecast batch manifest: {exc}')
        if source.get('status') != 'complete':
            parser.error('The forecast batch must be complete')
        if bool(source.get('smoke_test')) != args.smoke:
            parser.error('Match --smoke to the source forecast batch mode')
        if args.seeds is None:
            args.seeds = source['completed_seeds']
        if not set(args.seeds).issubset(source['completed_seeds']):
            parser.error('Requested seeds are not all present in the forecast batch')
    if args.history_weeks < 1:
        parser.error('--history-weeks must be positive')
    if args.seeds is not None:
        if len(set(args.seeds)) != len(args.seeds):
            parser.error('--seeds must be unique')
        if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
            parser.error('seeds must be integers between 0 and 4294967295')
    return args


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    sys.path.insert(0, str(root))
    # Avoid mixed native thread-pool deadlocks on Intel macOS.
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ['ALPHA_DIRECT'] = '1' if args.direct_portfolio else '0'
    os.environ['ALPHA_DIRECT_ARCH'] = args.direct_architecture
    os.environ['ALPHA_DIRECT_EPOCHS'] = str(2 if args.smoke else args.direct_epochs)
    os.environ['ALPHA_DIRECT_VOL_FLOOR_BPS'] = str(args.direct_vol_floor_bps)
    os.environ['ALPHA_TAIL_FRACTION'] = str(args.tail_fraction)
    os.environ['ALPHA_CUTOFF_BPS'] = str(args.alpha_cutoff_bps)
    os.environ['ALPHA_NET_CAP'] = str(args.net_exposure_cap)
    os.environ['ALPHA_PORTFOLIO_MODE'] = args.portfolio_mode
    os.environ['ALPHA_GROSS_EXPOSURE'] = str(args.gross_exposure)
    os.environ['ALPHA_BORROW_BPS'] = str(args.short_borrow_bps)
    os.environ['ALPHA_CASH_RATE_FRACTION'] = str(args.cash_rate_fraction)
    os.environ['ALPHA_HISTORY_WEEKS'] = str(args.history_weeks)
    os.environ['ALPHA_SMOKE'] = '1' if args.smoke else '0'
    sys.stdout.reconfigure(line_buffering=True)
    os.environ.setdefault('XDG_CACHE_HOME', str(root / '.mplconfig'))
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.environ.setdefault('MPLCONFIGDIR', str(root / '.mplconfig'))
    from IPython.display import display
    namespace = {'__name__': '__main__', 'display': display}
    notebook = json.loads((root / 'systematic_equity_strategy_alpha.ipynb').read_text())
    cells = notebook['cells']
    boundaries = [i for i, cell in enumerate(cells)
                  if cell['cell_type'] == 'code' and
                  'from transformer_alpha import ExperimentConfig, run_comparison' in ''.join(cell['source'])]
    if len(boundaries) != 1:
        raise ValueError('Cannot identify the notebook experiment cell')
    boundary = boundaries[0]

    def execute(indices):
        for i in indices:
            if cells[i]['cell_type'] == 'code':
                print(f'Executing cell {i}', flush=True)
                exec(compile(''.join(cells[i]['source']), f'notebook-cell-{i}', 'exec'), namespace)

    seeds = args.seeds if args.seeds is not None else [42]
    mode = 'smoke' if args.smoke else 'full'
    batch_dir = None
    output_root = root / 'results' / ('direct_portfolio_suite' if args.direct_portfolio else 'portfolio_suite') / args.portfolio_mode
    manifest = {'seeds': seeds, 'smoke_test': args.smoke, 'completed_seeds': [], 'status': 'running',
                'history_weeks': args.history_weeks, 'suite': 'all_transformers',
                'portfolio_mode': args.portfolio_mode, 'gross_exposure': args.gross_exposure,
                'tail_fraction': args.tail_fraction, 'alpha_cutoff_bps': args.alpha_cutoff_bps,
                'net_exposure_cap': args.net_exposure_cap,
                'short_borrow_bps_annual': args.short_borrow_bps, 'cash_rate_fraction': args.cash_rate_fraction,
                'forecast_source': str(args.forecast_batch) if args.forecast_batch else None,
                'include_direct': args.direct_portfolio, 'direct_objective': 'net_sharpe',
                'direct_architecture': args.direct_architecture,
                'direct_epochs': 2 if args.smoke else args.direct_epochs,
                'direct_vol_floor_bps': args.direct_vol_floor_bps}
    if args.seeds is not None:
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        batch_dir = output_root / 'multiseed' / mode / timestamp
        batch_dir.mkdir(parents=True, exist_ok=False)
        (batch_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print(f'Multi-seed outputs: {batch_dir}')
    try:
        # All seed-independent prices, exposures, labels, and features are computed once.
        execute(range(boundary))
        import matplotlib.pyplot as plt
        plt.close('all')
        for seed in seeds:
            output_dir = batch_dir / f'seed_{seed}' if batch_dir else output_root / mode
            if args.forecast_batch:
                os.environ['ALPHA_FORECAST_DIR'] = str(args.forecast_batch / f'seed_{seed}')
            else:
                os.environ.pop('ALPHA_FORECAST_DIR', None)
            os.environ['ALPHA_SEED'] = str(seed)
            os.environ['ALPHA_OUTPUT_DIR'] = str(output_dir)
            print(f'\nRunning seed {seed} ({mode})', flush=True)
            execute(range(boundary, len(cells)))
            plt.close('all')
            manifest['completed_seeds'].append(seed)
            if batch_dir:
                (batch_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        if batch_dir:
            from scripts.seed_summary import summarize_seeds
            summary = summarize_seeds(batch_dir, seeds)
            manifest['status'] = 'complete'
            (batch_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
            print('\nAcross-seed metrics (sample standard deviation):')
            print(summary.loc[summary['metric'].isin(['CAGR', 'Sharpe', 'Mean Rank IC'])].to_string(index=False))
            print(f'All results saved to {batch_dir}')
    except Exception as exc:
        if batch_dir:
            manifest.update(status='failed', error=str(exc))
            (batch_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        raise


if __name__ == '__main__':
    main()
