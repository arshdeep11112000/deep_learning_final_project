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
    parser.add_argument('--seeds', type=int, nargs='+',
                        help='Run every supplied seed and summarize results; default is one run with seed 42')
    args = parser.parse_args()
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
    manifest = {'seeds': seeds, 'smoke_test': args.smoke, 'completed_seeds': [], 'status': 'running',
                'history_weeks': args.history_weeks, 'suite': 'all_transformers'}
    if args.seeds is not None:
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        batch_dir = root / 'results' / 'transformer_suite' / 'multiseed' / mode / timestamp
        batch_dir.mkdir(parents=True, exist_ok=False)
        (batch_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
        print(f'Multi-seed outputs: {batch_dir}')
    try:
        # All seed-independent prices, exposures, labels, and features are computed once.
        execute(range(boundary))
        import matplotlib.pyplot as plt
        plt.close('all')
        for seed in seeds:
            output_dir = batch_dir / f'seed_{seed}' if batch_dir else root / 'results' / 'transformer_suite' / mode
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
