"""Draw reports/gnn/gnn_results.png from the multi-seed summary tables.

    python scripts/plot_gnn_results.py reports/gnn

Left panel: mean weekly rank IC. Right panel: Sharpe ratio net of costs, with the market and the
no-forecast (minimum-variance) portfolio as reference lines. One dot per training seed; the bar
is the mean over seeds, the statistic the tables report. Needs ``metrics_by_seed.csv`` from
``summarize_gnn.py`` and ``reference_portfolios_seed<n>.csv`` from ``reference_portfolios.py``.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

FAMILIES = {  # strategy -> (colour, marker); position on the axis also separates the groups
    'ML ensemble': ('#6B6B6B', 's'), 'MLP ablation': ('#6B6B6B', 's'),
    'GAT no edges': ('#1B7F79', 'o'), 'GAT random edges': ('#1B7F79', 'o'), 'GAT sector': ('#1B7F79', 'o'),
    'GAT corr': ('#1B7F79', 'o'), 'GAT sector+corr': ('#1B7F79', 'o'), 'GCN sector+corr': ('#1B7F79', 'o'),
    'Transformer': ('#B4530A', '^'), 'Temporal Transformer': ('#B4530A', '^'), 'Hybrid Transformer': ('#B4530A', '^'),
    'Transformer ensemble': ('#5B3F99', 'D'), 'Transformer + GAT ensemble': ('#5B3F99', 'D'),
    'Transformer + GAT + ML ensemble': ('#5B3F99', 'D'), 'Transformer + GAT ensemble (z-scored)': ('#5B3F99', 'D'),
}


def draw(summary_dir):
    import matplotlib.pyplot as plt
    summary_dir = Path(summary_dir)
    by_seed = pd.read_csv(summary_dir / 'metrics_by_seed.csv')
    reference = pd.read_csv(sorted(summary_dir.glob('reference_portfolios_seed*.csv'))[0], index_col=0)
    market = reference.loc['Market (Benchmark)', 'Sharpe']
    no_forecast = reference.loc['No alpha (minimum variance)', 'Sharpe']
    rows = list(FAMILIES)
    plt.rcParams.update({
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlelocation': 'left',
        'xtick.direction': 'out', 'ytick.direction': 'out', 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.7), sharey=True, gridspec_kw={'wspace': 0.06})
    rng = np.random.default_rng(0)
    for ax, metric in zip(axes, ['Mean Rank IC', 'Sharpe']):
        for i, name in enumerate(rows):
            color, marker = FAMILIES[name]
            values = by_seed.loc[by_seed['Strategy'] == name].sort_values('seed')[metric].to_numpy()
            y = len(rows) - 1 - i
            ax.scatter(values, y + rng.uniform(-.16, .16, len(values)), s=14, color=color, marker=marker,
                       alpha=.55, linewidths=0, zorder=3)
            ax.plot([values.mean()] * 2, [y - .32, y + .32], color=color, lw=2.2, zorder=4)
        ax.set_ylim(-.7, len(rows) + .9)
        ax.margins(x=0.06)
    axes[0].set_yticks(range(len(rows))[::-1], rows)
    for tick, name in zip(axes[0].get_yticklabels(), rows):
        tick.set_color(FAMILIES[name][0])
    axes[0].axvline(0, color='#6B6B6B', lw=.8, zorder=1)
    axes[0].set_xlabel('Mean weekly rank IC')
    axes[0].set_title('Forecast skill')
    axes[1].axvline(market, color='black', lw=.9, ls=(0, (4, 2)), zorder=1)
    axes[1].axvline(no_forecast, color='black', lw=.9, ls=(0, (1, 1.5)), zorder=1)
    axes[1].set_xlim(left=min(axes[1].get_xlim()[0], 0.17), right=market + .06)
    top = len(rows) + .75
    axes[1].text(market - .008, top, f'market\n{market:.2f}', ha='right', va='top', fontsize=8)
    axes[1].text(no_forecast - .008, top, f'no forecast\n{no_forecast:.2f}', ha='right', va='top', fontsize=8)
    axes[1].set_xlabel('Sharpe ratio, net of costs')
    axes[1].set_title('Portfolio result')
    axes[1].tick_params(axis='y', length=0)
    seeds = by_seed['seed'].nunique()
    fig.text(0.9, -0.03, f'dot = one training seed (n = {seeds}), bar = mean over seeds', ha='right', va='bottom',
             fontsize=7, color='#6B6B6B')
    return fig


if __name__ == '__main__':
    matplotlib.use('Agg')
    target = Path(sys.argv[1] if len(sys.argv) > 1 else 'reports/gnn')
    figure = draw(target)
    figure.savefig(target / 'gnn_results.png')
    print(f'Saved {target / "gnn_results.png"}')
