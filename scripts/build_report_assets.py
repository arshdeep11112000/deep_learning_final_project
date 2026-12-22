"""Refresh presentation tables/charts from archived returns; never retrain models."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.mplconfig'))
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from transformer_alpha import paired_block_bootstrap

RUNS = {
    'Long-only': 'results/portfolio_suite/long_only/multiseed/full/20261221T094025_813462Z',
    'Fixed-neutral L/S': 'results/portfolio_suite/long_short/multiseed/full/20261221T114845_579590Z',
    'Selective L/S': 'results/portfolio_suite/selective_ls/multiseed/full/20261221T115527_674438Z',
    'Direct Sharpe comparison': 'results/direct_portfolio_suite/selective_ls/multiseed/full/20261221T115728_648077Z',
    'Index overlay': 'results/index_portfolio_suite/full/20261221T094029_854745Z',
}
SEEDS = [42, 123, 2024, 3407, 2025]
ORDER = ['ML ensemble', 'Transformer', 'Temporal Transformer', 'Hybrid Transformer',
         'MLP ablation', 'Direct Sharpe', 'Index Overlay Sharpe', 'IVV (Benchmark)',
         'Market (Benchmark)', 'Cash (Benchmark)']


def md_table(frame, formats=None):
    formats = {'seed': lambda v: str(int(v)), **(formats or {})}
    lines = ['| ' + ' | '.join(map(str, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    for _, row in frame.iterrows():
        vals = []
        for column, value in row.items():
            vals.append('—' if pd.isna(value) else formats.get(column, str)(value))
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines)


def main():
    folder = ROOT / 'report_assets'; folder.mkdir(exist_ok=True)
    provenance = {'metric_method': 'Current notebook formulas applied to archived weekly return paths',
                  'simulation_paths_not_recomputed': True, 'runs': RUNS, 'files': {}}

    def read(path, **kwargs):
        provenance['files'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, **kwargs)

    notebook = json.loads((ROOT / 'systematic_equity_strategy_alpha.ipynb').read_text())
    source = next(''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code'
                  and 'def compute_performance_metrics(' in ''.join(c['source']))
    ns = dict(pd=pd, np=np, Dict=Dict, Optional=Optional)
    exec(source, ns)
    provenance['metric_function_sha256'] = hashlib.sha256(source.encode()).hexdigest()
    rf = read(ROOT / RUNS['Direct Sharpe comparison'] / 'seed_42/cash_weekly.csv',
              index_col='date', parse_dates=['date'])['return']
    rows, bootstrap, weekly, changes = [], [], {}, []
    for stage, relative in RUNS.items():
        path = ROOT / relative
        manifest = json.loads((path / 'manifest.json').read_text())
        assert manifest['status'] == 'complete' and set(manifest['completed_seeds']) == set(SEEDS)
        for seed in SEEDS:
            saved = read(path / f'seed_{seed}/performance_metrics.csv').set_index('Strategy')
            for strategy in saved.index:
                file = strategy.split()[0].lower() + '_weekly.csv'
                frame = read(path / f'seed_{seed}' / file, index_col='date', parse_dates=['date'])
                assert frame.index.equals(rf.index) and len(frame) == 107
                assert np.isfinite(frame['return']).all()
                assert np.allclose(frame.equity, (1+frame['return']).cumprod())
                gross = frame.get('gross_return', frame['return']+frame.cost)
                assert np.allclose(frame['return'], gross-frame.cost)
                metrics = ns['compute_performance_metrics'](frame, rf_returns=rf)
                for key in ['CAGR', 'Sharpe', 'Sortino', 'Max Drawdown']:
                    if key in saved:
                        changes.append(dict(stage=stage, seed=seed, strategy=strategy, metric=key,
                                            saved=saved.loc[strategy, key], recomputed=metrics[key]))
                metrics.update({'stage': stage, 'seed': seed, 'Strategy': strategy,
                    'Total Return': frame.equity.iloc[-1]-1,
                    'Gross CAGR': (1+gross).prod()**(52/len(frame))-1,
                    'Mean Rank IC': frame.rank_ic.mean() if 'rank_ic' in frame else np.nan,
                    'Index-only Weeks': frame.index_only.mean() if 'index_only' in frame else np.nan})
                rows.append(metrics); weekly[(stage, seed, strategy)] = frame
            baseline = 'IVV (Benchmark)' if stage == 'Index overlay' else 'ML ensemble'
            for strategy in saved.index:
                if strategy == baseline or strategy.endswith('(Benchmark)'):
                    continue
                result = paired_block_bootstrap(weekly[(stage, seed, strategy)]['return'],
                                                weekly[(stage, seed, baseline)]['return'])
                bootstrap.append(dict(stage=stage, seed=seed, strategy=strategy, baseline=baseline, **result))
    data = pd.DataFrame(rows)
    data.to_csv(folder / 'all_metrics_by_seed.csv', index=False)
    means = data.groupby(['stage', 'Strategy']).mean(numeric_only=True).drop(columns='seed')
    means.to_csv(folder / 'mean_metrics.csv')
    pd.DataFrame(changes).to_csv(folder / 'metric_version_audit.csv', index=False)
    boot = pd.DataFrame(bootstrap); boot.to_csv(folder / 'paired_bootstrap.csv', index=False)
    tables = {}; pct = lambda v: f'{v:.2%}'; number = lambda v: f'{v:.3f}'
    formats = {c: pct for c in ['CAGR', 'Volatility', 'Max Drawdown', 'Total Return', 'Win Rate',
                              'Avg Turnover', 'Gross CAGR', 'Index-only Weeks', 'Cash-only Weeks',
                              'Avg Gross Exposure', 'Avg Net Exposure']}
    formats.update({c: number for c in ['Sharpe', 'Sortino', 'Calmar', 'Mean Rank IC']})
    formats.update({c: lambda v: f'{v:.2f}' for c in ['Avg Cost (bps)', 'Avg Borrow Cost (bps)',
                                                   'Avg Transaction Cost (bps)']})
    for i, stage in enumerate(RUNS, 1):
        table = means.loc[stage].reindex([s for s in ORDER if s in means.loc[stage].index]).reset_index()
        tables[f'stage{i}_main'] = md_table(table[['Strategy', 'CAGR', 'Sharpe', 'Volatility', 'Max Drawdown', 'Total Return']], formats)
        tables[f'stage{i}_other'] = md_table(table[['Strategy', 'Sortino', 'Calmar', 'Win Rate', 'Avg Turnover', 'Avg Cost (bps)']], formats)
    costs = means.reset_index()
    costs = costs[~costs.Strategy.str.endswith('(Benchmark)')]
    costs = costs[~((costs.stage == 'Direct Sharpe comparison') & (costs.Strategy != 'Direct Sharpe'))]
    tables['costs'] = md_table(costs[['stage', 'Strategy', 'Gross CAGR', 'CAGR', 'Avg Transaction Cost (bps)', 'Avg Borrow Cost (bps)']], formats)
    expose = means.reset_index()
    expose = expose[expose.stage.isin(['Selective L/S', 'Direct Sharpe comparison', 'Index overlay'])]
    expose = expose[~expose.Strategy.str.endswith('(Benchmark)')]
    expose = expose[~((expose.stage == 'Direct Sharpe comparison') & (expose.Strategy != 'Direct Sharpe'))]
    tables['exposures'] = md_table(expose[['stage', 'Strategy', 'Avg Gross Exposure', 'Avg Net Exposure', 'Cash-only Weeks', 'Index-only Weeks']], formats)
    for name, stage, strategy in [('direct_seeds', 'Direct Sharpe comparison', 'Direct Sharpe'),
                                   ('index_seeds', 'Index overlay', 'Index Overlay Sharpe')]:
        frame = data[(data.stage == stage) & (data.Strategy == strategy)]
        tables[name] = md_table(frame[['seed', 'CAGR', 'Sharpe', 'Max Drawdown', 'Total Return']], formats)
    ic = means.loc['Long-only'].reindex(ORDER[:5]).reset_index()[['Strategy', 'Mean Rank IC']]
    tables['ic'] = md_table(ic, formats)
    dispersion = data[~data.Strategy.str.endswith('(Benchmark)')].groupby(['stage', 'Strategy']).CAGR.agg(['mean', 'std', 'min', 'max']).reset_index()
    dispersion = dispersion[~((dispersion.stage == 'Direct Sharpe comparison') & (dispersion.Strategy != 'Direct Sharpe'))]
    tables['dispersion'] = md_table(dispersion, {k: pct for k in ['mean', 'std', 'min', 'max']})
    index_ci = boot[boot.stage.eq('Index overlay')][['seed', 'annual_mean_difference', 'ci_low', 'ci_high']]
    tables['index_bootstrap'] = md_table(index_ci, {k: pct for k in index_ci.columns if k != 'seed'})
    evidence = boot.groupby(['stage', 'strategy']).agg(
        positive_estimates=('annual_mean_difference', lambda x: int((x>0).sum())),
        positive_lower_limits=('ci_low', lambda x: int((x>0).sum())),
        negative_upper_limits=('ci_high', lambda x: int((x<0).sum()))).reset_index()
    tables['bootstrap_evidence'] = md_table(evidence)
    (folder / 'tables.json').write_text(json.dumps(tables, indent=2))
    (folder / 'source_manifest.json').write_text(json.dumps(provenance, indent=2))
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.bbox': 'tight'})
    def save(name):
        plt.tight_layout()
        plt.savefig(folder / f'{name}.png', dpi=220)
        plt.savefig(folder / f'{name}.svg')
        plt.close()
    fig, ax = plt.subplots(figsize=(10, 5.3))
    x = np.arange(5)
    for j, stage in enumerate(list(RUNS)[:3]):
        ax.bar(x+(j-1)*.24, means.loc[stage].reindex(ORDER[:5]).CAGR*100, width=.24, label=stage)
    ax.set_xticks(x, ['ML ensemble', 'Cross-sectional', 'Temporal', 'Hybrid', 'MLP'])
    ax.axhline(0, color='black', linewidth=.7); ax.set_ylabel('Mean net CAGR (%)')
    ax.set_title('The same alpha forecasts produce different portfolio outcomes')
    ax.legend(); ax.text(0, -.2, 'Five-seed means. Exposure mandates differ.', transform=ax.transAxes, fontsize=9)
    save('portfolio_progression')
    fig, ax = plt.subplots(figsize=(10, 5.3))
    curves = pd.concat([weekly[('Index overlay', s, 'Index Overlay Sharpe')].equity.rename(s) for s in SEEDS], axis=1)
    initial = curves.index[0]-pd.Timedelta(days=7)
    curves.loc[initial] = 1.; curves = curves.sort_index()
    base = weekly[('Index overlay', 42, 'IVV (Benchmark)')].equity.copy(); base.loc[initial] = 1.; base=base.sort_index()
    for s in SEEDS: ax.plot(curves.index, curves[s], color='#3066be', alpha=.25, linewidth=1)
    ax.plot(curves.index, curves.mean(axis=1), color='#174b8c', linewidth=2.5, label='Mean of five seeded NAV paths')
    ax.plot(base.index, base, color='#c97418', linewidth=2.5, label='IVV benchmark')
    ax.set_ylabel('Net wealth from $1'); ax.set_title('IVV core plus learned stock adjustments')
    ax.legend(); ax.text(0,-.18,'Mean NAV is descriptive; no averaged-weight ensemble was backtested.', transform=ax.transAxes, fontsize=9)
    save('index_equity_curves')
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sample = data[(data.stage=='Index overlay') & (data.Strategy=='Index Overlay Sharpe')].set_index('seed').loc[SEEDS]
    base_cagr = means.loc[('Index overlay', 'IVV (Benchmark)'), 'CAGR']*100
    ax.bar([str(s) for s in SEEDS], sample.CAGR*100, color=['#3066be' if v*100>base_cagr else '#999999' for v in sample.CAGR])
    ax.axhline(base_cagr, color='#c97418', linestyle='--', label=f'IVV: {base_cagr:.2f}%')
    ax.set_xlabel('Random seed'); ax.set_ylabel('Net CAGR (%)'); ax.set_title('The index overlay beats IVV in three of five seeds'); ax.legend()
    save('index_seed_returns')
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ci = index_ci.set_index('seed').loc[SEEDS]
    point = ci.annual_mean_difference.to_numpy()*100
    ax.errorbar(np.arange(5), point, yerr=np.array([point-ci.ci_low.to_numpy()*100, ci.ci_high.to_numpy()*100-point]), fmt='o', capsize=5, color='#3066be')
    ax.axhline(0, color='#c97418', linestyle='--'); ax.set_xticks(np.arange(5), [str(s) for s in SEEDS])
    ax.set_xlabel('Random seed'); ax.set_ylabel('Annualized mean return difference (pp)')
    ax.set_title('All paired 95% bootstrap intervals include zero')
    ax.text(0,-.2,'2,000 paired circular-block samples; eight-week blocks. This is not a CAGR interval.', transform=ax.transAxes, fontsize=9)
    save('index_bootstrap')
    report = ROOT / 'FINAL_PROJECT_REPORT.md'
    if report.exists():
        text = report.read_text()
        for key, table in tables.items():
            pattern = rf'<!-- BEGIN TABLE:{key} -->.*?<!-- END TABLE:{key} -->'
            text = re.sub(pattern, lambda _: f'<!-- BEGIN TABLE:{key} -->\n\n{table}\n\n<!-- END TABLE:{key} -->', text, flags=re.S)
        report.write_text(text)
    print(f'Generated {len(data)} audited metric rows, {len(boot)} paired intervals, {len(tables)} tables and four PNG/SVG charts.')


if __name__ == '__main__':
    main()
