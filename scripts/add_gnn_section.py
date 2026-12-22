"""Append (or refresh) the graph-model section, "Part 9", at the end of the project notebook.

The section lives here as plain text so it can be re-applied to any version of
``systematic_equity_strategy_alpha.ipynb`` without merging notebook JSON by hand:

    python scripts/add_gnn_section.py            # edits the notebook in place
    python scripts/add_gnn_section.py --check    # exit 1 if the section's source is out of date
    python scripts/add_gnn_section.py --remove   # take the section out again

Cells carry the metadata tag ``gnn-section``. Rerunning replaces them only when their source
differs (so executed outputs survive) and leaves every other cell untouched. The section must
stay at the end of the notebook: it reads ``lagged_features``, ``alpha_forecasts``,
``backtest_results`` and ``experiment_config`` from the Transformer experiment cell and
``compute_performance_metrics``, ``avg_rf_annual`` and ``output_dir`` from the cells after it.
Because ``scripts/run_notebook.py`` executes every cell, it also runs this section for each
seed (six more small models per refit); use ``--remove`` for a Transformer-only run.
"""
import argparse
import json
from pathlib import Path
import sys

TAG = 'gnn-section'
ROOT = Path(__file__).resolve().parents[1]

CELLS = [
('markdown', r'''## Part 9: Graph neural network alpha models and ensembles (Option A)

Part 7 lets every stock attend to every other stock. This part asks the complementary
question: **does telling the network who is related to whom help?** A graph restricts
message passing to economically motivated neighbours, which removes most of the 100 x 100
attention pattern the Transformer has to learn from about 80 weekly cross-sections.

- **Edges, rebuilt at every refit from training rows only.** *Sector*: two stocks share the
  supplied sector label. *Correlation*: each stock proposes its five most positively correlated
  peers in forward FF5-residual returns over the training weeks (pairwise-complete, at least 52
  joint weeks); an edge exists if either stock proposes it. Validation and evaluation rows never
  touch the graph.
- **GAT.** The Part 7 cross-sectional Transformer (width 32, two layers, four heads, same head,
  18,945 parameters) with attention masked to a stock's neighbours and itself. A complete graph
  gives that Transformer's predictions (tested at inference), so five models differ in nothing
  but the attention pattern: *GAT no edges* (self only), *GAT sector*, *GAT corr*,
  *GAT sector+corr*, and the Part 7 *Transformer* (all pairs). Attention uses scaled dot
  products rather than the additive scoring of the original GAT paper.
- **Random-edge control.** *GAT random edges* has as many edges as the sector+corr graph,
  placed uniformly at random and redrawn at each refit. If it does as well as the real graph,
  the benefit is sparsity, not economic structure.
- **GCN.** Two Kipf-Welling layers, `H' = GELU(D^-1/2 (A+I) D^-1/2 H W)`, with degrees recomputed
  each date over stocks that have features. A simpler message-passing model with fixed
  neighbour weights (3,969 parameters, no feed-forward or residual sublayers), so its
  comparison with the GAT changes more than the attention mechanism.
- **Same protocol as Part 7.** Identical panel, labels, 104-week window, 20 validation weeks,
  purged boundaries, four-week refits, AdamW, dropout, early stopping, eligibility, optimizer,
  constraints and costs. `fit_snapshot_model` reproduces `fit_network` bit for bit on the Part 7
  Transformer (tested).
- **Ensembles, equal weights, nothing fitted to returns.** *Transformer ensemble* (the three
  Part 7 Transformers), *+ GAT*, *+ GAT + ML*. Comparing the first two isolates what the graph
  model adds to the Transformers. A plain average lets the member with the most dispersed
  forecasts dominate, so a *z-scored* variant gives every member equal influence. The model
  list and ensembles were fixed after two-epoch smoke runs and before any full-run result.
- **`backtest_forecasts`** rebuilds portfolios from stored forecasts and is asserted below to
  reproduce Part 7's returns. Its `covariance_fn` argument swaps the risk model without
  refitting any alpha model, which is the hook for the alpha x covariance ablation.

Implementation: `gnn_alpha.py`; tests: `tests/test_gnn_alpha.py`; standalone runner with
multiple seeds: `scripts/run_gnn.py`; write-up and multi-seed results: `GNN_IMPLEMENTATION.md`.'''),
('code', r'''from gnn_alpha import (add_ensembles, backtest_forecasts, forecast_correlation,
                       forecast_dispersion, graph_forecasts)

graph_forecast_table, graph_training_log, graph_log = graph_forecasts(
    features=lagged_features, target=target_alpha, returns=weekly_returns, sectors=sector_map,
    config=experiment_config, start='2018-11-01', max_periods=5 if SMOKE_TEST else None)
combined_forecasts = add_ensembles(
    pd.concat([alpha_forecasts, graph_forecast_table], ignore_index=True))
graph_results = backtest_forecasts(combined_forecasts, target_alpha, weekly_returns,
                                   ff_weekly, sector_map, experiment_config)
# Replaying Part 7's stored forecasts must give Part 7's portfolio returns.
for name, frame in backtest_results.items():
    assert np.allclose(graph_results[name]['return'], frame['return']), name
print(graph_log.groupby('model')[['edges', 'mean_degree', 'isolated', 'same_sector_share']].mean().round(2))'''),
('code', r'''graph_rows = []
for name, frame in graph_results.items():
    row = {'Strategy': name, **compute_performance_metrics(frame, rf_annual=avg_rf_annual,
                                                               rf_returns=ff_weekly.loc[frame.index, 'RF'])}
    if 'rank_ic' in frame:
        row['Mean Rank IC'] = frame['rank_ic'].mean()
        row['Rank IC t-stat'] = (frame['rank_ic'].mean() / frame['rank_ic'].std(ddof=1)
                                 * np.sqrt(frame['rank_ic'].count()))
    graph_rows.append(row)
graph_performance_df = pd.DataFrame(graph_rows).set_index('Strategy')
display(graph_performance_df.round(3))

graph_comparisons = [(name, 'ML ensemble') for name in graph_results
                     if name not in ('ML ensemble', 'Market (Benchmark)')]
graph_comparisons += [('Transformer + GAT ensemble', 'Transformer ensemble'),
                      ('GAT sector+corr', 'Transformer'), ('GAT sector+corr', 'GAT no edges'),
                      ('GAT sector+corr', 'GAT random edges')]
graph_significance_df = pd.DataFrame([{'model': a, 'versus': b, **paired_block_bootstrap(
    graph_results[a]['return'], graph_results[b]['return'])} for a, b in graph_comparisons])
print('95% paired 8-week block-bootstrap intervals: annualized mean net-return difference')
display(graph_significance_df.round(4))
print('Average cross-sectional rank correlation between model forecasts')
display(forecast_correlation(combined_forecasts).round(2))
print('Mean cross-sectional forecast standard deviation (bps per week)')
display((forecast_dispersion(combined_forecasts) * 1e4).round(1))'''),
('code', r'''fig, axes = plt.subplots(1, 2, figsize=(14, 5))
shown = ['ML ensemble', 'Transformer', 'GAT sector+corr', 'GAT random edges', 'GCN sector+corr',
         'Transformer ensemble', 'Transformer + GAT ensemble', 'Market (Benchmark)']
for name in shown:
    axes[0].plot(graph_results[name].index, graph_results[name]['equity'], label=name,
                 linestyle='--' if 'Benchmark' in name else '-')
axes[0].set_title('Net equity curves'); axes[0].set_ylabel('Equity (start = 1.0)')
axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
ladder = ['GAT no edges', 'GAT sector', 'GAT corr', 'GAT sector+corr', 'Transformer', 'GAT random edges']
axes[1].bar(ladder, graph_performance_df.loc[ladder, 'Mean Rank IC'])
axes[1].axhline(0, color='black', linewidth=0.5)
axes[1].set_title('Mean weekly rank IC by attention pattern (one seed)'); axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
graph_dir = output_dir.parent / (output_dir.name + '_graph')
graph_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(graph_dir / 'graph_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
graph_performance_df.to_csv(graph_dir / 'performance_metrics.csv')
graph_significance_df.to_csv(graph_dir / 'paired_bootstrap.csv', index=False)
graph_training_log.to_csv(graph_dir / 'training_log.csv', index=False)
graph_log.to_csv(graph_dir / 'graph_log.csv', index=False)
combined_forecasts.to_csv(graph_dir / 'alpha_forecasts.csv', index=False)
print(f'Saved graph-model artifacts to {graph_dir}')'''),
]


def build_cells():
    cells = []
    for kind, text in CELLS:
        cell = {'cell_type': kind, 'metadata': {'tags': [TAG]}, 'source': text.splitlines(keepends=True)}
        if kind == 'code':
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--notebook', type=Path, default=ROOT / 'systematic_equity_strategy_alpha.ipynb')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--remove', action='store_true')
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text())
    tagged = lambda c: TAG in c.get('metadata', {}).get('tags', [])
    kept = [c for c in notebook['cells'] if not tagged(c)]
    current = [(c['cell_type'], ''.join(c['source'])) for c in notebook['cells'] if tagged(c)]
    at_end = all(tagged(c) for c in notebook['cells'][len(kept):])
    up_to_date = current == CELLS and at_end
    if args.check:
        sys.exit(0 if up_to_date else 1)
    if args.remove:
        new_cells = kept
    elif up_to_date:
        print(f'{args.notebook.name}: graph section already current; nothing changed')
        return
    else:
        new_cells = kept + build_cells()
    args.notebook.write_text(json.dumps(dict(notebook, cells=new_cells), indent=1) + '\n')
    print(f'{args.notebook.name}: {len(kept)} other cells + {len(new_cells) - len(kept)} graph-section cells')


if __name__ == '__main__':
    main()
