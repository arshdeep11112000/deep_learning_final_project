"""Graph neural network alpha models and prespecified ensembles (assignment part 1, Option A).

This module is an add-on to ``transformer_alpha.py`` and deliberately reuses its
panel construction, chronological split, purging, baseline, optimizer and cost
conventions, so graph models are compared on exactly the same footing:

* ``graph_forecasts``   walk-forward GAT/GCN forecasts on the same (date, stock) set
                        that ``run_comparison`` evaluates.
* ``add_ensembles``     equal-weight forecast averages of prespecified member sets.
* ``backtest_forecasts`` turns ANY forecast table into weekly portfolio returns with
                        the shared optimizer/cost model. Applied to the forecasts that
                        ``run_comparison`` exports it reproduces that function's returns
                        (see tests), and its ``covariance_fn`` hook lets a different
                        risk model be evaluated on stored forecasts without refitting.

Information set. A decision at row ``pos`` uses features lagged one week by the
notebook, labels realised no later than ``pos - 1`` and returns through ``pos - 1``.
Graphs are estimated from the *training* rows of each refit only, so neither the
validation rows used for early stopping nor any evaluation row informs the edges.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.covariance import LedoitWolf

from transformer_alpha import (ExperimentConfig, history_eligibility, make_panel,
                               optimize_weights, settle_portfolio, split_dates)

# Exported name -> (layer type, edge sets). Fixed before looking at evaluation results.
GRAPH_ARCHITECTURES = {
    'GAT sector+corr': ('gat', ('sector', 'correlation')),
    'GAT sector': ('gat', ('sector',)),
    'GAT corr': ('gat', ('correlation',)),
    # Controls: the same network with no edges, and with as many edges as the
    # sector+correlation graph but placed at random (redrawn at every refit).
    'GAT no edges': ('gat', ()),
    'GAT random edges': ('gat', ('random',)),
    'GCN sector+corr': ('gcn', ('sector', 'correlation')),
}
PRIMARY_GRAPH_MODEL = 'GAT sector+corr'
TRANSFORMERS = ('Transformer', 'Temporal Transformer', 'Hybrid Transformer')
FORECAST_COLUMNS = ['decision_date', 'ticker', 'model', 'predicted_alpha', 'realized_alpha']

# Equal weights, chosen in advance: no ensemble weight is fitted on any return data.
ENSEMBLES = {
    'Transformer ensemble': TRANSFORMERS,
    'Transformer + GAT ensemble': (*TRANSFORMERS, PRIMARY_GRAPH_MODEL),
    'Transformer + GAT + ML ensemble': (*TRANSFORMERS, PRIMARY_GRAPH_MODEL, 'ML ensemble'),
    # Robustness: same members as the second ensemble, each given equal influence.
    'Transformer + GAT ensemble (z-scored)': (*TRANSFORMERS, PRIMARY_GRAPH_MODEL),
}
STANDARDIZED_ENSEMBLES = ('Transformer + GAT ensemble (z-scored)',)


# --------------------------------------------------------------------------- graphs
def sector_adjacency(columns, sectors):
    """Link stocks that share a (static, supplied) sector label. No self-loops."""
    labels = np.array([sectors.get(c, 'Unknown') for c in columns], dtype=object)
    adjacency = labels[:, None] == labels[None, :]
    unknown = labels == 'Unknown'  # Missing metadata is not evidence of similarity.
    adjacency[unknown, :] = False
    adjacency[:, unknown] = False
    np.fill_diagonal(adjacency, False)
    return adjacency


def correlation_adjacency(residuals, k=5, min_obs=52):
    """Symmetric k-nearest-neighbour graph of positively correlated residual returns.

    ``residuals`` is [weeks, stocks] and may contain NaN; correlations are pairwise
    complete and pairs with fewer than ``min_obs`` joint observations get no edge.
    Stock i proposes its ``k`` most correlated peers; an edge exists if either side
    proposes it (union), so degrees are at least the number of admissible proposals.
    """
    if k < 1:
        raise ValueError('k must be positive')
    values = np.asarray(residuals, dtype=float)
    n = values.shape[1]
    observed = np.isfinite(values)
    joint = observed.T.astype(float) @ observed.astype(float)
    filled = np.where(observed, values, 0.)
    sums = filled.T @ observed  # sums[i, j]: sum of x_i over weeks where both are observed
    cross = filled.T @ filled
    squares = (filled ** 2).T @ observed
    with np.errstate(divide='ignore', invalid='ignore'):
        mean_i, mean_j = sums / joint, sums.T / joint
        covariance = cross / joint - mean_i * mean_j
        variance_i = squares / joint - mean_i ** 2
        variance_j = squares.T / joint - mean_j ** 2
        correlation = covariance / np.sqrt(variance_i * variance_j)
        # A (near-)constant series has no defined correlation; pandas returns NaN there.
        flat = (variance_i <= 1e-12 * squares / joint) | (variance_j <= 1e-12 * squares.T / joint)
    correlation[(joint < min_obs) | flat | ~np.isfinite(correlation)] = -np.inf
    np.fill_diagonal(correlation, -np.inf)
    adjacency = np.zeros((n, n), dtype=bool)
    order = np.argsort(-correlation, axis=1, kind='stable')[:, :k]
    rows = np.repeat(np.arange(n), order.shape[1])
    keep = correlation[rows, order.ravel()] > 0  # Only positive co-movement defines a peer.
    adjacency[rows[keep], order.ravel()[keep]] = True
    return adjacency | adjacency.T


def random_adjacency(n, edges, rng):
    """Symmetric graph with ``edges`` undirected edges placed uniformly at random."""
    rows, cols = np.triu_indices(n, k=1)
    chosen = rng.choice(len(rows), size=min(edges, len(rows)), replace=False)
    adjacency = np.zeros((n, n), dtype=bool)
    adjacency[rows[chosen], cols[chosen]] = True
    return adjacency | adjacency.T


def build_adjacency(edge_sets, columns, sectors, residuals, k=5, min_obs=52, rng=None):
    """Union of the named edge sets. ``'random'`` matches the sector+correlation edge count."""
    adjacency = np.zeros((len(columns), len(columns)), dtype=bool)
    for name in edge_sets:
        if name == 'sector':
            adjacency |= sector_adjacency(columns, sectors)
        elif name == 'correlation':
            adjacency |= correlation_adjacency(residuals, k=k, min_obs=min_obs)
        elif name == 'random':
            if rng is None:
                raise ValueError('Random edges need a random generator')
            matched = build_adjacency(('sector', 'correlation'), columns, sectors, residuals, k, min_obs)
            adjacency |= random_adjacency(len(columns), int(matched.sum() // 2), rng)
        else:
            raise ValueError(f'Unknown edge set: {name}')
    return adjacency


# --------------------------------------------------------------------------- models
def _head(config):
    return nn.Sequential(
        nn.LayerNorm(config.d_model), nn.Linear(config.d_model, config.d_model),
        nn.GELU(), nn.Dropout(config.dropout), nn.Linear(config.d_model, 1))


class GraphAttentionModel(nn.Module):
    """Graph attention: the cross-sectional Transformer with attention confined to edges.

    Same embedding, encoder blocks and head as ``StockSetModel``; the only change is
    an attention mask that lets stock i attend to itself and to those graph neighbours
    that have features on that date. With a complete graph it gives that Transformer's
    predictions for every eligible stock; with no edges it is a per-stock network of the
    same depth and parameter count. Attention weights use scaled dot products
    (Transformer-style graph attention), not the additive scoring of the original GAT
    paper. Two layers give a two-hop receptive field. No stock-position embedding is
    used, so the model is equivariant to relabelling stocks together with the adjacency.

    Every stock may always attend to itself, so no attention row is ever empty, whatever
    the pattern of missing stocks; outputs of stocks without features are set to zero.
    """
    def __init__(self, n_features, config, adjacency):
        super().__init__()
        adjacency = torch.as_tensor(adjacency, dtype=torch.bool)
        self.register_buffer('adjacency', adjacency | adjacency.T)
        self.register_buffer('self_loops', torch.eye(len(adjacency), dtype=torch.bool))
        self.heads = config.heads
        self.embedding = nn.Linear(n_features, config.d_model)
        layer = nn.TransformerEncoderLayer(
            config.d_model, config.heads, dim_feedforward=2 * config.d_model,
            dropout=config.dropout, activation='gelu', batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.head = _head(config)

    def forward(self, x, valid):
        # blocked[b, i, j]: on date b, stock i may NOT attend to stock j.
        blocked = ~((self.adjacency[None] & valid[:, None, :]) | self.self_loops[None])
        h = self.encoder(self.embedding(x), mask=blocked.repeat_interleave(self.heads, dim=0))
        return self.head(h).squeeze(-1).masked_fill(~valid, 0.)


class GraphConvolutionModel(nn.Module):
    """Kipf-Welling GCN: H' = GELU(A_hat H W), A_hat = D^-1/2 (A + I) D^-1/2.

    Degrees are recomputed on each date over feature-valid stocks, so a stock with
    missing features neither sends nor receives messages on that date.
    """
    def __init__(self, n_features, config, adjacency):
        super().__init__()
        adjacency = torch.as_tensor(adjacency, dtype=torch.bool)
        self.register_buffer('graph', (adjacency | torch.eye(len(adjacency), dtype=torch.bool)).float())
        self.embedding = nn.Linear(n_features, config.d_model)
        self.layers = nn.ModuleList(nn.Linear(config.d_model, config.d_model) for _ in range(config.layers))
        self.dropout = nn.Dropout(config.dropout)
        self.activation = nn.GELU()
        self.head = _head(config)

    def forward(self, x, valid):
        present = valid.to(x.dtype)
        graph = self.graph * present[:, :, None] * present[:, None, :]
        scale = graph.sum(-1).clamp_min(1.).rsqrt()
        normalized = scale[:, :, None] * graph * scale[:, None, :]
        h = self.embedding(x)
        for layer in self.layers:
            h = self.dropout(self.activation(normalized @ layer(h)))
        return self.head(h).squeeze(-1).masked_fill(~valid, 0.)


def make_graph_model(kind, n_features, config, adjacency):
    if kind == 'gat':
        return GraphAttentionModel(n_features, config, adjacency)
    if kind == 'gcn':
        return GraphConvolutionModel(n_features, config, adjacency)
    raise ValueError(f'Unknown graph layer: {kind}')


# --------------------------------------------------------------------------- training
def fit_snapshot_model(factory, x, y, valid, train, val, config):
    """Train a latest-snapshot model with the protocol of ``transformer_alpha.fit_network``.

    ``factory()`` is called after seeding and must return an ``nn.Module`` mapping
    ``(x[dates], valid[dates])`` to per-stock predictions. Seeding, eligibility, the
    date-equal-weighted MSE, AdamW, gradient clipping, batching and early stopping
    follow ``fit_network`` step for step; a test checks bit-identical parameters when
    the factory builds that module's own cross-sectional Transformer.
    """
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    model = factory()
    valid = history_eligibility(valid, config.history_weeks)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    xt = torch.from_numpy(x)
    yt = torch.from_numpy(np.nan_to_num(y, nan=0.))
    vt = torch.from_numpy(valid)
    label_mask = torch.from_numpy(valid & np.isfinite(y))
    train = np.array([i for i in train if label_mask[i].sum() >= 2])
    val = np.array([i for i in val if label_mask[i].sum() >= 2])
    if len(train) < config.min_train_weeks or len(val) < 2:
        raise ValueError('Too few usable weekly sets for training or validation')

    def loss_for(ids):
        pred = model(xt[ids], vt[ids])
        mask = label_mask[ids]
        squared = (pred - yt[ids]).square().masked_fill(~mask, 0.)
        return (squared.sum(1) / mask.sum(1).clamp_min(1)).mean()

    best, best_state, stale, best_epoch = np.inf, None, 0, 0
    for epoch in range(config.epochs):
        model.train()
        shuffled = rng.permutation(train)
        for start in range(0, len(shuffled), config.batch_size):
            optimizer.zero_grad()
            loss = loss_for(shuffled[start:start + config.batch_size])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation_loss = sum(float(loss_for(val[start:start + config.batch_size])) *
                                  len(val[start:start + config.batch_size])
                                  for start in range(0, len(val), config.batch_size)) / len(val)
        if validation_loss < best - 1e-6:
            best, best_state = validation_loss, deepcopy(model.state_dict())
            best_epoch, stale = epoch + 1, 0
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {'best_epoch': best_epoch, 'validation_mse_pct': best,
                   'parameter_count': sum(p.numel() for p in model.parameters())}


def evaluation_positions(target, start, max_periods=None):
    positions = np.flatnonzero(target.index >= pd.Timestamp(start))
    positions = positions[positions < len(target) - 1]
    if max_periods is not None:
        positions = positions[:max_periods]
    if not len(positions):
        raise ValueError('No out-of-sample dates')
    return positions


def graph_forecasts(features, target, returns, sectors, config=None, start='2018-11-01',
                    max_periods=None, architectures=None, k=5, min_obs=52):
    """Walk-forward graph-model forecasts on the dates and stocks of ``run_comparison``.

    Returns (forecasts, training_log, graph_log). ``forecasts`` has the columns of the
    table exported by ``run_comparison`` so the two can be concatenated.
    """
    config = config or ExperimentConfig()
    architectures = architectures or GRAPH_ARCHITECTURES
    torch.set_num_threads(1)
    returns = returns.reindex(index=target.index, columns=target.columns)
    x, y, valid = make_panel(features, target)
    common_valid = history_eligibility(valid, config.history_weeks)
    xt, vt = torch.from_numpy(x), torch.from_numpy(common_valid)
    usable_dates = (common_valid & np.isfinite(y)).sum(axis=1) >= 2
    training_log, graph_log, forecasts = [], [], []
    fitted = {}
    sector_graph = sector_adjacency(target.columns, sectors)
    for step, pos in enumerate(evaluation_positions(target, start, max_periods)):
        date = target.index[pos]
        if step % config.refit_every == 0:
            train, val = split_dates(pos, config)
            train, val = train[usable_dates[train]], val[usable_dates[val]]
            # Edges see training rows only: labels y[s] with s <= train[-1] realise at
            # s + 1 <= val[0] - 1, before validation starts and long before ``pos``.
            residuals = np.where(common_valid[train], y[train], np.nan)
            fitted = {}
            for name, (kind, edge_sets) in architectures.items():
                adjacency = build_adjacency(edge_sets, target.columns, sectors, residuals, k, min_obs,
                                            rng=np.random.default_rng([config.seed, int(pos)]))
                fitted[name], log = fit_snapshot_model(
                    lambda: make_graph_model(kind, x.shape[-1], config, adjacency),
                    x, y, valid, train, val, config)
                training_log.append(dict(model=name, refit_date=date,
                    train_end=target.index[train[-1]], validation_end=target.index[val[-1]], **log))
                degree = adjacency.sum(1)
                graph_log.append(dict(model=name, refit_date=date, edges=int(adjacency.sum() // 2),
                    mean_degree=float(degree.mean()), max_degree=int(degree.max()),
                    isolated=int((degree == 0).sum()),
                    same_sector_share=float((adjacency & sector_graph).sum() / max(adjacency.sum(), 1))))
            print(f'Graph refit {date.date()} ({step + 1})', flush=True)
        eligible = common_valid[pos].copy()
        history = returns.iloc[max(0, pos - 52):pos]
        eligible &= np.isfinite(history.to_numpy()).all(axis=0)  # Same rule as run_comparison.
        assets = target.columns[eligible]
        if len(assets) < 2:
            raise ValueError(f'Insufficient eligible stocks at {date}')
        observed = target.iloc[pos].reindex(assets)
        with torch.no_grad():
            for name, model in fitted.items():
                prediction = model(xt[[pos]], vt[[pos]])[0].numpy()[eligible] / 100
                if not np.isfinite(prediction).all():
                    raise RuntimeError(f'{name} produced a nonfinite forecast at {date.date()}')
                forecasts.append(pd.DataFrame({'decision_date': date, 'ticker': assets, 'model': name,
                    'predicted_alpha': prediction, 'realized_alpha': observed.to_numpy()}))
    return (pd.concat(forecasts, ignore_index=True), pd.DataFrame(training_log),
            pd.DataFrame(graph_log))


# --------------------------------------------------------------------------- ensembles
def add_ensembles(forecasts, ensembles=None, standardized=None):
    """Append equal-weight averages of member forecasts (decimal weekly residual returns).

    A plain average lets a member with more dispersed forecasts dominate the ranking.
    Names listed in ``standardized`` instead average each member's cross-sectional z-score
    on every date and rescale by the members' mean cross-sectional standard deviation,
    so every member has the same influence and the result stays in return units.
    """
    if standardized is None:
        standardized = STANDARDIZED_ENSEMBLES if ensembles is None else ()
    ensembles = ENSEMBLES if ensembles is None else ensembles
    # Keep the forecast columns only: weights and sectors saved by ``run_comparison`` belong
    # to one portfolio rule and are recomputed by ``backtest_forecasts``.
    forecasts = forecasts[FORECAST_COLUMNS]
    wide = forecasts.pivot(index=['decision_date', 'ticker'], columns='model', values='predicted_alpha')
    # ``pivot`` sorts tickers; restore the order of the input table.
    wide = wide.reindex(pd.MultiIndex.from_frame(forecasts[['decision_date', 'ticker']].drop_duplicates()))
    realized = forecasts.drop_duplicates(['decision_date', 'ticker']).set_index(
        ['decision_date', 'ticker'])['realized_alpha']
    frames = [forecasts]
    for name, members in ensembles.items():
        missing = [m for m in members if m not in wide]
        if missing:
            raise KeyError(f'{name} needs forecasts for {missing}')
        if name in wide:
            raise ValueError(f'{name} already exists')
        block = wide[list(members)]
        if block.isna().any().any():
            raise ValueError(f'{name}: members do not cover identical dates and stocks')
        if name in standardized:
            by_date = block.groupby(level='decision_date', sort=False)
            spread = by_date.transform(lambda column: column.std(ddof=0))
            if (spread <= 0).any().any():
                raise ValueError(f'{name}: a member has constant forecasts on some date')
            score = (block - by_date.transform('mean')) / spread
            combined = score.mean(axis=1) * spread.mean(axis=1)
        else:
            combined = block.mean(axis=1)
        frame = combined.rename('predicted_alpha').reset_index()
        frame['model'] = name
        frame['realized_alpha'] = realized.reindex(block.index).to_numpy()
        frames.append(frame[forecasts.columns])
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- evaluation
def ledoit_wolf_covariance(history):
    """The shared risk model: Ledoit-Wolf on the 52 weekly returns before execution."""
    return pd.DataFrame(LedoitWolf().fit(history).covariance_,
                        index=history.columns, columns=history.columns)


def backtest_forecasts(forecasts, target, returns, factors, sectors, config=None,
                       covariance_fn=ledoit_wolf_covariance):
    """Portfolio returns for every model in a forecast table, under the shared rules.

    Mirrors the evaluation half of ``transformer_alpha.run_comparison``: residual-alpha
    mean-variance weights with stock/sector caps, settled through the shared weekly ledger
    ``transformer_alpha.settle_portfolio`` (10 bps on traded notional, holdings drifted by
    net asset value), returns indexed by realisation date. ``covariance_fn``
    receives the [<=52 weeks, eligible stocks] return history that ends before the
    execution close and must return a covariance DataFrame for those stocks.
    """
    config = config or ExperimentConfig()
    returns = returns.reindex(index=target.index, columns=target.columns)
    names = list(dict.fromkeys(forecasts['model']))
    by_model = {name: frame.set_index(['decision_date', 'ticker'])['predicted_alpha']
                for name, frame in forecasts.groupby('model', sort=False)}
    dates = sorted(forecasts['decision_date'].unique())
    records, previous = {n: [] for n in names}, {n: pd.Series(dtype=float) for n in names}
    for date in dates:
        date = pd.Timestamp(date)
        pos = target.index.get_loc(date)
        realized_date = target.index[pos + 1]
        reference = by_model[names[0]].loc[date].index
        covariance = covariance_fn(returns.iloc[max(0, pos - 52):pos][reference])
        next_returns = returns.iloc[pos + 1]
        for name in names:
            mu = by_model[name].loc[date]
            if len(mu) != len(reference) or not mu.index.isin(reference).all():
                raise ValueError(f'{name} covers different stocks at {date.date()}')
            mu = mu.reindex(reference)
            if not np.isfinite(mu.to_numpy()).all():
                raise ValueError(f'{name} has nonfinite forecasts at {date.date()}')
            weights = optimize_weights(mu, covariance, sectors, config, previous=previous[name])
            ledger, previous[name] = settle_portfolio(previous[name], weights, next_returns,
                                                      float(factors.loc[realized_date, 'RF']), config)
            ic = mu.corr(target.iloc[pos].reindex(mu.index), method='spearman')
            ledger['return'] = ledger.pop('return_')
            records[name].append(dict(date=realized_date, decision_date=date, rank_ic=ic, **ledger))
    results = {}
    for name, rows in records.items():
        frame = pd.DataFrame(rows).set_index('date')
        frame['equity'] = (1 + frame['return']).cumprod()
        results[name] = frame
    index = results[names[0]].index
    market = factors.loc[index, 'Mkt-RF'] + factors.loc[index, 'RF']
    results['Market (Benchmark)'] = pd.DataFrame({'return': market,
        'equity': (1 + market).cumprod(), 'turnover': 0., 'cost': 0.})
    return results


def forecast_correlation(forecasts):
    """Average over decision dates of the cross-sectional Spearman correlation of forecasts."""
    wide = forecasts.pivot(index=['decision_date', 'ticker'], columns='model', values='predicted_alpha')
    matrices = [frame.corr(method='spearman') for _, frame in wide.groupby(level='decision_date')]
    return sum(matrices) / len(matrices)


def forecast_dispersion(forecasts):
    """Mean over decision dates of each model's cross-sectional forecast standard deviation."""
    spread = forecasts.groupby(['model', 'decision_date'], sort=False)['predicted_alpha'].std(ddof=0)
    return spread.groupby(level='model', sort=False).mean()
