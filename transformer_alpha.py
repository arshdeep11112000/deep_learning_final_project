"""Cross-sectional, temporal, and hybrid alpha experiments. Dates are whole training examples, never split stocks.

Inputs are weekly feature panels and forward one-week FF5 residual-return labels.
The notebook lags features one week; training also purges one decision date.
"""
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.covariance import LedoitWolf
from scipy.optimize import minimize
from xgboost import XGBRegressor


@dataclass
class ExperimentConfig:
    lookback: int = 104
    history_weeks: int = 12  # Past feature snapshots per stock, ending before execution.
    validation_weeks: int = 20
    min_train_weeks: int = 52
    refit_every: int = 4
    epochs: int = 60
    patience: int = 8
    batch_size: int = 8
    d_model: int = 32
    heads: int = 4
    layers: int = 2
    dropout: float = 0.15
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    seed: int = 42
    max_weight: float = 0.02
    sector_cap: float = 0.25
    risk_aversion: float = 5.0
    cost_bps: float = 10.0


class StockSetModel(nn.Module):
    """No positional encoding: predictions are equivariant to ticker ordering."""
    def __init__(self, n_features, config, attention=True):
        super().__init__()
        self.embedding = nn.Linear(n_features, config.d_model)
        if attention:
            layer = nn.TransformerEncoderLayer(
                config.d_model, config.heads, dim_feedforward=2 * config.d_model,
                dropout=config.dropout, activation='gelu', batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        else:
            self.encoder = None
        self.head = nn.Sequential(
            nn.LayerNorm(config.d_model), nn.Linear(config.d_model, config.d_model),
            nn.GELU(), nn.Dropout(config.dropout), nn.Linear(config.d_model, 1),
        )

    def forward(self, x, valid):
        h = self.embedding(x)
        if self.encoder is not None:
            h = self.encoder(h, src_key_padding_mask=~valid)
        return self.head(h).squeeze(-1)


NEURAL_ARCHITECTURES = {
    'Transformer': 'cross_sectional',
    'Temporal Transformer': 'temporal',
    'Hybrid Transformer': 'hybrid',
    'MLP ablation': 'mlp',
}


class TemporalStockModel(nn.Module):
    """Encode each stock's observed history; optionally mix stocks afterward.

    Input shape: [batch of decision dates, stocks, historical weeks, features].
    All historical weeks precede execution, so bidirectional temporal attention is
    safe. Only the final historical token is pooled; no future prediction tokens
    are supplied. Temporal positions are learned; stock positions are not encoded.
    """
    def __init__(self, n_features, config, hybrid=False):
        super().__init__()
        self.history_weeks = config.history_weeks
        self.embedding = nn.Linear(n_features, config.d_model)
        self.time_embedding = nn.Parameter(torch.empty(1, config.history_weeks, config.d_model))
        nn.init.normal_(self.time_embedding, std=0.02)
        def encoder():
            layer = nn.TransformerEncoderLayer(
                config.d_model, config.heads, dim_feedforward=2 * config.d_model,
                dropout=config.dropout, activation='gelu', batch_first=True)
            return nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
        self.temporal_encoder = encoder()
        self.stock_encoder = encoder() if hybrid else None
        self.head = nn.Sequential(
            nn.LayerNorm(config.d_model), nn.Linear(config.d_model, config.d_model),
            nn.GELU(), nn.Dropout(config.dropout), nn.Linear(config.d_model, 1))

    def forward(self, history, valid):
        batch, stocks, weeks, features = history.shape
        if weeks != self.history_weeks:
            raise ValueError('History length does not match the temporal position embeddings')
        if not valid.any(dim=1).all():
            raise ValueError('Every decision date needs at least one eligible stock')
        # Encode only eligible stocks, so missing histories cannot enter either encoder.
        flat = history.reshape(batch * stocks, weeks, features)
        indices = valid.reshape(-1).nonzero(as_tuple=True)[0]
        embedded = self.embedding(flat[indices]) + self.time_embedding
        latest = self.temporal_encoder(embedded)[:, -1, :]
        h = latest.new_zeros(batch * stocks, latest.shape[-1]).index_copy(0, indices, latest)
        h = h.reshape(batch, stocks, -1)
        if self.stock_encoder is not None:
            h = self.stock_encoder(h, src_key_padding_mask=~valid)
        return self.head(h).squeeze(-1).masked_fill(~valid, 0.)


def history_eligibility(valid, weeks):
    """Require a complete, feature-valid historical window for every compared model."""
    if weeks < 1:
        raise ValueError('history_weeks must be positive')
    result = np.zeros_like(valid, dtype=bool)
    if weeks <= len(valid):
        counts = np.concatenate([np.zeros((1, valid.shape[1]), dtype=np.int64),
                                 np.cumsum(valid, axis=0)], axis=0)
        result[weeks - 1:] = (counts[weeks:] - counts[:-weeks]) == weeks
    return result


def history_batch(x, positions, weeks):
    """Gather oldest-to-newest windows ending at each supplied decision-row index."""
    positions = torch.as_tensor(positions, dtype=torch.long, device=x.device)
    if weeks < 1 or (positions < weeks - 1).any() or (positions >= len(x)).any():
        raise ValueError('Insufficient feature history for requested decision dates')
    offsets = torch.arange(weeks - 1, -1, -1, device=x.device)
    return x[positions[:, None] - offsets[None, :]].permute(0, 2, 1, 3)


def predict_batch(model, x, valid, positions):
    if isinstance(model, TemporalStockModel):
        return model(history_batch(x, positions, model.history_weeks), valid[positions])
    return model(x[positions], valid[positions])


def make_panel(features, target):
    names = list(features)
    x = np.stack([
        features[n].reindex(index=target.index, columns=target.columns).to_numpy(float)
        for n in names
    ], axis=-1)
    valid = np.isfinite(x).all(axis=-1)
    # Features are already z-scored within each date; no future-fitted scaler.
    x = np.clip(np.nan_to_num(x, nan=0., posinf=0., neginf=0.), -5, 5).astype('float32')
    # Train in percentage-point units for stable neural gradients; invert at prediction.
    y = (100 * target.to_numpy(float)).astype('float32')
    return x, y, valid


def split_dates(position, config):
    # y[s] realizes at s+1. Excluding s=position-1 is a conservative one-date purge.
    stop = position - 1
    dates = np.arange(max(0, stop - config.lookback), stop)
    if len(dates) < config.min_train_weeks + config.validation_weeks + 1:
        raise ValueError('Insufficient history for chronological train/validation split')
    val = dates[-config.validation_weeks:]
    train = dates[:-(config.validation_weeks + 1)]  # Purge train/validation boundary too.
    return train, val


def fit_network(x, y, valid, train, val, config, attention=True, architecture=None):
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    architecture = architecture or ('cross_sectional' if attention else 'mlp')
    if architecture in ('temporal', 'hybrid'):
        model = TemporalStockModel(x.shape[-1], config, hybrid=architecture == 'hybrid')
    elif architecture in ('cross_sectional', 'mlp'):
        model = StockSetModel(x.shape[-1], config, attention=architecture == 'cross_sectional')
    else:
        raise ValueError(f'Unknown architecture: {architecture}')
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
        pred = predict_batch(model, xt, vt, ids)
        mask = label_mask[ids]
        # Each date receives equal weight even when its number of valid stocks differs.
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
            # Keep temporal validation memory bounded by the same date batch size.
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


def fit_baseline(x, y, valid, train, config):
    mask = valid[train] & np.isfinite(y[train])
    xx, yy = x[train][mask], y[train][mask]
    # Prespecified parameters: no row-wise CV that mixes stocks from the same date.
    models = [
        ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000),
        RandomForestRegressor(n_estimators=100, max_depth=6, min_samples_leaf=30,
                              random_state=config.seed, n_jobs=1),
        XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05,
                     subsample=0.8, colsample_bytree=0.8, random_state=config.seed, n_jobs=1),
    ]
    for model in models:
        model.fit(xx, yy)
    return models


def optimize_weights(mu, covariance, sectors, config):
    """Weekly residual-return utility; a common residual-alpha portfolio objective."""
    assets = mu.index
    labels = pd.Series([sectors.get(a, 'Unknown') for a in assets], index=assets)
    groups = [(labels == s).to_numpy(float) for s in labels.unique()]
    capacity = sum(min(config.sector_cap, g.sum() * config.max_weight) for g in groups)
    if capacity < 1 - 1e-8:
        raise ValueError('Stock/sector caps make full investment infeasible')
    cov = covariance.loc[assets, assets].to_numpy()
    expected = mu.to_numpy()
    constraints = [{'type': 'eq', 'fun': lambda w: w.sum() - 1}]
    constraints += [{'type': 'ineq', 'fun': lambda w, g=g: config.sector_cap - g @ w}
                    for g in groups]
    result = minimize(
        lambda w: config.risk_aversion * (w @ cov @ w) / 2 - expected @ w,
        np.full(len(assets), 1 / len(assets)),
        jac=lambda w: config.risk_aversion * cov @ w - expected,
        method='SLSQP', bounds=[(0, config.max_weight)] * len(assets),
        constraints=constraints, options={'ftol': 1e-10, 'maxiter': 500},
    )
    if not result.success:
        raise RuntimeError(f'Portfolio optimization failed: {result.message}')
    return pd.Series(result.x, index=assets)


def turnover(previous, current):
    union = previous.index.union(current.index)
    return float((current.reindex(union, fill_value=0) -
                  previous.reindex(union, fill_value=0)).abs().sum())


def run_comparison(features, target, returns, factors, sectors, config=None,
                   start='2018-11-01', max_periods=None):
    config = config or ExperimentConfig()
    torch.set_num_threads(1)
    returns = returns.reindex(index=target.index, columns=target.columns)
    x, y, valid = make_panel(features, target)
    common_valid = history_eligibility(valid, config.history_weeks)
    xt, vt = torch.from_numpy(x), torch.from_numpy(common_valid)
    positions = np.flatnonzero(target.index >= pd.Timestamp(start))
    positions = positions[positions < len(target) - 1]
    if max_periods is not None:
        positions = positions[:max_periods]
    if not len(positions):
        raise ValueError('No out-of-sample dates')
    names = ['ML ensemble', *NEURAL_ARCHITECTURES]
    records, previous = {n: [] for n in names}, {n: pd.Series(dtype=float) for n in names}
    training_log, forecasts = [], []
    for step, pos in enumerate(positions):
        date, realized_date = target.index[pos], target.index[pos + 1]
        if step % config.refit_every == 0:
            train, val = split_dates(pos, config)
            usable_dates = (common_valid & np.isfinite(y)).sum(axis=1) >= 2
            train, val = train[usable_dates[train]], val[usable_dates[val]]
            fitted = {}
            for name, architecture in NEURAL_ARCHITECTURES.items():
                fitted[name], log = fit_network(x, y, valid, train, val, config,
                                                architecture=architecture)
                training_log.append(dict(model=name, refit_date=date,
                    train_end=target.index[train[-1]], validation_end=target.index[val[-1]], **log))
            baseline = fit_baseline(x, y, common_valid, train, config)
            print(f'Refit {date.date()} ({step + 1}/{len(positions)})', flush=True)
        eligible = common_valid[pos].copy()
        # Risk inputs must also be known BEFORE the execution close.
        history = returns.iloc[max(0, pos - 52):pos]
        eligible &= np.isfinite(history.to_numpy()).all(axis=0)
        assets = target.columns[eligible]
        if len(assets) < 2:
            raise ValueError(f'Insufficient eligible stocks at {date}')
        covariance = pd.DataFrame(LedoitWolf().fit(history[assets]).covariance_,
                                  index=assets, columns=assets)
        preds = {'ML ensemble': np.mean([m.predict(x[pos, eligible]) for m in baseline], axis=0) / 100}
        with torch.no_grad():
            for name, model in fitted.items():
                # Attention sees all feature-valid stocks, independent of future label availability.
                preds[name] = predict_batch(model, xt, vt, [pos])[0].numpy()[eligible] / 100
        next_returns = returns.iloc[pos + 1]
        for name in names:
            mu = pd.Series(preds[name], index=assets)
            weights = optimize_weights(mu, covariance, sectors, config)
            held = weights[weights > 1e-10]
            if next_returns.reindex(held.index).isna().any():
                raise ValueError(f'Missing realized returns at {realized_date}; supply delisting data')
            traded = turnover(previous[name], weights)
            cost = traded * config.cost_bps / 10000
            asset_return = next_returns.reindex(weights.index).fillna(0.)
            gross = float(weights @ asset_return)
            net = gross - cost
            # Costs are deducted before return reporting; drift weights by the asset return.
            previous[name] = weights * (1 + asset_return) / (1 + gross)
            observed = target.iloc[pos].reindex(assets)
            ic = mu.corr(observed, method='spearman')
            records[name].append(dict(date=realized_date, decision_date=date, **{
                'return': net, 'turnover': traded, 'cost': cost, 'rank_ic': ic}))
            forecasts.append(pd.DataFrame({'decision_date': date, 'ticker': assets,
                'model': name, 'predicted_alpha': mu.to_numpy(), 'realized_alpha': observed.to_numpy()}))
    results = {}
    for name, rows in records.items():
        frame = pd.DataFrame(rows).set_index('date')
        frame['equity'] = (1 + frame['return']).cumprod()
        results[name] = frame
    dates = results[names[0]].index
    market = factors.loc[dates, 'Mkt-RF'] + factors.loc[dates, 'RF']
    results['Market (Benchmark)'] = pd.DataFrame({'return': market,
        'equity': (1 + market).cumprod(), 'turnover': 0., 'cost': 0.})
    return results, pd.DataFrame(training_log), pd.concat(forecasts, ignore_index=True)


def paired_block_bootstrap(enhanced, baseline, samples=2000, block=8, seed=42):
    """Paired circular-block CI for annualized mean net-return difference, not Sharpe."""
    aligned = pd.concat([enhanced, baseline], axis=1, join='inner').dropna()
    diff = (aligned.iloc[:, 0] - aligned.iloc[:, 1]).to_numpy()
    if len(diff) < 2 * block:
        return {'annual_mean_difference': diff.mean() * 52 if len(diff) else np.nan,
                'ci_low': np.nan, 'ci_high': np.nan, 'weeks': len(diff)}
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(diff), size=(samples, int(np.ceil(len(diff) / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % len(diff)).reshape(samples, -1)[:, :len(diff)]
    estimates = diff[indices].mean(1) * 52
    return {'annual_mean_difference': diff.mean() * 52,
            'ci_low': np.quantile(estimates, .025), 'ci_high': np.quantile(estimates, .975),
            'weeks': len(diff)}
