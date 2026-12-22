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
    portfolio_mode: str = 'long_only'
    gross_exposure: float = 1.0  # L/S: 0.5 long + 0.5 short at the default.
    short_borrow_bps_annual: float = 100.0  # Scenario assumption, not measured borrow data.
    tail_fraction: float = 0.20
    alpha_cutoff_bps: float = 20.0
    net_exposure_cap: float = 0.25
    cash_rate_fraction: float = 1.0  # Fraction of FF RF earned on cash/collateral.

    def __post_init__(self):
        if self.portfolio_mode not in ('long_only', 'long_short', 'selective_ls'):
            raise ValueError('portfolio_mode must be long_only, long_short, or selective_ls')
        if not 0 < self.tail_fraction <= 0.5:
            raise ValueError('tail_fraction must be in (0, 0.5]')
        if not np.isfinite(self.alpha_cutoff_bps) or self.alpha_cutoff_bps < 0:
            raise ValueError('alpha_cutoff_bps must be finite and nonnegative')
        if not 0 <= self.net_exposure_cap <= 1:
            raise ValueError('net_exposure_cap must be in [0, 1]')
        if not 0 < self.gross_exposure <= 2:
            raise ValueError('gross_exposure must be in (0, 2]')
        if not 0 <= self.cash_rate_fraction <= 1:
            raise ValueError('cash_rate_fraction must be in [0, 1]')
        if not np.isfinite(self.short_borrow_bps_annual) or self.short_borrow_bps_annual < 0:
            raise ValueError('short borrow costs must be finite and nonnegative')
        if not np.isfinite(self.cost_bps) or self.cost_bps < 0:
            raise ValueError('transaction costs must be finite and nonnegative')
        if not 0 < self.max_weight <= 1 or not 0 < self.sector_cap <= 2:
            raise ValueError('Invalid stock or sector exposure cap')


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


def optimize_weights(mu, covariance, sectors, config, previous=None):
    """Weekly residual-return utility; a common residual-alpha portfolio objective."""
    if config.portfolio_mode == 'selective_ls':
        return optimize_selective(mu, covariance, sectors, config, previous)
    if config.portfolio_mode == 'long_short':
        return optimize_long_short(mu, covariance, sectors, config)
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


def optimize_long_short(mu, covariance, sectors, config):
    """Sector-neutral, fixed-gross QP with forecast-ranked, disjoint long/short sides.

    The upper/lower halves WITHIN each sector are long/short candidates; an odd
    middle stock is excluded. Signs are fixed before optimization, avoiding the
    nonconvex fixed-absolute-gross constraint and overlapping long/short positions.
    Sector caps constrain gross notional relative to NAV, not the nearly-zero net.
    """
    assets = mu.index
    labels = np.array([sectors.get(a, 'Unknown') for a in assets])
    signs = np.zeros(len(assets))
    groups, capacities = [], []
    for sector in sorted(set(labels)):
        indices = np.flatnonzero(labels == sector)
        ranked = sorted(indices, key=lambda i: (float(mu.iloc[i]), str(assets[i])))
        half = len(ranked) // 2
        if not half:
            continue
        signs[ranked[:half]] = -1
        signs[ranked[-half:]] = 1
        group = (labels == sector).astype(float)
        groups.append(group)
        capacities.append(min(config.sector_cap, 2 * half * config.max_weight))
    total_capacity = sum(capacities)
    if total_capacity < config.gross_exposure - 1e-10:
        raise ValueError('Stock/sector caps make the requested sector-neutral L/S gross exposure infeasible')
    # Allocate each sector proportionally to its feasible balanced-book capacity.
    initial = np.zeros(len(assets))
    for group, capacity in zip(groups, capacities):
        active = (group > 0) & (signs != 0)
        initial[active] = config.gross_exposure * capacity / total_capacity / active.sum()
    cov = covariance.loc[assets, assets].to_numpy()
    expected = mu.to_numpy()
    constraints = [{'type': 'eq', 'fun': lambda u: u.sum() - config.gross_exposure,
                    'jac': lambda u: np.ones(len(u))}]
    for group in groups:
        signed_group = group * signs
        constraints.append({'type': 'eq', 'fun': lambda u, g=signed_group: g @ u,
                            'jac': lambda u, g=signed_group: g})
        constraints.append({'type': 'ineq', 'fun': lambda u, g=group: config.sector_cap - g @ u,
                            'jac': lambda u, g=group: -g})
    result = minimize(
        lambda u: config.risk_aversion * ((signs*u) @ cov @ (signs*u)) / 2 - expected @ (signs*u),
        initial, jac=lambda u: signs * (config.risk_aversion * cov @ (signs*u) - expected),
        method='SLSQP', bounds=[(0, config.max_weight if sign else 0) for sign in signs],
        constraints=constraints, options={'ftol': 1e-10, 'maxiter': 500})
    if not result.success:
        raise RuntimeError(f'L/S portfolio optimization failed: {result.message}')
    weights = signs * result.x
    if (abs(np.abs(weights).sum() - config.gross_exposure) > 1e-7 or
        abs(weights.sum()) > 1e-7 or np.abs(weights).max() > config.max_weight + 1e-7 or
        any(abs(group @ weights) > 1e-7 or group @ np.abs(weights) > config.sector_cap + 1e-7
            for group in groups)):
        raise RuntimeError('L/S optimizer returned weights outside exposure constraints')
    return pd.Series(weights, index=assets)


def selective_candidates(mu, config):
    """Hard entry/holding gate: cross-sectional tails AND absolute weekly alpha.

    Ranking is global, not within sectors. The short gate additionally covers one
    week's assumed borrow fee. These are point-forecast gates, not calibrated
    confidence probabilities. Stocks outside the gate must be closed.
    """
    if not np.isfinite(mu.to_numpy()).all():
        raise ValueError('Selective portfolio requires finite alpha predictions')
    count = int(np.floor(len(mu) * config.tail_fraction))
    signs = pd.Series(0., index=mu.index)
    if count == 0:
        return signs
    ranked = sorted(mu.index, key=lambda a: (float(mu[a]), str(a)))
    cutoff = config.alpha_cutoff_bps / 10000
    borrow_weekly = config.short_borrow_bps_annual / 10000 / 52
    for asset in ranked[-count:]:
        if mu[asset] > cutoff:
            signs[asset] = 1.
    for asset in ranked[:count]:
        if mu[asset] < -(cutoff + borrow_weekly):
            signs[asset] = -1.
    return signs


def optimize_selective(mu, covariance, sectors, config, previous=None):
    """Variable-gross convex QP with turnover and short-borrow penalties.

    Magnitudes u have signs fixed by the forecast gates; z linearizes |w - w_prev|.
    Gross and net exposures are caps, not targets. All cash is always feasible.
    Forced exits outside the candidate set add a constant to the objective and are
    charged in full by the return ledger. Cash carry is reported by the ledger;
    this objective remains residual-alpha utility, not predicted total NAV return.
    """
    previous = pd.Series(dtype=float) if previous is None else previous
    candidate_signs = selective_candidates(mu, config)
    active = candidate_signs[candidate_signs != 0].index
    weights = pd.Series(0., index=mu.index)
    if not len(active):
        return weights
    signs = candidate_signs.loc[active].to_numpy()
    expected = mu.loc[active].to_numpy()
    cov = covariance.loc[active, active].to_numpy()
    prior = previous.reindex(active, fill_value=0.).to_numpy()
    count = len(active)
    identity = np.eye(count)
    zero = np.zeros(count)
    # All constraints have the form A @ [u, z] <= b.
    blocks = [np.c_[np.diag(signs), -identity], np.c_[-np.diag(signs), -identity],
              np.r_[np.ones(count), zero][None, :],
              np.r_[signs, zero][None, :], np.r_[-signs, zero][None, :]]
    limits = [prior, -prior, np.array([config.gross_exposure]),
              np.array([config.net_exposure_cap]), np.array([config.net_exposure_cap])]
    labels = np.array([sectors.get(a, 'Unknown') for a in active])
    for sector in sorted(set(labels)):
        blocks.append(np.r_[(labels == sector).astype(float), zero][None, :])
        limits.append(np.array([config.sector_cap]))
    matrix, bound = np.vstack(blocks), np.concatenate(limits)
    borrow = (signs < 0) * config.short_borrow_bps_annual / 10000 / 52
    trade_cost = config.cost_bps / 10000

    def objective(v):
        w = signs * v[:count]
        return (config.risk_aversion * (w @ cov @ w) / 2 - expected @ w +
                borrow @ v[:count] + trade_cost * v[count:].sum())

    def gradient(v):
        return np.r_[signs * (config.risk_aversion * cov @ (signs * v[:count]) - expected) + borrow,
                     np.full(count, trade_cost)]

    initial = np.r_[zero, np.abs(prior)]
    result = minimize(objective, initial, jac=gradient, method='SLSQP',
        bounds=[(0., config.max_weight)] * count + [(0., None)] * count,
        constraints=[{'type': 'ineq', 'fun': lambda v: bound - matrix @ v,
                      'jac': lambda v: -matrix}],
        options={'ftol': 1e-11, 'maxiter': 500})
    if not result.success or (matrix @ result.x - bound).max() > 1e-7:
        raise RuntimeError(f'Selective portfolio optimization failed: {result.message}')
    weights.loc[active] = signs * result.x[:count]
    weights.loc[weights.abs() < 1e-9] = 0.
    if (weights.abs().sum() > config.gross_exposure + 1e-7 or
        abs(weights.sum()) > config.net_exposure_cap + 1e-7 or
        weights.abs().max() > config.max_weight + 1e-7):
        raise RuntimeError('Selective portfolio exceeded its exposure limits')
    return weights


def settle_portfolio(previous, weights, realized_returns, rf_weekly, config):
    """One weekly NAV ledger; fees settle at period end, then holdings drift by net NAV.

    Weights are signed dollars divided by start-of-week equity. Cash equals one
    minus net stock exposure; negative stock positions are liabilities, not cash
    allocations. Short-sale collateral is assumed to earn the configured fraction
    of RF. Borrow fees apply to starting short notional at a simple annual/52 rate.
    """
    aligned = realized_returns.reindex(weights.index)
    held = weights.abs() > 1e-10
    finite = np.isfinite(aligned.to_numpy())
    if (held & ~finite).any():
        raise ValueError('Missing/nonfinite realized returns for a held long or short stock')
    if (aligned[held] < -1).any() or not np.isfinite(rf_weekly):
        raise ValueError('Invalid realized stock or cash return')
    aligned = aligned.where(finite, 0.)
    traded = turnover(previous, weights)
    transaction_cost = traded * config.cost_bps / 10000
    long_exposure = float(weights.clip(lower=0).sum())
    short_exposure = float(-weights.clip(upper=0).sum())
    cash_weight = 1 - float(weights.sum())
    borrow_cost = short_exposure * config.short_borrow_bps_annual / 10000 / 52
    asset_return = float(weights @ aligned)
    cash_return = cash_weight * rf_weekly * config.cash_rate_fraction
    gross_return = asset_return + cash_return
    cost = transaction_cost + borrow_cost
    net_return = gross_return - cost
    if not np.isfinite(net_return) or 1 + net_return <= 0:
        raise ValueError('Portfolio equity became nonpositive or nonfinite')
    drifted = weights * (1 + aligned) / (1 + net_return)
    return dict(return_=net_return, gross_return=gross_return, asset_return=asset_return,
                cash_return=cash_return, cash_weight=cash_weight, turnover=traded,
                cost=cost, transaction_cost=transaction_cost, borrow_cost=borrow_cost,
                long_exposure=long_exposure, short_exposure=short_exposure,
                gross_exposure=long_exposure+short_exposure,
                net_exposure=long_exposure-short_exposure), drifted


def turnover(previous, current):
    union = previous.index.union(current.index)
    return float((current.reindex(union, fill_value=0) -
                  previous.reindex(union, fill_value=0)).abs().sum())


def run_comparison(features, target, returns, factors, sectors, config=None,
                   start='2018-11-01', max_periods=None, cached_forecasts=None, cached_training_log=None):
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
    cache = None
    if cached_forecasts is not None:
        cache = cached_forecasts.copy()
        cache['decision_date'] = pd.to_datetime(cache['decision_date'])
        if cache.duplicated(['decision_date', 'model', 'ticker']).any():
            raise ValueError('Cached forecasts contain duplicate decision/model/ticker rows')
        if set(cache['model']) != set(names):
            raise ValueError('Cached forecasts do not contain exactly the expected model set')
        if cached_training_log is not None:
            training_log = cached_training_log.to_dict('records')
    for step, pos in enumerate(positions):
        date, realized_date = target.index[pos], target.index[pos + 1]
        if cache is None and step % config.refit_every == 0:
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
        if cache is None:
            preds = {'ML ensemble': np.mean([m.predict(x[pos, eligible]) for m in baseline], axis=0) / 100}
            with torch.no_grad():
                for name, model in fitted.items():
                    preds[name] = predict_batch(model, xt, vt, [pos])[0].numpy()[eligible] / 100
        else:
            preds = {}
            for name in names:
                rows = cache.loc[(cache.decision_date == date) & (cache.model == name)].set_index('ticker')
                if set(rows.index) != set(assets):
                    raise ValueError(f'Cached forecast eligibility differs at {date} for {name}')
                rows = rows.reindex(assets)
                if not np.isfinite(rows.predicted_alpha).all():
                    raise ValueError('Cached predictions must be finite')
                if not np.allclose(rows.realized_alpha, target.loc[date, assets], equal_nan=True):
                    raise ValueError('Cached forecast labels differ from current data')
                preds[name] = rows.predicted_alpha.to_numpy()
            if step % config.refit_every == 0:
                print(f'Replaying forecasts {date.date()} ({step + 1}/{len(positions)})', flush=True)
        next_returns = returns.iloc[pos + 1]
        for name in names:
            mu = pd.Series(preds[name], index=assets)
            weights = optimize_weights(mu, covariance, sectors, config, previous=previous[name])
            ledger, previous[name] = settle_portfolio(previous[name], weights, next_returns,
                                                      float(factors.loc[realized_date, 'RF']), config)
            ledger['return'] = ledger.pop('return_')
            sector_weights = weights.groupby([sectors.get(a, 'Unknown') for a in assets]).sum()
            sector_gross = weights.abs().groupby([sectors.get(a, 'Unknown') for a in assets]).sum()
            ledger['max_abs_sector_net'] = float(sector_weights.abs().max())
            ledger['max_sector_gross'] = float(sector_gross.max())
            ledger['max_abs_weight'] = float(weights.abs().max())
            ledger['n_long'] = int((weights > 1e-8).sum())
            ledger['n_short'] = int((weights < -1e-8).sum())
            ledger['cash_only'] = int(weights.abs().sum() < 1e-8)
            observed = target.iloc[pos].reindex(assets)
            ic = mu.corr(observed, method='spearman')
            records[name].append(dict(date=realized_date, decision_date=date, rank_ic=ic, **ledger))
            forecasts.append(pd.DataFrame({'decision_date': date, 'ticker': assets,
                'model': name, 'predicted_alpha': mu.to_numpy(), 'realized_alpha': observed.to_numpy(),
                'weight': weights.to_numpy(), 'sector': [sectors.get(a, 'Unknown') for a in assets],
                'portfolio_mode': config.portfolio_mode}))
    results = {}
    for name, rows in records.items():
        frame = pd.DataFrame(rows).set_index('date')
        frame['equity'] = (1 + frame['return']).cumprod()
        results[name] = frame
    dates = results[names[0]].index
    market = factors.loc[dates, 'Mkt-RF'] + factors.loc[dates, 'RF']
    results['Market (Benchmark)'] = pd.DataFrame({'return': market,
        'equity': (1 + market).cumprod(), 'turnover': 0., 'cost': 0.})
    if config.portfolio_mode in ('long_short', 'selective_ls'):
        cash = factors.loc[dates, 'RF']
        results['Cash (Benchmark)'] = pd.DataFrame({'return': cash,
            'equity': (1 + cash).cumprod(), 'turnover': 0., 'cost': 0.})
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
