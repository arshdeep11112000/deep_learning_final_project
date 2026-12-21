"""End-to-end portfolio learning with chronological, cost-aware net-Sharpe training.

Features are already lagged one week by the notebook. Training outcomes are forward
TOTAL stock returns and RF, not residual-alpha labels. Out-of-sample performance
never participates in gradient updates or checkpoint selection.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from transformer_alpha import (StockSetModel, TemporalStockModel, history_eligibility,
                               make_panel, predict_batch, settle_portfolio, split_dates)


@dataclass
class DirectConfig:
    architecture: str = 'cross_sectional'
    epochs: int = 60
    weekly_vol_floor: float = 0.001  # 10 bps: stabilizes the TRAINING Sharpe denominator.
    cash_fallback: bool = True

    def __post_init__(self):
        if self.architecture not in ('cross_sectional', 'temporal', 'hybrid', 'mlp'):
            raise ValueError('Unknown direct architecture')
        if self.epochs < 1:
            raise ValueError('Direct epochs must be positive')
        if not np.isfinite(self.weekly_vol_floor) or self.weekly_vol_floor <= 0:
            raise ValueError('Direct volatility floor must be finite and positive')


def sector_membership(stocks, sectors):
    labels = [sectors.get(stock, 'Unknown') for stock in stocks]
    unique = sorted(set(labels))
    return torch.tensor([[float(label == sector) for label in labels] for sector in unique])


def constrain_weights(scores, valid, groups, config):
    """Differentiable feasibility mapping; no numerical optimizer or alpha gate.

    Bound each signed stock allocation with tanh; shrink sector blocks as needed,
    then the whole book for gross and net caps. Every later scaling is <=1, so
    earlier caps remain satisfied. This is not a Euclidean projection. Cash is the
    residual 1-sum(weights); no gross or neutrality target forces investment.
    """
    if config.net_exposure_cap <= 0:
        raise ValueError('Direct allocation requires a positive net-exposure cap')
    weights = config.max_weight * torch.tanh(scores)
    weights = weights.masked_fill(~valid, 0.)
    groups = groups.to(dtype=weights.dtype, device=weights.device)
    sector_gross = weights.abs() @ groups.T
    sector_scale = config.sector_cap / sector_gross.clamp_min(config.sector_cap)
    weights = weights * (sector_scale @ groups)
    gross = weights.abs().sum(dim=1, keepdim=True)
    weights = weights * (config.gross_exposure / gross.clamp_min(config.gross_exposure))
    net = weights.sum(dim=1, keepdim=True).abs()
    weights = weights * (config.net_exposure_cap / net.clamp_min(config.net_exposure_cap))
    return weights


class DirectPortfolioModel(nn.Module):
    def __init__(self, n_features, config, direct):
        super().__init__()
        self.config = config
        if direct.architecture in ('temporal', 'hybrid'):
            self.backbone = TemporalStockModel(n_features, config, hybrid=direct.architecture == 'hybrid')
        else:
            self.backbone = StockSetModel(n_features, config, attention=direct.architecture == 'cross_sectional')
        self.register_buffer('cash_only_policy', torch.tensor(False))

    def forward(self, x, valid, positions, groups):
        if bool(self.cash_only_policy):
            return x.new_zeros((len(positions), x.shape[1]))
        # Entirely ineligible dates must remain all cash without all-masked attention NaNs.
        safe_valid = valid.clone()
        safe_valid[:, 0] |= ~safe_valid.any(dim=1)
        scores = predict_batch(self.backbone, x, safe_valid, positions)
        return constrain_weights(scores, valid[positions], groups, self.config)


def portfolio_path(weights, realized_returns, rf, config, initial=None):
    """Differentiable counterpart of settle_portfolio, preserving chronological drift.

    Each sample is a decision date and its next-week realized return. Entry costs
    are included. Fees settle at week end; no terminal liquidation cost is added.
    A missing return for a held stock raises instead of masking it using hindsight.
    """
    if weights.shape != realized_returns.shape or len(weights) != len(rf):
        raise ValueError('Weights and forward outcome shapes differ')
    previous = weights.new_zeros(weights.shape[1]) if initial is None else initial
    finite = torch.isfinite(realized_returns)
    if ((weights.detach().abs() > 1e-10) & ~finite).any():
        raise ValueError('Missing forward return for a held stock in direct training')
    if not torch.isfinite(rf).all():
        raise ValueError('Missing forward RF in direct training')
    safe_returns = realized_returns.masked_fill(~finite, 0.)
    if ((weights.detach().abs() > 1e-10) & (safe_returns < -1)).any():
        raise ValueError('Invalid stock return in direct training')
    returns, turnovers, fees, borrows = [], [], [], []
    for i in range(len(weights)):
        w, r = weights[i], safe_returns[i]
        turnover = (w - previous).abs().sum()
        transaction = turnover * config.cost_bps / 10000
        borrow = (-w.clamp(max=0)).sum() * config.short_borrow_bps_annual / 10000 / 52
        cash = (1 - w.sum()) * rf[i] * config.cash_rate_fraction
        net = (w * r).sum() + cash - transaction - borrow
        if not torch.isfinite(net) or net.detach() <= -1:
            raise ValueError('Nonpositive/nonfinite NAV in direct training')
        previous = w * (1 + r) / (1 + net)
        returns.append(net); turnovers.append(turnover); fees.append(transaction); borrows.append(borrow)
    return {'return': torch.stack(returns), 'turnover': torch.stack(turnovers),
            'transaction_cost': torch.stack(fees), 'borrow_cost': torch.stack(borrows)}


def net_sharpe(net_returns, rf, vol_floor=0.):
    """Annualized mean excess return / sample excess volatility, optionally smoothed."""
    if len(net_returns) < 2:
        raise ValueError('Sharpe requires at least two chronological weeks')
    excess = net_returns - rf
    variance = excess.var(unbiased=True)
    if vol_floor == 0 and variance.detach() <= 1e-24:
        # Convention for an exactly risk-free policy, not an infinite Sharpe claim.
        return excess.mean() * 0.
    return excess.mean() * np.sqrt(52) / torch.sqrt(variance + vol_floor**2)


def direct_eligibility(feature_valid, returns, config):
    """Same complete feature history and 52 prior finite return weeks as comparators."""
    valid = history_eligibility(feature_valid, config.history_weeks)
    finite = np.isfinite(returns)
    counts = np.concatenate([np.zeros((1, finite.shape[1]), dtype=np.int64),
                             np.cumsum(finite, axis=0)], axis=0)
    risk_valid = np.zeros_like(valid)
    risk_valid[52:] = (counts[52:-1] - counts[:-53]) == 52
    return valid & risk_valid


def fit_direct_model(x, valid, forward_returns, forward_rf, train, val, groups, config, direct):
    if len(train) < config.min_train_weeks or len(val) < 2:
        raise ValueError('Insufficient direct training/validation weeks')
    if (np.diff(train) != 1).any() or (np.diff(val) != 1).any() or train[-1] + 1 >= val[0]:
        raise ValueError('Direct train/validation must be chronological contiguous blocks with a purge')
    torch.manual_seed(config.seed)
    model = DirectPortfolioModel(x.shape[-1], config, direct)
    xt, vt = torch.from_numpy(x), torch.from_numpy(valid)
    outcomes = torch.as_tensor(forward_returns, dtype=xt.dtype)
    rf = torch.as_tensor(forward_rf, dtype=xt.dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    def path(ids):
        # Chunk attention computation, then concatenate before chronological accounting.
        weights = torch.cat([model(xt, vt, ids[start:start + config.batch_size], groups)
                             for start in range(0, len(ids), config.batch_size)])
        return portfolio_path(weights, outcomes[ids], rf[ids], config)['return']

    with torch.no_grad():
        cash_returns = rf[val] * config.cash_rate_fraction
        cash_score = float(net_sharpe(cash_returns, rf[val]))
    best = cash_score if direct.cash_fallback else -np.inf
    best_state, best_epoch, stale, last_train = None, 0, 0, np.nan
    for epoch in range(direct.epochs):
        model.train()
        optimizer.zero_grad()
        realized = path(train)
        loss = -net_sharpe(realized, rf[train], direct.weekly_vol_floor)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite direct Sharpe loss')
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        last_train = float(-loss.detach())
        model.eval()
        with torch.no_grad():
            score = float(net_sharpe(path(val), rf[val]))
        if not np.isfinite(score):
            raise RuntimeError('Nonfinite validation Sharpe')
        if score > best + 1e-6:
            best, best_state, best_epoch, stale = score, deepcopy(model.state_dict()), epoch + 1, 0
        else:
            stale += 1
        if stale >= config.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        model.cash_only_policy.fill_(True)
    model.eval()
    return model, {'best_epoch': best_epoch, 'epochs_run': epoch + 1,
        'validation_net_sharpe': best, 'cash_validation_sharpe': cash_score,
        'last_training_stabilized_sharpe': last_train,
        'selected_cash': bool(model.cash_only_policy),
        'parameter_count': sum(p.numel() for p in model.parameters())}


def run_direct_backtest(features, returns, factors, sectors, config, direct=None,
                        start='2018-11-01', max_periods=None, checkpoint_dir=None):
    direct = direct or DirectConfig()
    if config.portfolio_mode != 'selective_ls' or config.net_exposure_cap <= 0:
        raise ValueError('Direct portfolio uses selective_ls exposure caps with a positive net cap')
    torch.set_num_threads(1)
    x, _, feature_valid = make_panel(features, returns)
    valid = direct_eligibility(feature_valid, returns.to_numpy(), config)
    forward_returns = returns.shift(-1).to_numpy()
    forward_rf = factors['RF'].reindex(returns.index).shift(-1).to_numpy()
    groups = sector_membership(returns.columns, sectors)
    xt, vt = torch.from_numpy(x), torch.from_numpy(valid)
    positions = np.flatnonzero(returns.index >= pd.Timestamp(start))
    positions = positions[positions < len(returns) - 1]
    if max_periods is not None:
        positions = positions[:max_periods]
    if not len(positions):
        raise ValueError('No out-of-sample dates for direct portfolio')
    records, logs, allocations = [], [], []
    previous = pd.Series(dtype=float)
    for step, pos in enumerate(positions):
        date, next_date = returns.index[pos], returns.index[pos+1]
        if step % config.refit_every == 0:
            train, val = split_dates(pos, config)
            model, log = fit_direct_model(x, valid, forward_returns, forward_rf,
                                          train, val, groups, config, direct)
            logs.append(dict(model='Direct Sharpe', refit_date=date,
                train_start=returns.index[train[0]], train_end=returns.index[train[-1]],
                validation_start=returns.index[val[0]], validation_end=returns.index[val[-1]],
                **log))
            if checkpoint_dir is not None:
                folder = Path(checkpoint_dir); folder.mkdir(parents=True, exist_ok=True)
                torch.save({'state_dict': model.state_dict(), 'experiment': asdict(config),
                            'direct': asdict(direct), 'features': list(features),
                            'stocks': list(returns.columns), 'sectors': sectors,
                            'refit_date': str(date)}, folder / f'{date.date()}.pt')
            print(f'Direct Sharpe refit {date.date()} ({step+1}/{len(positions)}), '
                  f'best epoch {log["best_epoch"]}, cash={log["selected_cash"]}', flush=True)
        with torch.no_grad():
            w = model(xt, vt, [pos], groups)[0].numpy().astype(float)
        weights = pd.Series(w, index=returns.columns)
        sector_labels = [sectors.get(a, 'Unknown') for a in returns.columns]
        sector_gross = weights.abs().groupby(sector_labels).sum()
        if (weights.abs().max() > config.max_weight + 1e-7 or
            weights.abs().sum() > config.gross_exposure + 1e-7 or
            abs(weights.sum()) > config.net_exposure_cap + 1e-7 or
            sector_gross.max() > config.sector_cap + 1e-7 or
            weights[~valid[pos]].abs().sum() > 1e-10):
            raise RuntimeError('Direct allocations violated eligibility or exposure constraints')
        ledger, previous = settle_portfolio(previous, weights, returns.iloc[pos+1],
                                            float(forward_rf[pos]), config)
        ledger['return'] = ledger.pop('return_')
        records.append(dict(date=next_date, decision_date=date, rank_ic=np.nan,
            max_abs_sector_net=float(weights.groupby(sector_labels).sum().abs().max()),
            max_sector_gross=float(sector_gross.max()), max_abs_weight=float(weights.abs().max()),
            n_long=int((weights > 1e-8).sum()), n_short=int((weights < -1e-8).sum()),
            cash_only=int(weights.abs().sum() < 1e-8), **ledger))
        allocations.append(pd.DataFrame({'decision_date': date, 'model': 'Direct Sharpe',
            'ticker': returns.columns, 'weight': w, 'sector': sector_labels,
            'portfolio_mode': 'direct_sharpe'}))
    result = pd.DataFrame(records).set_index('date')
    result['equity'] = (1 + result['return']).cumprod()
    return result, pd.DataFrame(logs), pd.concat(allocations, ignore_index=True)
