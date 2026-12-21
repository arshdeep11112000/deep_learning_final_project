"""IVV core plus a learned, self-financing stock overlay; optimize net Sharpe."""
from copy import deepcopy
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from direct_portfolio import (direct_eligibility, net_sharpe, portfolio_path,
                              sector_membership)
from transformer_alpha import StockSetModel, make_panel, predict_batch, settle_portfolio, split_dates


@dataclass
class IndexConfig:
    active_gross_cap: float = .60
    active_stock_cap: float = .02
    active_sector_gross_cap: float = .20
    publication_lag_business_days: int = 5
    max_snapshot_age_days: int = 62
    epochs: int = 60
    weekly_vol_floor: float = .001

    def __post_init__(self):
        values = [self.active_gross_cap, self.active_stock_cap,
                  self.active_sector_gross_cap, self.weekly_vol_floor]
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError('Exposure limits and volatility floor must be finite and positive')
        if self.active_gross_cap > 1 or self.epochs < 1:
            raise ValueError('Active gross cap must be <=1 and epochs positive')
        if self.publication_lag_business_days < 1 or self.max_snapshot_age_days < 1:
            raise ValueError('Use a positive publication lag and snapshot age limit')


def historical_anchor(holdings, dates, stocks, config):
    """As-of join using a disclosed availability-lag assumption, never backfill."""
    h = holdings.copy()
    h['as_of_date'] = pd.to_datetime(h.as_of_date)
    if h.duplicated(['as_of_date', 'ticker']).any():
        raise ValueError('Duplicate holdings identifiers')
    if not np.isfinite(h.weight).all() or (h.weight < 0).any():
        raise ValueError('Invalid holdings weights')
    if not np.allclose(h.groupby('as_of_date').weight.sum(), 1, atol=1e-6):
        raise ValueError('Each full equity snapshot must sum to one')
    wide = h.pivot(index='as_of_date', columns='ticker', values='weight').fillna(0).sort_index()
    releases = wide.index + pd.offsets.BDay(config.publication_lag_business_days)
    indices = releases.searchsorted(dates, side='right') - 1
    anchors = np.zeros((len(dates), len(stocks)), dtype=np.float32)
    used = pd.Series(pd.NaT, index=dates, dtype='datetime64[ns]')
    known = indices >= 0
    ages = (dates[known] - wide.index[indices[known]]).days
    # Unknown/stale membership disables the overlay, leaving the IVV core intact.
    known[np.flatnonzero(known)[ages > config.max_snapshot_age_days]] = False
    # Do not normalize the subset: all omitted constituents remain in the ETF core.
    anchors[known] = wide.reindex(columns=stocks, fill_value=0).to_numpy()[indices[known]]
    used.loc[known] = wide.index[indices[known]]
    return anchors, used


def constrain_overlay(scores, valid, groups, config):
    """Zero-net overlay, bounded stocks/sectors/gross. Zero logits reproduce IVV."""
    mask = valid.to(scores.dtype)
    raw = torch.tanh(scores) * mask
    raw = (raw - raw.sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)) * mask
    delta = raw * (config.active_stock_cap / 2)
    groups = groups.to(delta)
    sector_gross = delta.abs() @ groups.T
    scales = config.active_sector_gross_cap / sector_gross.clamp_min(config.active_sector_gross_cap)
    delta = delta * (scales @ groups)
    positive, negative = delta.clamp_min(0), (-delta).clamp_min(0)
    longs, shorts = positive.sum(1, keepdim=True), negative.sum(1, keepdim=True)
    matched = torch.minimum(longs, shorts)
    delta = positive * (matched / longs.clamp_min(1e-12)) - negative * (matched / shorts.clamp_min(1e-12))
    gross = delta.abs().sum(1, keepdim=True)
    return delta * (config.active_gross_cap / gross.clamp_min(config.active_gross_cap))


class IndexOverlayModel(nn.Module):
    def __init__(self, n_features, experiment, config):
        super().__init__()
        self.backbone = StockSetModel(n_features, experiment, attention=True)
        self.config = config
        self.register_buffer('index_only_policy', torch.tensor(False))

    def forward(self, x, valid, positions, groups):
        if bool(self.index_only_policy):
            return x.new_zeros((len(positions), x.shape[1]))
        safe = valid.clone(); safe[:, 0] |= ~safe.any(1)
        scores = predict_batch(self.backbone, x, safe, positions)
        return constrain_overlay(scores, valid[positions], groups, self.config)


def physical_weights(overlay):
    return torch.cat([overlay.new_ones((len(overlay), 1)), overlay], dim=1)


def fit_index_model(x, valid, outcomes, rf, train, val, groups, experiment, config):
    if len(train) < experiment.min_train_weeks or len(val) < 2:
        raise ValueError('Insufficient train/validation history')
    if (np.diff(train) != 1).any() or (np.diff(val) != 1).any() or train[-1] + 1 >= val[0]:
        raise ValueError('Chronological blocks with a purge are required')
    torch.manual_seed(experiment.seed)
    model = IndexOverlayModel(x.shape[-1], experiment, config)
    xt, vt = torch.from_numpy(x), torch.from_numpy(valid)
    rt, ft = torch.as_tensor(outcomes, dtype=xt.dtype), torch.as_tensor(rf, dtype=xt.dtype)
    optimizer = torch.optim.AdamW(model.parameters(), lr=experiment.learning_rate,
                                 weight_decay=experiment.weight_decay)

    def path(ids):
        delta = torch.cat([model(xt, vt, ids[j:j+experiment.batch_size], groups)
                           for j in range(0, len(ids), experiment.batch_size)])
        return portfolio_path(physical_weights(delta), rt[ids], ft[ids], experiment)['return']

    with torch.no_grad():
        base = physical_weights(xt.new_zeros((len(val), x.shape[1])))
        benchmark_score = float(net_sharpe(portfolio_path(base, rt[val], ft[val], experiment)['return'], ft[val]))
    best, state, best_epoch, stale = benchmark_score, None, 0, 0
    for epoch in range(config.epochs):
        model.train(); optimizer.zero_grad()
        loss = -net_sharpe(path(train), ft[train], config.weekly_vol_floor)
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        model.eval()
        with torch.no_grad():
            score = float(net_sharpe(path(val), ft[val]))
        if not np.isfinite(score):
            raise ValueError('Nonfinite validation score')
        if score > best + 1e-6:
            best, state, best_epoch, stale = score, deepcopy(model.state_dict()), epoch+1, 0
        else:
            stale += 1
        if stale >= experiment.patience:
            break
    if state is None:
        model.index_only_policy.fill_(True)
    else:
        model.load_state_dict(state)
    model.eval()
    return model, dict(best_epoch=best_epoch, epochs_run=epoch+1,
                      validation_net_sharpe=best, validation_index_sharpe=benchmark_score,
                      selected_index_only=bool(model.index_only_policy),
                      parameter_count=sum(p.numel() for p in model.parameters()))


def run_index_backtest(features, returns, factors, sectors, holdings, ivv_returns,
                       experiment, config, output, start='2018-11-01', max_periods=None):
    torch.set_num_threads(1)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    x, _, feature_valid = make_panel(features, returns)
    anchor, snapshot_dates = historical_anchor(holdings, returns.index, returns.columns, config)
    valid = direct_eligibility(feature_valid, returns.to_numpy(), experiment) & (anchor > 0)
    # Historical weight enters the model as an additional feature, in percentage points.
    x = np.concatenate([x, anchor[:, :, None] * 100], axis=-1).astype(np.float32)
    combined = pd.concat([ivv_returns.reindex(returns.index).rename('IVV'), returns], axis=1)
    outcomes = combined.shift(-1).to_numpy()
    rf = factors.RF.reindex(returns.index).shift(-1).to_numpy()
    groups = sector_membership(returns.columns, sectors)
    xt, vt = torch.from_numpy(x), torch.from_numpy(valid)
    positions = np.flatnonzero((returns.index >= pd.Timestamp(start)))
    positions = positions[positions < len(returns)-1][:max_periods]
    previous, benchmark_previous = pd.Series(dtype=float), pd.Series(dtype=float)
    records, benchmark, weights_export, logs = [], [], [], []
    for step, pos in enumerate(positions):
        date, next_date = returns.index[pos:pos+2]
        if step % experiment.refit_every == 0:
            train, val = split_dates(pos, experiment)
            required = np.r_[train, val, pos]
            if not np.isfinite(outcomes[required, 0]).all():
                raise ValueError('Missing ETF prices in training/evaluation')
            model, log = fit_index_model(x, valid, outcomes, rf, train, val, groups, experiment, config)
            logs.append(dict(refit_date=date, train_start=returns.index[train[0]],
                             train_end=returns.index[train[-1]], validation_start=returns.index[val[0]],
                             validation_end=returns.index[val[-1]],
                             train_anchor_coverage=float(snapshot_dates.iloc[train].notna().mean()),
                             validation_anchor_coverage=float(snapshot_dates.iloc[val].notna().mean()), **log))
            checkpoints = output / 'checkpoints'; checkpoints.mkdir(exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'experiment': asdict(experiment),
                        'index_config': asdict(config), 'stocks': list(returns.columns),
                        'features': list(features) + ['historical_index_weight_pct'],
                        'sectors': sectors, 'refit_date': str(date)}, checkpoints / f'{date.date()}.pt')
            print(f'Index overlay {date.date()}: epoch {log["best_epoch"]}, index-only={log["selected_index_only"]}', flush=True)
        with torch.no_grad():
            delta = model(xt, vt, [pos], groups)[0].numpy().astype(float)
        sector_labels = [sectors.get(s, 'Unknown') for s in returns.columns]
        sector_gross = pd.Series(abs(delta)).groupby(sector_labels).sum().max()
        if (abs(delta.sum()) > 1e-6 or abs(delta).sum() > config.active_gross_cap + 1e-6
            or abs(delta).max() > config.active_stock_cap + 1e-6
            or sector_gross > config.active_sector_gross_cap + 1e-6
            or abs(delta[~valid[pos]]).sum() > 1e-8):
            raise RuntimeError('Overlay constraint violation')
        w = pd.Series(np.r_[1., delta], index=combined.columns)
        ledger, previous = settle_portfolio(previous, w, combined.iloc[pos+1], float(rf[pos]), experiment)
        ledger['return'] = ledger.pop('return_')
        records.append(dict(date=next_date, decision_date=date, snapshot_date=snapshot_dates.iloc[pos],
                            active_gross=abs(delta).sum(), active_net=delta.sum(),
                            index_only=int(abs(delta).sum() < 1e-8), **ledger))
        bw = w * 0; bw['IVV'] = 1
        base, benchmark_previous = settle_portfolio(benchmark_previous, bw, combined.iloc[pos+1], float(rf[pos]), experiment)
        base['return'] = base.pop('return_'); benchmark.append(dict(date=next_date, **base))
        weights_export.append(pd.DataFrame({'decision_date': date, 'ticker': returns.columns,
            'historical_index_weight': anchor[pos], 'overlay_weight': delta,
            'estimated_total_stock_exposure': anchor[pos] + delta,
            'eligible': valid[pos], 'sector': sector_labels}))
    if not records:
        raise ValueError('No evaluation weeks')
    result = pd.DataFrame(records).set_index('date')
    base = pd.DataFrame(benchmark).set_index('date')
    for frame in [result, base]:
        frame['equity'] = (1 + frame['return']).cumprod()
    pd.concat(weights_export).to_csv(output / 'stock_adjustments.csv', index=False)
    pd.DataFrame(logs).to_csv(output / 'training_log.csv', index=False)
    result.to_csv(output / 'index_weekly.csv'); base.to_csv(output / 'ivv_weekly.csv')
    return result, base
