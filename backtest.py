"""Run and cache the forward-residual baseline on the assignment comparison window."""
import argparse
from collections import Counter
from itertools import takewhile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from equity_speed import ArrayCache, cached_ff5, weekly_forecasts
from models import MLAlphaPredictor
from portfolio import (DEFAULT_OPTIMIZER, OPTIMIZERS, allocate, allocate_return,
                       holding_return, weekly_covariance)
from signals import (BETAS, FACTORS, build_target, compute_technical_features, select_universe)

END = pd.Timestamp('2020-11-20')
FIRST_HOLDING = pd.Timestamp('2018-11-09')
LOOKBACK = 104


def total_prices(close, distributions):
    """Split-adjusted units, reinvest on ex-date. Same corrections as covariance_study."""
    close = close.where(close.gt(0))
    distributions = distributions.copy()
    if 'QCOM' in close and pd.Timestamp('1998-09-25') in close.index:
        distributions.loc['1998-09-25','QCOM'] = 0
    if 'F' in close and pd.Timestamp('2000-08-03') in close.index:
        distributions.loc['2000-08-03','F'] = (
            close.loc['2000-08-02','F'] * 1.0982 - close.loc['2000-08-03','F'])
    assert not (distributions.fillna(0).ne(0) & close.isna()).any().any()
    return close * (1 + distributions / close).cumprod()


def daily_factor_panel(data):
    with (data / 'FamaFrench_5_Factors_daily_returns.csv').open() as f:
        fields = next(f).strip().split(',')
        rows = [line.strip().split(',') for line in
                takewhile(lambda line: line[:8] <= END.strftime('%Y%m%d'), f)
                if line[:8] >= '20000101']
    daily = pd.DataFrame(rows, columns=fields)
    daily.index = pd.to_datetime(daily.pop('Date'), format='%Y%m%d')
    return daily.astype(float) / 100


def read_inputs(data):
    daily = daily_factor_panel(data)
    raw = pd.read_parquet(
        data / 'sp500_prices_with_metadata.parquet',
        columns=['date','ticker','adj_close','close_unadj','volume','dividends'],
        filters=[('date','>=',daily.index[0].to_pydatetime()), ('date','<=',END.to_pydatetime())])
    raw = raw[raw.date.isin(daily.index)]
    close = raw.pivot(index='date', columns='ticker', values='adj_close').reindex(daily.index)
    distributions = raw.pivot(index='date', columns='ticker', values='dividends').reindex_like(close)
    prices = total_prices(close, distributions).resample('W-FRI').last()
    returns = prices.pct_change(fill_method=None).iloc[1:]
    assert returns.index[-1] == END and END < pd.Timestamp('2020-11-24')
    factors = (daily.add(1).resample('W-FRI').prod() - 1).loc[returns.index]
    factors['Market'] = (1 + daily['Mkt-RF'] + daily.RF).resample('W-FRI').prod() - 1
    sectors = pd.read_csv(data / 'sp500_metadata.csv').set_index('ticker').sector.dropna().to_dict()
    return raw, daily.index, prices, returns, factors, sectors


def inputs_for_mode(raw, calendar, prices, returns, factors, coefficients, mode, add_history):
    members = select_universe(raw, calendar, returns.index, mode)
    def normalize(panel):
        sample = panel.reindex_like(members).where(members)
        return sample.sub(sample.mean(axis=1), axis=0).div(sample.std(axis=1, ddof=0), axis=0)
    features = compute_technical_features(prices, returns)
    features.update({name: coefficients[name] for name in BETAS})
    history = coefficients['alpha_estimates'].shift(-1).where(members)
    if add_history:
        features['historical_alpha'] = history
    x = np.stack([normalize(panel).to_numpy() for panel in features.values()], axis=-1)
    target = build_target(returns, factors, coefficients).where(members)
    return x, normalize(target).to_numpy(), target, history, members


def forecast(cache, x, y, returns, dates, workers):
    valid = np.isfinite(x).all(axis=2)
    def load(t):
        i = returns.index.get_loc(t)
        # Row t-1's label uses week t, which has closed at the assumed signal cut.
        window = slice(i-LOOKBACK, i)
        train = valid[window] & np.isfinite(y[window])
        test = valid[i]
        groups = np.broadcast_to(np.arange(i-LOOKBACK,i)[:,None],train.shape)[train]
        assert len(np.unique(groups)) == LOOKBACK and int(test.sum()) >= 50
        return x[window][train], y[window][train], x[i,test], returns.columns[test].tolist(), groups
    with threadpool_limits(limits=1):
        result = weekly_forecasts(cache, dates, load, MLAlphaPredictor, workers, Counter(), {})
    if result is None or any(value is None for value in result.values()):
        raise RuntimeError('Forecast run failed. Successful individual forecasts remain cached.')
    return pd.DataFrame(result).T.reindex(columns=returns.columns)


def simulate(scores, history, target, returns, factors, sectors, optimizers):
    books, weights = [], {}
    prev = {(method, name): pd.Series(dtype=float) for method in optimizers
            for name in ('ensemble', 'historical_alpha')}
    market_excess = (factors.Market - factors.RF).rolling(156).mean()
    for t in scores.index:
        common = scores.loc[t].notna() & history.loc[t].notna()
        universe = scores.columns[common]
        cov = weekly_covariance(returns.loc[:t,universe].tail(52))
        held = t + pd.Timedelta(days=7)
        for name, signal in [('ensemble', scores.loc[t,universe]),
                             ('historical_alpha', history.loc[t,universe])]:
            outcome = target.loc[t,universe]
            ic = signal.corr(outcome,method='spearman')
            for method in optimizers:
                if method == 'target_risk':
                    w, status = allocate(signal, cov, sectors)
                else:
                    w, status = allocate_return(signal, cov, sectors, method,
                                                market_excess.at[t], factors.at[t,'RF'])
                weights[method,name,t] = w
                previous = prev[method,name]
                prev[method,name], gross, turnover, cost, missing = holding_return(previous,w,returns.loc[held])
                residual = w.dot(outcome.reindex(w.index).fillna(0))
                books.append(dict(holding_week=held, optimizer=method, signal=name, rank_ic=ic,
                                  ic_stocks=int(outcome.notna().sum()), positions=len(w), status=status,
                                  gross=gross, net=gross-cost, residual=residual, turnover=turnover,
                                  cost=cost, missing_weight=missing, market=factors.at[held,'Market'],
                                  rf=factors.at[held,'RF']))
    return pd.DataFrame(books), pd.DataFrame(weights).T.rename_axis(['optimizer','signal','signal_week'])


def summarize(book):
    result=[]
    for (method,name),g in book.groupby(['optimizer','signal'],sort=False):
        r=g.net
        excess=r-g.rf
        equity=np.r_[1.,(1+r).cumprod().to_numpy()]
        drawdown=(equity/np.maximum.accumulate(equity)-1).min()
        result.append(dict(optimizer=method,signal=name,weeks=len(g),invested=int(g.positions.gt(0).sum()),
                           mean_ic=g.rank_ic.mean(),total_return=equity[-1]-1,
                           cagr=equity[-1]**(52/len(g))-1,
                           volatility=r.std()*np.sqrt(52),
                           sharpe=excess.mean()/excess.std()*np.sqrt(52),
                           max_drawdown=drawdown,weekly_turnover=g.turnover.mean(),
                           mean_residual=g.residual.mean(),cost=g.cost.sum(),
                           market_return=(1+g.market).prod()-1))
    return pd.DataFrame(result).set_index(['optimizer','signal'])


def run(data, out, mode, workers=8, add_history=False, optimizer=DEFAULT_OPTIMIZER):
    optimizers = OPTIMIZERS if optimizer == 'all' else (optimizer,)
    if any(method not in OPTIMIZERS for method in optimizers):
        raise ValueError(f'Unknown optimizer {optimizer}')
    from hashlib import sha256
    from tempfile import NamedTemporaryFile
    out=Path(out)
    cache=ArrayCache(out/'cache')
    raw, calendar, prices, returns, factors, sectors = read_inputs(Path(data))
    dates = returns.index[(returns.index >= FIRST_HOLDING-pd.Timedelta(days=7)) & (returns.index < END)]
    # Include source and actual input contents, so edits and changed data invalidate results.
    source = Path(__file__).parent
    revisions = tuple(sha256((source/name).read_bytes()).hexdigest()
                      for name in ['backtest.py','signals.py','portfolio.py','models.py','equity_speed.py'])
    key = cache.path('backtest', (mode,add_history,optimizers,tuple(sorted(sectors.items()))),
                     (prices,returns,factors), (dates.to_numpy(),), revisions=revisions)
    if mode == 'top100':
        membership = select_universe(raw, calendar, returns.index, mode)
        key = cache.path('backtest', (key.stem,), (membership,))
    saved = key.with_suffix('.parquet')
    label = f'{mode}_with_history' if add_history else mode
    result_label = f'{label}_{optimizer}'
    if saved.exists():
        print(f'{label}: complete backtest cache hit',flush=True)
        book=pd.read_parquet(saved)
    else:
        coeff = cached_ff5(cache,returns,factors,52)
        x,y,target,history,members = inputs_for_mode(raw,calendar,prices,returns,factors,coeff,mode,add_history)
        if mode == 'top100':
            assert members.loc[dates].sum(axis=1).eq(100).all()
        print(f'{label}: {len(dates)} forecasts; first signal {dates[0].date()}',flush=True)
        scores=forecast(cache,x,y,returns,dates,workers)
        with threadpool_limits(limits=1):
            book,weights=simulate(scores,history,target,returns,factors,sectors,optimizers)
        out.mkdir(parents=True,exist_ok=True)
        scores.to_parquet(out/f'{label}_forecasts.parquet')
        weights.to_parquet(out/f'{result_label}_weights.parquet')
        members.loc[dates].to_parquet(out/f'{label}_membership.parquet')
        saved.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=saved.parent,suffix='.parquet',delete=False) as f:
            pending=Path(f.name)
        try:
            book.to_parquet(pending)
            pending.replace(saved)
        finally:
            pending.unlink(missing_ok=True)
    assert len(book)==2*len(dates)*len(optimizers) and book.holding_week.max()==END
    summary=summarize(book)
    book.to_csv(out/f'{result_label}_weekly.csv',index=False)
    summary.to_csv(out/f'{result_label}_summary.csv')
    print(summary.round(5).to_string(),flush=True)
    return summary


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',type=Path,default=Path('.'))
    parser.add_argument('--out-dir',type=Path,default=Path('outputs/assignment_comparison'))
    parser.add_argument('--universe',choices=['all','top100','both'],default='both')
    parser.add_argument('--optimizer',choices=[*OPTIMIZERS,'all'],default=DEFAULT_OPTIMIZER)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--add-history',action='store_true')
    args=parser.parse_args()
    modes=['top100','all'] if args.universe=='both' else [args.universe]
    for mode in modes:
        run(args.data_dir,args.out_dir,mode,args.workers,args.add_history,args.optimizer)
