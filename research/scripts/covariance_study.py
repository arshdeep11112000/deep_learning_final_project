"""Development-only rolling covariance study. Run from the repository root."""
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf, oas
from threadpoolctl import threadpool_limits

RESIDUAL = "--residual" in sys.argv
OUT = Path("outputs/covariance_study")
if RESIDUAL:
    OUT = OUT/"residual"
PANEL_PATH = OUT/("residual_panel.npz" if RESIDUAL else "total_panel.npz")
WEEKLY_PATH = OUT/("weekly_residual.parquet" if RESIDUAL else "weekly_total.parquet")
if "--matched" in sys.argv:
    assert not RESIDUAL
    OUT = OUT/"matched"
    PANEL_PATH = OUT/"total_panel.npz"
OUT.mkdir(parents=True, exist_ok=True)
END = pd.Timestamp("2018-10-26")
START = perf_counter()


def log(*args):
    print(f"{perf_counter()-START:.1f}s", *args, flush=True)


def weekly_factors(index):
    from itertools import takewhile
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    assert index.max() == END
    with open("data/FamaFrench_5_Factors_daily_returns.csv") as source:
        columns = next(source).strip().split(',')
        rows = [line.strip().split(',') for line in takewhile(
            lambda line: line[:8] <= END.strftime('%Y%m%d'), source)
            if line[:8] >= '19971231']
    daily = pd.DataFrame(rows, columns=columns)
    daily.index = pd.to_datetime(daily.pop('Date'), format='%Y%m%d')
    return (daily.astype(float)/100+1).resample('W-FRI').prod().sub(1).loc[index]


def residual_returns(returns):
    factors = weekly_factors(returns.index)
    from equity_speed import ArrayCache, cached_ff5, FF5_COLUMNS, COEFFICIENTS
    # rolling_ff5 stores coefficients on the realization date, excluding that week.
    returns = returns.iloc[1:]
    factors = factors.loc[returns.index]
    with threadpool_limits(1):
        coef = cached_ff5(ArrayCache(OUT/'cache'), returns, factors, 52)
    excess = returns.sub(factors.RF, axis=0)
    residual = excess - sum(coef[key].mul(factors[factor], axis=0)
                            for factor,key in zip(FF5_COLUMNS, COEFFICIENTS[1:]))
    # Verify against direct fits on completed weekly returns, retaining the intercept in the outcome.
    for t in range(52, len(returns), 52):
        window = excess.iloc[t-52:t].dropna(axis=1)
        design = np.column_stack([np.ones(52), factors[FF5_COLUMNS].iloc[t-52:t]])
        beta = np.linalg.lstsq(design, window.values, rcond=None)[0][1:]
        actual = excess.iloc[t][window.columns] - factors[FF5_COLUMNS].iloc[t].values @ beta
        np.testing.assert_allclose(residual.iloc[t][window.columns], actual, atol=1e-10)
    log("checked lagged FF5 exposures")
    return residual


def daily_panels():
    calendar = pd.read_csv("data/FamaFrench_5_Factors_daily_returns.csv", usecols=["Date"])
    dates = pd.DatetimeIndex(pd.to_datetime(calendar.Date.astype(str), format="%Y%m%d"))
    dates = dates[(dates >= "1997-12-31") & (dates <= END)]
    raw = pd.read_parquet("data/sp500_prices_with_metadata.parquet",
                          columns=["date", "ticker", "adj_close", "close_unadj", "volume", "dividends"],
                          filters=[("date", "<=", END)])
    valid = raw.close_unadj.gt(0) & raw.volume.gt(0) & raw.adj_close.gt(0)
    raw["dollars"] = (raw.close_unadj * raw.volume).where(valid)

    def panel(column):
        return raw.pivot(index="date", columns="ticker", values=column).reindex(dates)

    def trailing(weekly):
        return weekly.rolling(52).sum().shift()

    volume = panel("dollars").resample("W-FRI")
    days = trailing(pd.Series(1, index=dates).resample("W-FRI").sum())
    count = trailing(volume.count())
    liquidity = trailing(volume.sum()).div(count).where(count.ge(.8 * days, axis=0))
    prices = panel("adj_close")
    # Prices and distributions are in split-adjusted units. Reinvest at the ex-date close.
    prices = prices.where(prices.gt(0))
    recorded = panel("dividends")
    distributions = recorded.copy()
    # Yahoo Finance adjusted close cross-check, 1998-09-25 and 2000-08-03.
    # QCOM had no dividend. Ford's recapitalization also changed the split factor.
    distributions.loc["1998-09-25", "QCOM"] = 0
    distributions.loc["2000-08-03", "F"] = (
        prices.loc["2000-08-02", "F"] * 1.0982 - prices.loc["2000-08-03", "F"]
    )
    assert not (distributions.fillna(0).ne(0) & prices.isna()).any().any()
    growth = (1 + distributions / prices).cumprod()
    total = prices * growth
    return total, liquidity, prices, recorded, distributions, panel("close_unadj")


def prepare():
    total, liquidity, prices, recorded, distributions, unadjusted = daily_panels()
    returns = total.resample("W-FRI").last().pct_change(fill_method=None)
    daily = total.pct_change(fill_method=None)
    expected = (prices + distributions) / prices.shift() - 1
    np.testing.assert_allclose(daily, expected, atol=1e-12)
    split = (prices / unadjusted).pct_change(fill_method=None)
    events = recorded.gt(0) | split.abs().gt(.01) | daily.abs().gt(.35)
    audit = pd.concat({key: frame.where(events).stack() for key, frame in {
        "recorded": recorded, "distribution": distributions, "factor_change": split,
        "price_return": prices.pct_change(fill_method=None), "total_return": daily
    }.items()}, axis=1)
    log("distributions", distributions.gt(0).sum().sum(), "MO", audit.loc[("2008-03-31","MO")].values)
    if RESIDUAL:
        returns = residual_returns(returns)
    eligible = returns.notna().rolling(104).sum().eq(104)
    rankings = liquidity.where(eligible).loc["2000":].iloc[:-1]
    rankings = rankings.loc[rankings.count(axis=1).ge(100)]
    histories, outcomes, members = [], [], []
    for date, row in rankings.iterrows():
        stocks = row.dropna().nlargest(100).index.sort_values()
        assert len(stocks) == 100
        i = returns.index.get_loc(date)
        histories.append(returns.iloc[i-103:i+1][stocks].values)
        outcomes.append(returns.iloc[i+1][stocks].values)
        members.append(stocks.tolist())
    x, y = np.array(histories), np.array(outcomes)
    log("snapshots", x.shape, rankings.index[[0,-1]], "missing outcomes", np.isnan(y).sum(),
        "minimum volatility", x[:, -52:].std(1).min(), "max absolute return", np.abs(x).max())
    assert np.isfinite(x).all() and np.isfinite(y).all() and returns.index[-1] == END
    membership = pd.DataFrame(members, index=rankings.index)
    membership.to_csv(OUT/"membership.csv")
    selected = pd.get_dummies(membership.stack()).groupby(level=0).max()
    for (day, ticker) in audit.index[daily.where(events).stack().reindex(audit.index).abs().gt(.35)]:
        friday = day + pd.offsets.Week(weekday=4, n=0)
        dates_used = selected.loc[friday-pd.Timedelta(weeks=1):friday+pd.Timedelta(weeks=103)]
        audit.loc[(day, ticker), "affected_snapshots"] = dates_used[ticker].sum() if ticker in selected else 0
    audit.to_csv(OUT/"actions.csv")
    returns.to_parquet(WEEKLY_PATH)
    holding = returns.index[returns.index.get_indexer(rankings.index)+1]
    assert holding[:-1].equals(rankings.index[1:])
    np.savez(PANEL_PATH, history=x, outcome=y, names=np.array(members),
             signals=rankings.index.values, holding=holding.values)


if __name__ == "__main__" and sys.argv[1] == "prepare":
    prepare()
