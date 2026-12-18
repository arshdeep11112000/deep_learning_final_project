"""Long-only score allocation and holding-week accounting."""
import cvxpy as cp
import numpy as np
import pandas as pd
from pypfopt import risk_models


def weekly_covariance(returns):
    clean = returns.dropna(axis=1)
    if clean.shape[1] < 2:
        return pd.DataFrame()
    return risk_models.CovarianceShrinkage(clean, returns_data=True, frequency=1).ledoit_wolf()


def allocate(scores, covariance, sectors, cap=.02, sector_cap=.25, weekly_vol=.15 / np.sqrt(52)):
    assets = scores.dropna().index.intersection(covariance.index)
    if len(assets) * cap < 1 - 1e-9:
        return pd.Series(dtype=float), 'insufficient eligible stocks'
    s = scores.loc[assets]
    if not (s.std(ddof=0) > 0):
        return pd.Series(dtype=float), 'constant forecast'
    z = ((s - s.mean()) / s.std(ddof=0)).to_numpy()
    sector = pd.Series(assets.map(lambda x: sectors.get(x, 'Unknown')))
    w = cp.Variable(len(assets))
    sigma = covariance.loc[assets, assets].to_numpy()
    constraints = [w >= 0, w <= cap, cp.sum(w) == 1,
                   cp.quad_form(w, cp.psd_wrap(sigma)) <= weekly_vol ** 2]
    constraints.extend(cp.sum(w[group.to_numpy()]) <= sector_cap for _, group in sector.groupby(sector).groups.items())
    problem = cp.Problem(cp.Maximize(z @ w - .1 * cp.sum_squares(w)), constraints)
    problem.solve(solver='CLARABEL')
    if w.value is None:
        return pd.Series(dtype=float), problem.status
    weights = pd.Series(np.maximum(w.value, 0), index=assets)
    weights = weights[weights > 1e-8]
    assert abs(weights.sum() - 1) < 1e-5 and weights.max() <= cap + 1e-6
    assert weights.groupby(lambda x: sectors.get(x, 'Unknown')).sum().max() <= sector_cap + 1e-6
    assert weights.dot(covariance.loc[weights.index, weights.index].dot(weights)) <= weekly_vol**2 + 1e-7
    return weights, problem.status


def holding_return(previous, weights, realized, cost_bps=10):
    # Missing returns use the last marked price, and their weight is disclosed.
    actual = realized.reindex(weights.index)
    missing_weight = weights[actual.isna()].sum()
    actual = actual.fillna(0)
    turnover = weights.subtract(previous, fill_value=0).abs().sum()
    gross = weights.dot(actual)
    cost = turnover * cost_bps / 10000
    drifted = weights * (1 + actual) / (1 + gross) if not weights.empty else weights
    return drifted, gross, turnover, cost, missing_weight
