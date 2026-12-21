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


OPTIMIZERS = ('max_sharpe', 'target_risk', 'target_return')
DEFAULT_OPTIMIZER = OPTIMIZERS[0]
WEEKLY_SCORE_SCALE = .0025


def allocate_return(scores, covariance, sectors, method, market_excess, rf,
                    cap=.02, sector_cap=.25, annual_return=.10):
    """Use a common market return assumption and a fixed weekly residual tilt."""
    assets = scores.dropna().index.intersection(covariance.index)
    empty = pd.Series(dtype=float)
    if len(assets) * cap < 1 - 1e-9:
        return empty, 'insufficient eligible stocks'
    s = scores.loc[assets]
    if not (s.std(ddof=0) > 0):
        return empty, 'constant forecast'
    z = ((s - s.mean()) / s.std(ddof=0)).to_numpy()
    excess = market_excess + WEEKLY_SCORE_SCALE * z
    sector = pd.Series(assets.map(lambda x: sectors.get(x, 'Unknown')))
    matrix = covariance.loc[assets, assets].to_numpy()
    # Work in percentage units for conditioning. Columns map weights to risk.
    root = np.linalg.cholesky(matrix + np.eye(len(assets)) * 1e-12).T * 100
    w = cp.Variable(len(assets))
    if method == 'max_sharpe':
        # Homogeneous form. A solution exists only with positive excess return.
        scale = cp.Variable(nonneg=True)
        objective_constraint = (100 * excess) @ w == 1
    elif method == 'target_return':
        scale = 1
        objective_constraint = (100 * (excess + rf)) @ w >= 100 * ((1 + annual_return)**(1/52) - 1)
    else:
        raise ValueError(f'Unknown return optimizer {method}')
    constraints = [w >= 0, w <= cap * scale, cp.sum(w) == scale, objective_constraint]
    constraints.extend(cp.sum(w[group.to_numpy()]) <= sector_cap * scale
                       for _, group in sector.groupby(sector).groups.items())
    problem = cp.Problem(cp.Minimize(cp.sum_squares(root @ w)), constraints)
    problem.solve(solver='CLARABEL')
    if w.value is None:
        return empty, problem.status
    solution = np.maximum(w.value, 0)
    weights = pd.Series(solution / solution.sum(), index=assets)
    weights = weights[weights > 1e-8]
    assert abs(weights.sum() - 1) < 1e-5 and weights.max() <= cap + 1e-6
    assert weights.groupby(lambda x: sectors.get(x, 'Unknown')).sum().max() <= sector_cap + 1e-6
    if method == 'target_return':
        assert weights.dot(pd.Series(excess + rf, index=assets).loc[weights.index]) >= (1 + annual_return)**(1/52) - 1 - 1e-7
    else:
        assert weights.dot(pd.Series(excess, index=assets).loc[weights.index]) > 0
    return weights, problem.status
