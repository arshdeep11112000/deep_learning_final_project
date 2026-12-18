"""Classical ensemble with expanding, date-blocked Elastic Net validation."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet, enet_path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBRegressor


class TemporalElasticNet(BaseEstimator):
    def __init__(self, ratios=(.1, .5, .7, .9, .95, .99), n_alphas=50):
        self.ratios = ratios
        self.n_alphas = n_alphas

    def fit(self, X, y, groups):
        dates = np.unique(groups)
        assert len(dates) >= 6
        losses = np.zeros((len(self.ratios), self.n_alphas))
        relative = np.geomspace(1, .001, self.n_alphas)
        for past, future in TimeSeriesSplit(n_splits=5).split(dates):
            train = np.isin(groups, dates[past])
            test = np.isin(groups, dates[future])
            scaler = StandardScaler().fit(X[train])
            past_x = scaler.transform(X[train])
            future_x = scaler.transform(X[test])
            mean = y[train].mean()
            centered = y[train] - mean
            alpha_max = np.abs(past_x.T @ centered).max() / len(centered)
            for i, ratio in enumerate(self.ratios):
                _, weights, _ = enet_path(past_x, centered, l1_ratio=ratio,
                                          alphas=relative * max(alpha_max, 1e-12) / ratio,
                                          max_iter=10000)
                losses[i] += np.mean((future_x @ weights + mean - y[test, None]) ** 2, axis=0)
        best_ratio, best_alpha = np.unravel_index(losses.argmin(), losses.shape)
        ratio = self.ratios[best_ratio]
        self.scaler_ = StandardScaler().fit(X)
        standardized = self.scaler_.transform(X)
        ceiling = np.abs(standardized.T @ (y - y.mean())).max() / len(y)
        self.model_ = ElasticNet(alpha=relative[best_alpha] * max(ceiling, 1e-12) / ratio,
                                 l1_ratio=ratio, max_iter=10000).fit(standardized, y)
        return self

    def predict(self, X):
        return self.model_.predict(self.scaler_.transform(X))


class MLAlphaPredictor:
    def __init__(self):
        # Trees see cross-sectional standardized features. Elastic Net scales within each fold.
        self.scaler = FunctionTransformer()
        self.models = {
            'elasticnet': TemporalElasticNet(),
            'rf': RandomForestRegressor(n_estimators=100, max_depth=10,
                                        min_samples_leaf=20, random_state=42, n_jobs=1),
            'xgboost': XGBRegressor(n_estimators=100, max_depth=6, learning_rate=.1,
                                    subsample=.8, colsample_bytree=.8, random_state=42, n_jobs=1),
        }

    def fit_model(self, name, model, X, y, groups):
        if name == 'elasticnet':
            model.fit(X, y, groups)
        else:
            model.fit(X, y)
