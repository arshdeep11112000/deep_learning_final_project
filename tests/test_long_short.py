from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
import torch
from transformer_alpha import ExperimentConfig, optimize_weights, settle_portfolio, run_comparison


class LongShortTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.config = ExperimentConfig(portfolio_mode='long_short', max_weight=.2, sector_cap=.5)
        self.assets = list('ABCDEFGH')
        self.sectors = {a: str(i // 4) for i, a in enumerate(self.assets)}
        self.mu = pd.Series([-.04, -.02, .02, .04] * 2, index=self.assets)
        self.cov = pd.DataFrame(np.eye(8) * .001, index=self.assets, columns=self.assets)

    def test_optimizer_sides_net_gross_and_sector_caps(self):
        w = optimize_weights(self.mu, self.cov, self.sectors, self.config)
        self.assertAlmostEqual(w.sum(), 0., places=7)
        self.assertAlmostEqual(w.abs().sum(), 1., places=7)
        self.assertAlmostEqual(w.clip(lower=0).sum(), .5, places=7)
        self.assertAlmostEqual(-w.clip(upper=0).sum(), .5, places=7)
        self.assertLessEqual(w.abs().max(), .2 + 1e-7)
        for assets in [list('ABCD'), list('EFGH')]:
            self.assertAlmostEqual(w.loc[assets].sum(), 0., places=7)
            self.assertLessEqual(w.loc[assets].abs().sum(), .5 + 1e-7)
        self.assertTrue((w[self.mu < 0] <= 1e-8).all())
        self.assertTrue((w[self.mu > 0] >= -1e-8).all())
        with self.assertRaisesRegex(ValueError, 'infeasible'):
            optimize_weights(self.mu, self.cov, self.sectors, replace(self.config, sector_cap=.2))

    def test_odd_sector_middle_stock_excluded(self):
        assets = list('ABCDEFGHIJ')
        mu = pd.Series([-.04, -.02, 0, .02, .04] * 2, index=assets)
        sectors = {a: str(i // 5) for i, a in enumerate(assets)}
        cov = pd.DataFrame(np.eye(10) * .001, index=assets, columns=assets)
        w = optimize_weights(mu, cov, sectors, self.config)
        self.assertEqual(w['C'], 0.)
        self.assertEqual(w['H'], 0.)

    def test_signed_nav_borrow_cash_and_drift(self):
        w = pd.Series({'long': .5, 'short': -.5})
        realized = pd.Series({'long': .1, 'short': -.04})
        ledger, drift = settle_portfolio(pd.Series(dtype=float), w, realized, .001, self.config)
        fee = .001 + .5 * .01 / 52
        self.assertAlmostEqual(ledger['asset_return'], .07)
        self.assertAlmostEqual(ledger['cash_return'], .001)
        self.assertAlmostEqual(ledger['cash_weight'], 1.)
        self.assertAlmostEqual(ledger['cost'], fee)
        self.assertAlmostEqual(ledger['return_'], .071 - fee)
        np.testing.assert_allclose(drift, w * (1 + realized) / (1.071 - fee))
        cash_end = 1. + .001 - fee
        self.assertAlmostEqual(drift.sum() + cash_end / (1.071 - fee), 1.)
        no_rebate, _ = settle_portfolio(pd.Series(dtype=float), w, realized, .001,
                                        replace(self.config, cash_rate_fraction=0))
        self.assertEqual(no_rebate['cash_return'], 0.)

    def test_short_losses_missing_returns_and_bankruptcy(self):
        w = pd.Series({'long': .5, 'short': -.5})
        zero_cost = replace(self.config, cost_bps=0, short_borrow_bps_annual=0)
        for move, expected in [(.1, -.05), (-.1, .05)]:
            ledger, _ = settle_portfolio(w, w, pd.Series({'long': 0., 'short': move}), 0., zero_cost)
            self.assertAlmostEqual(ledger['return_'], expected)
        with self.assertRaisesRegex(ValueError, 'held long or short'):
            settle_portfolio(w, w, pd.Series({'long': 0., 'short': np.nan}), 0., self.config)
        with self.assertRaisesRegex(ValueError, 'nonpositive'):
            settle_portfolio(w, w, pd.Series({'long': 0., 'short': 3.}), 0., self.config)

    def test_long_only_nav_drift_includes_transaction_cost(self):
        w = pd.Series({'A': 1.})
        ledger, drift = settle_portfolio(pd.Series(dtype=float), w, pd.Series({'A': .1}), .01,
                                         ExperimentConfig())
        self.assertEqual(ledger['borrow_cost'], 0.)
        self.assertEqual(ledger['cash_return'], 0.)
        self.assertAlmostEqual(ledger['return_'], .099)
        self.assertAlmostEqual(drift['A'], 1.1 / 1.099)

    def test_replay_uses_identical_forecasts_without_fitting(self):
        rng = np.random.default_rng(8)
        dates = pd.date_range('2010-01-01', periods=80, freq='W-FRI')
        returns = pd.DataFrame(rng.normal(0, .01, (80, 8)), index=dates, columns=self.assets)
        features = {'return': returns.shift(1), 'vol': returns.rolling(3).std().shift(1)}
        target = returns.shift(-1)
        factors = pd.DataFrame({'Mkt-RF': .001, 'RF': .0001}, index=dates)
        cfg = replace(self.config, portfolio_mode='long_only', history_weeks=3, lookback=30,
                      min_train_weeks=15, validation_weeks=5, epochs=1, refit_every=2)
        kwargs = dict(features=features, target=target, returns=returns, factors=factors,
                      sectors=self.sectors, start=str(dates[60].date()), max_periods=3)
        _, source_log, source_forecasts = run_comparison(config=cfg, **kwargs)
        with patch('transformer_alpha.fit_network', side_effect=AssertionError('Unexpected model fitting')), \
             patch('transformer_alpha.fit_baseline', side_effect=AssertionError('Unexpected baseline fitting')):
            result, logs, forecasts = run_comparison(config=replace(cfg, portfolio_mode='long_short'),
                cached_forecasts=source_forecasts, cached_training_log=source_log, **kwargs)
            np.testing.assert_array_equal(forecasts.predicted_alpha, source_forecasts.predicted_alpha)
            pd.testing.assert_frame_equal(logs, source_log)
            self.assertIn('Cash (Benchmark)', result)
            for name, frame in result.items():
                if name.endswith('(Benchmark)'):
                    continue
                np.testing.assert_allclose(frame.gross_exposure, 1., atol=1e-7)
                np.testing.assert_allclose(frame.net_exposure, 0., atol=1e-7)
                np.testing.assert_allclose(frame.max_abs_sector_net, 0., atol=1e-7)
                np.testing.assert_allclose(frame.cost, frame.transaction_cost + frame.borrow_cost)
                np.testing.assert_allclose(frame['return'], frame.gross_return - frame.cost)
            broken = source_forecasts.copy()
            broken.loc[0, 'realized_alpha'] += 1
            with self.assertRaisesRegex(ValueError, 'labels differ'):
                run_comparison(config=cfg, cached_forecasts=broken, **kwargs)

    def test_invalid_cost_assumptions_rejected(self):
        for values in [dict(short_borrow_bps_annual=-1), dict(cash_rate_fraction=2),
                       dict(gross_exposure=0), dict(portfolio_mode='unknown')]:
            with self.assertRaises(ValueError):
                ExperimentConfig(**values)


if __name__ == '__main__':
    unittest.main()
