import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from direct_portfolio import portfolio_path, sector_membership
from index_portfolio import (IndexConfig, historical_anchor, constrain_overlay,
                             physical_weights, fit_index_model, run_index_backtest)
from scripts.download_index_data import parse_holdings
from transformer_alpha import ExperimentConfig, settle_portfolio


class IndexTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = IndexConfig(epochs=2)
        self.exp = ExperimentConfig(lookback=35, validation_weeks=5, min_train_weeks=20,
            history_weeks=3, d_model=8, heads=2, layers=1, batch_size=8, patience=2)
        self.stocks = list('ABCDEFGH')
        self.sectors = {s: str(i//4) for i, s in enumerate(self.stocks)}
        self.groups = sector_membership(self.stocks, self.sectors)

    def test_overlay_limits_gradients_and_empty_dates(self):
        torch.manual_seed(1)
        scores = torch.randn(4, 8, requires_grad=True)
        mask = torch.ones_like(scores, dtype=torch.bool); mask[0] = False; mask[1, 0] = False
        cfg = IndexConfig(active_gross_cap=.04, active_sector_gross_cap=.015)
        w = constrain_overlay(scores, mask, self.groups, cfg)
        self.assertLess(float(w.sum(1).abs().max()), 1e-7)
        self.assertLessEqual(float(w.abs().sum(1).max()), cfg.active_gross_cap+1e-7)
        self.assertLessEqual(float(w.abs().max()), cfg.active_stock_cap+1e-7)
        self.assertLessEqual(float((w.abs() @ self.groups.T).max()), cfg.active_sector_gross_cap+1e-7)
        self.assertEqual(float(w[~mask].abs().sum()), 0.)
        (w * torch.arange(8)).sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad.abs().sum()), 0.)
        torch.testing.assert_close(physical_weights(w).sum(1), torch.ones(4))

    def test_anchor_lag_no_backfill_no_subset_renormalization(self):
        h = pd.DataFrame({'as_of_date': ['2018-01-31']*2+['2018-02-28']*2,
                          'ticker': ['A', 'B']*2, 'weight': [.1, .9, .4, .6]})
        dates = pd.to_datetime(['2018-01-30', '2018-02-06', '2018-02-07', '2018-03-01', '2018-06-01'])
        b, used = historical_anchor(h, dates, ['A'], self.cfg)
        np.testing.assert_allclose(b[:, 0], [0, 0, .1, .1, 0])
        self.assertTrue(pd.isna(used.iloc[0])); self.assertTrue(pd.isna(used.iloc[-1]))
        changed = h.copy(); changed.loc[2:, 'weight'] = [.8, .2]
        np.testing.assert_array_equal(b[:4], historical_anchor(changed, dates, ['A'], self.cfg)[0][:4])

    def test_download_rejects_wrong_date_and_normalizes_equity_values(self):
        def payload(date):
            data = dict(asOfDate=date, ticker=[f'T{i}' for i in range(500)],
                assetClass=['Equity']*500, unitPrice=[2.]*500, unitsHeld=[10.]*500,
                currencyCode=['USD']*500, cusip=[str(i) for i in range(500)])
            return {'componentsByNameMap': {'holdings': {'containersByNameMap': {'all': {
                'dataPointsByNameMap': {k: {'value': v} for k, v in data.items()}}}}}}
        with self.assertRaisesRegex(ValueError, 'Wrong holdings date'):
            parse_holdings(payload('20261218'), '2018-01-31')
        h = parse_holdings(payload('20180131'), '2018-01-31')
        self.assertAlmostEqual(h.weight.sum(), 1.)
        np.testing.assert_allclose(h.weight, .002)

    def test_core_and_overlay_ledger_matches_numpy(self):
        overlay = torch.tensor([[.01, -.01], [.02, -.02], [0., 0.]], dtype=torch.float64)
        weights = physical_weights(overlay)
        r = torch.tensor([[.01, .02, -.01], [-.02, -.04, .01], [.03, .01, .01]], dtype=torch.float64)
        rf = torch.full((3,), .0001, dtype=torch.float64)
        path = portfolio_path(weights, r, rf, self.exp)
        previous = pd.Series(dtype=float)
        for i in range(3):
            ledger, previous = settle_portfolio(previous, pd.Series(weights[i].numpy()),
                pd.Series(r[i].numpy()), float(rf[i]), self.exp)
            self.assertAlmostEqual(float(path['return'][i]), ledger['return_'])
            self.assertAlmostEqual(float(path['borrow_cost'][i]), ledger['borrow_cost'])
        self.assertAlmostEqual(float(path['transaction_cost'][0]), 1.02*.001)

    def fit_data(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(45, 8, 4)).astype('float32')
        r = rng.normal(0, .01, size=(45, 9)).astype('float32')
        return x, np.ones((45, 8), dtype=bool), r, np.full(45, .0001, dtype='float32'), np.arange(3, 27), np.arange(28, 33)

    def test_future_data_do_not_change_training(self):
        x, valid, r, rf, train, val = self.fit_data()
        first, _ = fit_index_model(x, valid, r, rf, train, val, self.groups, self.exp, self.cfg)
        x[34:] = 1000; r[34:] = -1000; rf[34:] = 1000
        second, _ = fit_index_model(x, valid, r, rf, train, val, self.groups, self.exp, self.cfg)
        for k, v in first.state_dict().items():
            torch.testing.assert_close(v, second.state_dict()[k], atol=0, rtol=0)

    def test_index_fallback_when_overlay_does_not_improve_validation(self):
        x, valid, r, rf, train, val = self.fit_data()
        from direct_portfolio import net_sharpe
        def score(net, rate, vol_floor=0):
            return net_sharpe(net, rate, vol_floor) if vol_floor else net.mean()*0
        with patch('index_portfolio.net_sharpe', side_effect=score):
            model, log = fit_index_model(x, valid, r, rf, train, val, self.groups, self.exp, self.cfg)
        self.assertTrue(log['selected_index_only'])
        self.assertEqual(float(model(torch.from_numpy(x), torch.from_numpy(valid), [34], self.groups).abs().sum()), 0.)

    def test_synthetic_walkforward_exports(self):
        rng = np.random.default_rng(4)
        dates = pd.date_range('2017-01-06', periods=100, freq='W-FRI')
        returns = pd.DataFrame(rng.normal(0, .01, (100, 8)), index=dates, columns=self.stocks)
        features = {'f': returns.copy()}
        factors = pd.DataFrame({'RF': .0001}, index=dates)
        holdings = pd.DataFrame([{'as_of_date': d, 'ticker': s, 'weight': 1/8}
                                for d in dates[::4] for s in self.stocks])
        ivv = pd.Series(rng.normal(.001, .01, 100), index=dates)
        with tempfile.TemporaryDirectory() as folder:
            result, base = run_index_backtest(features, returns, factors, self.sectors, holdings, ivv,
                self.exp, self.cfg, folder, start=str(dates[80].date()), max_periods=5)
            self.assertEqual(len(result), 5)
            np.testing.assert_allclose(result.net_exposure, 1, atol=1e-7)
            self.assertTrue(result.index.equals(base.index))
            self.assertEqual(len(list((Path(folder)/'checkpoints').glob('*.pt'))), 2)
            adjustments = pd.read_csv(Path(folder)/'stock_adjustments.csv')
            np.testing.assert_allclose(adjustments.estimated_total_stock_exposure,
                                      adjustments.historical_index_weight+adjustments.overlay_weight)


if __name__ == '__main__':
    unittest.main()
