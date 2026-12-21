import unittest
import numpy as np
import pandas as pd
import torch
from transformer_alpha import (ExperimentConfig, StockSetModel, split_dates, fit_network,
                               turnover, optimize_weights, paired_block_bootstrap, run_comparison)


class AlphaTests(unittest.TestCase):
    def test_stock_order_and_padding(self):
        torch.manual_seed(7)
        model = StockSetModel(3, ExperimentConfig(dropout=0.)).eval()
        x = torch.randn(1, 6, 3)
        mask = torch.tensor([[True, True, True, True, False, False]])
        perm = torch.tensor([2, 5, 0, 4, 3, 1])
        with torch.no_grad():
            original = model(x, mask)
            reordered = model(x[:, perm], mask[:, perm])
            torch.testing.assert_close(reordered, original[:, perm], atol=1e-6, rtol=1e-5)
            x[:, 4:] = 999
            torch.testing.assert_close(model(x, mask)[:, :4], original[:, :4])

    def test_training_is_independent_of_future(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(20, 6, 3)).astype('float32')
        y = rng.normal(size=(20, 6)).astype('float32')
        valid = np.ones((20, 6), dtype=bool)
        config = ExperimentConfig(lookback=15, history_weeks=3, min_train_weeks=6, validation_weeks=3, epochs=2)
        train, val = split_dates(18, config)
        self.assertLess(train[-1] + 1, val[0])
        self.assertLess(val[-1] + 1, 18)
        first, _ = fit_network(x, y, valid, train, val, config)
        x[17:], y[17:] = 10000, -10000
        second, _ = fit_network(x, y, valid, train, val, config)
        for a, b in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_turnover_includes_exits_and_initial_purchase(self):
        self.assertEqual(turnover(pd.Series({'A': 1.}), pd.Series({'B': 1.})), 2.)
        self.assertEqual(turnover(pd.Series(dtype=float), pd.Series({'B': 1.})), 1.)

    def test_optimizer_constraints_and_infeasibility(self):
        assets = list('ABCDEFGH')
        config = ExperimentConfig(max_weight=.2, sector_cap=.5)
        sectors = {a: str(i // 4) for i, a in enumerate(assets)}
        mu = pd.Series(np.linspace(-.01, .01, 8), index=assets)
        cov = pd.DataFrame(np.eye(8) * .002, index=assets, columns=assets)
        w = optimize_weights(mu, cov, sectors, config)
        self.assertAlmostEqual(w.sum(), 1.)
        self.assertLessEqual(w.max(), .2 + 1e-7)
        self.assertLessEqual(w.iloc[:4].sum(), .5 + 1e-7)
        with self.assertRaises(ValueError):
            optimize_weights(mu, cov, sectors, ExperimentConfig())

    def test_bootstrap_uses_paired_dates(self):
        baseline = pd.Series(np.arange(40) / 10000)
        result = paired_block_bootstrap(baseline + .001, baseline)
        self.assertAlmostEqual(result['ci_low'], .052)
        self.assertAlmostEqual(result['ci_high'], .052)

    def test_small_end_to_end_comparison(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range('2010-01-01', periods=80, freq='W-FRI')
        assets = list('ABCDEFGH')
        returns = pd.DataFrame(rng.normal(0, .01, (80, 8)), index=dates, columns=assets)
        features = {'momentum': returns.shift(1), 'vol': returns.rolling(3).std().shift(1)}
        target = returns.shift(-1)
        ff = pd.DataFrame({'Mkt-RF': .001, 'RF': .0001}, index=dates)
        config = ExperimentConfig(lookback=30, min_train_weeks=15, validation_weeks=5,
            epochs=2, refit_every=2, max_weight=.2, sector_cap=.5)
        sectors = {a: str(i // 4) for i, a in enumerate(assets)}
        results, logs, forecasts = run_comparison(features, target, returns, ff, sectors,
            config, start=str(dates[60].date()), max_periods=3)
        for name, frame in results.items():
            self.assertTrue(frame.index.equals(dates[61:64]))
            self.assertTrue(np.isfinite(frame['return']).all())
            if name != 'Market (Benchmark)':
                self.assertAlmostEqual(frame['turnover'].iloc[0], 1.)
                self.assertAlmostEqual(frame['cost'].iloc[0], .001)
        self.assertEqual(set(results), {'ML ensemble', 'Transformer', 'Temporal Transformer',
                                        'Hybrid Transformer', 'MLP ablation', 'Market (Benchmark)'})
        self.assertEqual(len(logs), 8)
        self.assertEqual(len(forecasts), 3 * 5 * 8)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
