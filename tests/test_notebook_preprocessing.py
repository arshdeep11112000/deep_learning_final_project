import json
from pathlib import Path
from types import SimpleNamespace
from typing import Tuple
import unittest
import numpy as np
import pandas as pd

from signals import total_prices


class PreprocessingTests(unittest.TestCase):
    def test_spinoff_distribution_is_not_a_price_crash(self):
        dates = pd.to_datetime(['2020-04-02', '2020-04-03'])
        close = pd.DataFrame({'RTX': [86.01, 49.93]}, index=dates)
        paid = pd.DataFrame({'RTX': [0., 35.2]}, index=dates)
        returns = total_prices(close, paid).pct_change().iloc[1]
        self.assertAlmostEqual(returns['RTX'], (49.93 + 35.2) / 86.01 - 1)

    def test_vectorized_autocorrelation_matches_rolling_windows(self):
        rng = np.random.default_rng(42)
        returns = pd.DataFrame(rng.normal(size=(80, 3)))
        returns.iloc[30, 1] = np.nan
        expected = returns.rolling(12).apply(lambda x: x.autocorr(), raw=False)
        actual = returns.rolling(11).corr(returns.shift(1))
        np.testing.assert_allclose(actual, expected, atol=1e-12, equal_nan=True)

    def test_batched_regressions_match_original_with_missing_values(self):
        notebook = json.loads((Path(__file__).resolve().parents[1] /
                               'systematic_equity_strategy_alpha.ipynb').read_text())
        rng = np.random.default_rng(8)
        dates = pd.date_range('2010-01-01', periods=75, freq='W-FRI')
        returns = pd.DataFrame(rng.normal(0, .01, (75, 4)), index=dates, columns=list('ABCD'))
        returns.iloc[:20, 1] = np.nan
        returns.iloc[30:40, 2] = np.nan
        factors = pd.DataFrame(rng.normal(0, .01, (75, 6)), index=dates,
                               columns=['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF'])
        ns = dict(np=np, pd=pd, Tuple=Tuple, CONFIG=SimpleNamespace(ff_regression_window=52),
                  weekly_returns=returns, ff_weekly=factors)
        for i in [12, 13]:
            exec(''.join(notebook['cells'][i]['source']), ns)
        for i in [52, 60, 74]:
            for j, stock in enumerate(returns):
                alpha, beta = ns['estimate_ff5_alpha'](
                    returns[stock].iloc[i-52:i], factors.iloc[i-52:i])
                np.testing.assert_allclose(ns['coefficients'][i, j], np.r_[alpha, beta], atol=1e-12)


if __name__ == '__main__':
    unittest.main()
