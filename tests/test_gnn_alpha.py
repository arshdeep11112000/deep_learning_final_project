import io
import unittest
from unittest import mock
import warnings

import numpy as np
import pandas as pd
import torch

from transformer_alpha import ExperimentConfig, StockSetModel, fit_network, run_comparison, split_dates
import gnn_alpha
from gnn_alpha import (GRAPH_ARCHITECTURES, GraphAttentionModel, GraphConvolutionModel,
                       add_ensembles, backtest_forecasts, build_adjacency, correlation_adjacency,
                       fit_snapshot_model, forecast_correlation, forecast_dispersion, graph_forecasts,
                       random_adjacency, sector_adjacency)


def chain(n):
    adjacency = np.zeros((n, n), dtype=bool)
    for i in range(n - 1):
        adjacency[i, i + 1] = adjacency[i + 1, i] = True
    return adjacency


def synthetic_market(weeks=80, seed=42, assets='ABCDEFGH'):
    rng = np.random.default_rng(seed)
    dates = pd.date_range('2010-01-01', periods=weeks, freq='W-FRI')
    assets = list(assets)
    returns = pd.DataFrame(rng.normal(0, .01, (weeks, 8)), index=dates, columns=assets)
    features = {'momentum': returns.shift(1), 'vol': returns.rolling(3).std().shift(1)}
    factors = pd.DataFrame({'Mkt-RF': .001, 'RF': .0001}, index=dates)
    sectors = {a: str(i // 4) for i, a in enumerate(sorted(assets))}
    config = ExperimentConfig(lookback=30, min_train_weeks=15, validation_weeks=5,
                              epochs=2, refit_every=2, max_weight=.2, sector_cap=.5)
    return dates, returns, features, returns.shift(-1), factors, sectors, config


class GraphConstructionTests(unittest.TestCase):
    def test_sector_graph_ignores_unknown_and_self(self):
        adjacency = sector_adjacency(list('ABCDE'), {'A': 'x', 'B': 'x', 'C': 'y', 'D': 'Unknown'})
        expected = np.zeros((5, 5), dtype=bool)
        expected[0, 1] = expected[1, 0] = True  # D is labelled Unknown and E is unlabelled.
        np.testing.assert_array_equal(adjacency, expected)

    def test_correlation_graph_finds_planted_pairs_with_missing_data(self):
        rng = np.random.default_rng(3)
        common = rng.normal(size=(120, 3))
        values = np.repeat(common, 2, axis=1) + .3 * rng.normal(size=(120, 6))
        values[:10, 0] = np.nan  # Pairwise-complete correlations tolerate a late listing.
        adjacency = correlation_adjacency(values, k=1, min_obs=52)
        np.testing.assert_array_equal(adjacency, adjacency.T)
        self.assertFalse(adjacency.diagonal().any())
        for a, b in [(0, 1), (2, 3), (4, 5)]:
            self.assertTrue(adjacency[a, b])
        self.assertEqual(int(adjacency.sum()), 6)

    def test_correlation_graph_needs_enough_joint_history_and_positive_sign(self):
        rng = np.random.default_rng(4)
        base = rng.normal(size=120)
        values = np.column_stack([base, base + .1 * rng.normal(size=120), -base])
        values[60:, 1] = np.nan  # Only 60 joint weeks with the short-history stock.
        self.assertFalse(correlation_adjacency(values, k=2, min_obs=100).any())
        adjacency = correlation_adjacency(values, k=2, min_obs=52)
        self.assertTrue(adjacency[0, 1])
        self.assertFalse(adjacency[0, 2] or adjacency[1, 2])  # Negative correlation is not a peer.

    def test_correlation_graph_matches_pandas_pairwise_correlations(self):
        rng = np.random.default_rng(6)
        for trial in range(20):
            values = rng.normal(size=(90, 7)) + rng.normal(size=(90, 1))
            values[rng.random(values.shape) < .15] = np.nan
            reference = pd.DataFrame(values).corr(min_periods=40).to_numpy(copy=True)
            np.fill_diagonal(reference, np.nan)
            reference = np.where(np.isfinite(reference), reference, -np.inf)
            expected = np.zeros((7, 7), dtype=bool)
            for i in range(7):
                for j in np.argsort(-reference[i], kind='stable')[:2]:
                    expected[i, j] = reference[i, j] > 0
            np.testing.assert_array_equal(correlation_adjacency(values, k=2, min_obs=40),
                                          expected | expected.T, err_msg=f'trial {trial}')

    def test_constant_series_gets_no_correlation_edges(self):
        rng = np.random.default_rng(7)
        values = rng.normal(size=(80, 4))
        values[:, 1] = 3.
        adjacency = correlation_adjacency(values, k=3, min_obs=20)
        self.assertFalse(adjacency[1].any() or adjacency[:, 1].any())

    def test_random_control_matches_the_real_graph_edge_count(self):
        rng = np.random.default_rng(8)
        columns, sectors = list('ABCDEFGH'), {a: str(i // 4) for i, a in enumerate('ABCDEFGH')}
        residuals = rng.normal(size=(80, 8))
        real = build_adjacency(('sector', 'correlation'), columns, sectors, residuals, k=1)
        control = build_adjacency(('random',), columns, sectors, residuals, k=1,
                                  rng=np.random.default_rng(1))
        self.assertEqual(control.sum(), real.sum())
        np.testing.assert_array_equal(control, control.T)
        self.assertFalse(control.diagonal().any())
        self.assertFalse(np.array_equal(control, real))
        with self.assertRaises(ValueError):
            build_adjacency(('random',), columns, sectors, residuals)
        self.assertEqual(int(random_adjacency(4, 99, np.random.default_rng(0)).sum()), 12)

    def test_walk_forward_graphs_are_built_from_training_rows_only(self):
        dates, returns, features, target, factors, sectors, config = synthetic_market()
        seen = []
        original = gnn_alpha.build_adjacency
        def spy(edge_sets, columns, sectors, residuals, *args, **kwargs):
            seen.append(np.array(residuals))
            return original(edge_sets, columns, sectors, residuals, *args, **kwargs)
        with mock.patch.object(gnn_alpha, 'build_adjacency', spy):
            graph_forecasts(features, target, returns, sectors, config, start=str(dates[60].date()),
                            max_periods=1, k=2, min_obs=10,
                            architectures={'GAT corr': GRAPH_ARCHITECTURES['GAT corr']})
        train, val = split_dates(60, config)
        self.assertEqual(len(seen), 1)
        np.testing.assert_allclose(seen[0], 100 * target.iloc[train].to_numpy(), rtol=1e-5)
        self.assertLess(train[-1] + 1, val[0])  # Last graph label realises before validation starts.


class GraphModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.config = ExperimentConfig(dropout=0.)

    def models(self, adjacency, n_features=4):
        return {'gat': GraphAttentionModel(n_features, self.config, adjacency).eval(),
                'gcn': GraphConvolutionModel(n_features, self.config, adjacency).eval()}

    def test_relabelling_stocks_with_the_graph_permutes_predictions(self):
        adjacency = chain(6)
        adjacency[0, 4] = adjacency[4, 0] = True
        x = torch.randn(2, 6, 4)
        valid = torch.tensor([[True] * 6, [True, True, False, True, True, False]])
        perm = torch.tensor([3, 0, 5, 1, 4, 2])
        for name, model in self.models(adjacency).items():
            with self.subTest(model=name), torch.no_grad():
                original = model(x, valid)
                relabelled = type(model)(4, self.config, adjacency[perm][:, perm]).eval()
                relabelled.load_state_dict({k: v for k, v in model.state_dict().items()
                                            if k not in ('adjacency', 'self_loops', 'graph')}, strict=False)
                torch.testing.assert_close(relabelled(x[:, perm], valid[:, perm]), original[:, perm],
                                           atol=1e-5, rtol=1e-4)

    def test_stocks_without_features_send_no_messages(self):
        adjacency = chain(5)
        x = torch.randn(1, 5, 4)
        valid = torch.tensor([[True, True, False, True, True]])
        for name, model in self.models(adjacency).items():
            with self.subTest(model=name), torch.no_grad():
                original = model(x, valid)
                self.assertTrue(torch.isfinite(original).all())
                self.assertEqual(float(original[0, 2]), 0.)
                changed = x.clone()
                changed[0, 2] = 1e4
                torch.testing.assert_close(model(changed, valid), original)

    def test_any_missing_pattern_is_finite_and_inference_matches_training_mode(self):
        # Includes a stock without features whose neighbours all lack features (positions 1-3),
        # an isolated stock without features, and a date on which only one stock has features.
        adjacency = chain(6)
        isolated = np.zeros((6, 6), dtype=bool)
        isolated[0, 1] = isolated[1, 0] = True
        x = torch.randn(3, 6, 4)
        valid = torch.tensor([[True, False, False, False, True, True],
                              [True, True, False, True, True, False],
                              [False, False, True, False, False, False]])
        for graph in (adjacency, isolated):
            for name, model in self.models(graph).items():
                with self.subTest(model=name, edges=int(graph.sum())):
                    with torch.no_grad():
                        inference = model(x, valid)
                    self.assertTrue(torch.isfinite(inference).all())
                    self.assertEqual(float(inference[~valid].abs().sum()), 0.)
                    model.train()  # Dropout is zero in this fixture, so both paths must agree.
                    torch.testing.assert_close(model(x, valid), inference, atol=1e-5, rtol=1e-4)

    def test_graph_convolution_matches_a_hand_computation(self):
        torch.manual_seed(3)
        config = ExperimentConfig(dropout=0., layers=1)
        model = GraphConvolutionModel(4, config, chain(3)).eval()
        x = torch.randn(1, 3, 4)
        valid = torch.tensor([[True, True, False]])
        graph = torch.tensor([[1., 1., 0.], [1., 1., 0.], [0., 0., 0.]])  # Stock 2 has no features.
        scale = torch.tensor([2., 2., 1.]).rsqrt()
        normalized = scale[:, None] * graph * scale[None, :]
        with torch.no_grad():
            hidden = torch.nn.functional.gelu(normalized @ model.layers[0](model.embedding(x[0])))
            expected = model.head(hidden).squeeze(-1)
            torch.testing.assert_close(model(x, valid)[0, :2], expected[:2], atol=1e-6, rtol=1e-5)

    def test_receptive_field_is_the_two_hop_neighbourhood(self):
        # Chain 0-1-2-3-4-5: two layers let stock 0 see stocks 1 and 2, nothing further.
        for name, model in self.models(chain(6)).items():
            with self.subTest(model=name):
                x = torch.randn(1, 6, 4, requires_grad=True)
                model(x, torch.ones(1, 6, dtype=torch.bool))[0, 0].backward()
                gradient = x.grad[0].abs().sum(1)
                self.assertTrue((gradient[:3] > 1e-9).all())
                self.assertEqual(float(gradient[3:].sum()), 0.)

    def test_empty_graph_is_a_per_stock_model(self):
        for name, model in self.models(np.zeros((5, 5), dtype=bool)).items():
            with self.subTest(model=name):
                x = torch.randn(1, 5, 4, requires_grad=True)
                model(x, torch.ones(1, 5, dtype=torch.bool))[0, 0].backward()
                self.assertEqual(float(x.grad[0, 1:].abs().sum()), 0.)

    def test_complete_graph_attention_equals_the_cross_sectional_transformer(self):
        torch.manual_seed(5)
        reference = StockSetModel(4, self.config).eval()
        graph = GraphAttentionModel(4, self.config, np.ones((6, 6), dtype=bool)).eval()
        graph.load_state_dict(reference.state_dict(), strict=False)
        x = torch.randn(3, 6, 4)
        valid = torch.tensor([[True] * 6, [True, False, True, True, True, False], [True] * 6])
        with torch.no_grad():
            torch.testing.assert_close(graph(x, valid)[valid], reference(x, valid)[valid],
                                       atol=1e-5, rtol=1e-4)


class TrainingAndEvaluationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_training_protocol_matches_fit_network_exactly(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(40, 6, 3)).astype('float32')
        y = rng.normal(size=(40, 6)).astype('float32')
        valid = np.ones((40, 6), dtype=bool)
        valid[5, 2] = False
        config = ExperimentConfig(lookback=30, history_weeks=3, min_train_weeks=8,
                                  validation_weeks=5, epochs=4, patience=2)
        train, val = split_dates(38, config)
        reference, reference_log = fit_network(x, y, valid, train, val, config,
                                               architecture='cross_sectional')
        ours, log = fit_snapshot_model(lambda: StockSetModel(3, config), x, y, valid, train, val, config)
        self.assertEqual(log, reference_log)
        for a, b in zip(reference.parameters(), ours.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_graph_fit_ignores_everything_after_the_purged_window(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(40, 6, 3)).astype('float32')
        y = rng.normal(size=(40, 6)).astype('float32')
        valid = np.ones((40, 6), dtype=bool)
        config = ExperimentConfig(lookback=30, history_weeks=3, min_train_weeks=8,
                                  validation_weeks=5, epochs=2)
        train, val = split_dates(38, config)
        adjacency = chain(6)
        factory = lambda: GraphAttentionModel(3, config, adjacency)
        first, _ = fit_snapshot_model(factory, x, y, valid, train, val, config)
        x[37:], y[37:] = 10000, -10000
        second, _ = fit_snapshot_model(factory, x, y, valid, train, val, config)
        for a, b in zip(first.parameters(), second.parameters()):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_forecasts_do_not_depend_on_future_rows(self):
        dates, returns, features, target, factors, sectors, config = synthetic_market()
        arguments = dict(config=config, start=str(dates[60].date()), max_periods=3, k=2, min_obs=10)
        first, _, _ = graph_forecasts(features, target, returns, sectors, **arguments)
        returns = returns.copy()
        # The last decision (row 62) acts on data through row 61, so row 62 onward is unseen.
        returns.iloc[62:] = 0.5
        features = {'momentum': returns.shift(1), 'vol': returns.rolling(3).std().shift(1)}
        second, _, _ = graph_forecasts(features, returns.shift(-1), returns, sectors, **arguments)
        np.testing.assert_array_equal(first['predicted_alpha'].to_numpy(),
                                      second['predicted_alpha'].to_numpy())

    def test_backtest_reproduces_run_comparison_and_covers_the_same_stocks(self):
        dates, returns, features, target, factors, sectors, config = synthetic_market()
        start = str(dates[60].date())
        reference, _, reference_forecasts = run_comparison(
            features, target, returns, factors, sectors, config, start=start, max_periods=4)
        rebuilt = backtest_forecasts(reference_forecasts, target, returns, factors, sectors, config)
        self.assertEqual(set(rebuilt), set(reference))
        for name, frame in reference.items():
            # The rebuilt ledger carries every return and cost column; the per-sector
            # diagnostics that only ``run_comparison`` records are not recomputed.
            shared = [c for c in frame.columns if c in rebuilt[name]]
            self.assertTrue({'return', 'turnover', 'cost', 'equity'} <= set(shared))
            pd.testing.assert_frame_equal(rebuilt[name][shared], frame[shared],
                                          check_exact=False, rtol=1e-10, atol=1e-12)
        graph, log, graphs = graph_forecasts(features, target, returns, sectors, config,
                                             start=start, max_periods=4, k=2, min_obs=10)
        self.assertEqual(set(graph['model']), set(GRAPH_ARCHITECTURES))
        self.assertEqual(len(log), 2 * len(GRAPH_ARCHITECTURES))
        self.assertEqual(len(graphs), 2 * len(GRAPH_ARCHITECTURES))
        key = ['decision_date', 'ticker']
        expected = reference_forecasts.loc[reference_forecasts['model'] == 'Transformer', key + ['realized_alpha']]
        for name, frame in graph.groupby('model'):
            pd.testing.assert_frame_equal(frame[key + ['realized_alpha']].reset_index(drop=True),
                                          expected.reset_index(drop=True))
        combined = add_ensembles(pd.concat([reference_forecasts, graph], ignore_index=True))
        results = backtest_forecasts(combined, target, returns, factors, sectors, config)
        for name, frame in results.items():
            self.assertTrue(frame.index.equals(dates[61:65]))
            self.assertTrue(np.isfinite(frame['return']).all())
        correlation = forecast_correlation(combined)
        self.assertTrue(np.allclose(np.diag(correlation), 1.))
        self.assertTrue((forecast_dispersion(combined) > 0).all())
        # Forecast tables are exchanged as CSV files; a round trip must not change the portfolios.
        from scripts.run_gnn import read_forecasts
        reloaded = read_forecasts(io.StringIO(combined.to_csv(index=False)))
        np.testing.assert_array_equal(reloaded.predicted_alpha, combined.predicted_alpha)
        again = backtest_forecasts(reloaded, target, returns, factors, sectors, config)
        for name, frame in results.items():
            np.testing.assert_allclose(again[name]['return'], frame['return'], rtol=0, atol=1e-12)

    def test_ticker_order_does_not_matter(self):
        dates, returns, features, target, factors, sectors, config = synthetic_market(assets='HGFEDCBA')
        start = str(dates[60].date())
        _, _, base = run_comparison(features, target, returns, factors, sectors, config,
                                    start=start, max_periods=2)
        graph, _, _ = graph_forecasts(features, target, returns, sectors, config, start=start,
                                      max_periods=2, k=2, min_obs=10)
        combined = add_ensembles(pd.concat([base, graph], ignore_index=True))
        results = backtest_forecasts(combined, target, returns, factors, sectors, config)
        self.assertTrue(all(np.isfinite(frame['return']).all() for frame in results.values()))
        first = combined.loc[combined['model'] == 'Transformer ensemble'].head(8)
        self.assertEqual(first['ticker'].tolist(), list('HGFEDCBA'))

    def test_ensemble_is_the_member_mean_and_rejects_mismatched_coverage(self):
        frame = pd.DataFrame({
            'decision_date': pd.Timestamp('2020-01-03'), 'ticker': ['A', 'B'] * 2,
            'model': ['m1', 'm1', 'm2', 'm2'], 'predicted_alpha': [.01, .03, .03, -.01],
            'realized_alpha': [.5, .6, .5, .6]})
        combined = add_ensembles(frame, {'avg': ('m1', 'm2')})
        average = combined.loc[combined['model'] == 'avg'].set_index('ticker')
        self.assertAlmostEqual(average.loc['A', 'predicted_alpha'], .02)
        self.assertAlmostEqual(average.loc['B', 'predicted_alpha'], .01)
        self.assertEqual(average['realized_alpha'].tolist(), [.5, .6])
        with self.assertRaises(ValueError):
            add_ensembles(frame.iloc[:3], {'avg': ('m1', 'm2')})
        with self.assertRaises(KeyError):
            add_ensembles(frame, {'avg': ('m1', 'm3')})

    def test_standardized_ensemble_gives_members_equal_influence(self):
        rng = np.random.default_rng(9)
        tickers = list('ABCDEF')
        rows = [{'decision_date': pd.Timestamp('2020-01-03'), 'ticker': t, 'model': m,
                 'predicted_alpha': v, 'realized_alpha': 0.}
                for m, scale in (('quiet', .001), ('loud', .05))
                for t, v in zip(tickers, scale * rng.normal(size=6))]
        frame = pd.DataFrame(rows)
        members = {'plain': ('quiet', 'loud'), 'fair': ('quiet', 'loud')}
        combined = add_ensembles(frame, members, standardized=('fair',)).pivot(
            index='ticker', columns='model', values='predicted_alpha')
        zscore = lambda column: (column - column.mean()) / column.std(ddof=0)
        expected = (zscore(combined['quiet']) + zscore(combined['loud'])) / 2
        expected *= (combined['quiet'].std(ddof=0) + combined['loud'].std(ddof=0)) / 2
        pd.testing.assert_series_equal(combined['fair'], expected, check_names=False)
        # The plain average is dominated by the loud member; the standardized one is not.
        self.assertGreater(combined['plain'].corr(combined['loud']), .99)
        self.assertAlmostEqual(combined['fair'].corr(combined['quiet']),
                               combined['fair'].corr(combined['loud']))

    def test_covariance_hook_changes_the_portfolio_not_the_forecasts(self):
        dates, returns, features, target, factors, sectors, config = synthetic_market()
        forecasts, _, _ = graph_forecasts(features, target, returns, sectors, config,
                                          start=str(dates[60].date()), max_periods=3, k=2, min_obs=10,
                                          architectures={'GAT sector': GRAPH_ARCHITECTURES['GAT sector']})
        seen = []
        def diagonal(history):
            seen.append(history.index.max())
            return pd.DataFrame(np.diag(history.var().to_numpy()), index=history.columns,
                                columns=history.columns)
        default = backtest_forecasts(forecasts, target, returns, factors, sectors, config)
        custom = backtest_forecasts(forecasts, target, returns, factors, sectors, config, covariance_fn=diagonal)
        decisions = default['GAT sector']['decision_date']
        self.assertTrue(all(last < decision for last, decision in zip(seen, decisions)))
        pd.testing.assert_series_equal(default['GAT sector']['rank_ic'], custom['GAT sector']['rank_ic'])
        self.assertFalse(np.allclose(default['GAT sector']['return'], custom['GAT sector']['return']))


if __name__ == '__main__':
    warnings.simplefilter('default')
    unittest.main()
