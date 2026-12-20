import unittest
import numpy as np
import torch
from transformer_alpha import (ExperimentConfig, TemporalStockModel, history_batch,
                               history_eligibility, fit_network, predict_batch)


class TemporalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.config = ExperimentConfig(history_weeks=3, dropout=0., epochs=2,
                                       min_train_weeks=5, batch_size=4)

    def test_histories_are_past_only_and_in_time_order(self):
        x = torch.arange(12, dtype=torch.float32).reshape(12, 1, 1)
        gathered = history_batch(x, [5, 8], 3)
        torch.testing.assert_close(gathered[:, 0, :, 0], torch.tensor([[3., 4., 5.], [6., 7., 8.]]))
        x[9:] = 10000
        torch.testing.assert_close(history_batch(x, [5, 8], 3), gathered)
        with self.assertRaises(ValueError):
            history_batch(x, [1], 3)

    def test_shared_eligibility_requires_a_complete_history(self):
        valid = np.ones((8, 2), dtype=bool)
        valid[3, 0] = False
        result = history_eligibility(valid, 3)
        np.testing.assert_array_equal(result[:, 0], [False, False, True, False, False, False, True, True])
        np.testing.assert_array_equal(result[:, 1], [False, False, True, True, True, True, True, True])

    def test_stock_order_and_missing_history_mask(self):
        x = torch.randn(2, 5, 3, 4)
        valid = torch.tensor([[True, True, True, True, False], [True, True, True, False, False]])
        perm = torch.tensor([4, 1, 3, 0, 2])
        for hybrid in [False, True]:
            with self.subTest(hybrid=hybrid):
                model = TemporalStockModel(4, self.config, hybrid=hybrid).eval()
                with torch.no_grad():
                    original = model(x, valid)
                    torch.testing.assert_close(model(x[:, perm], valid[:, perm]), original[:, perm], atol=1e-6, rtol=1e-5)
                    changed = x.clone()
                    changed[~valid] = float('nan')
                    torch.testing.assert_close(model(changed, valid), original)
                    changed = x.flip(2)
                    self.assertFalse(torch.allclose(model(changed, valid)[valid], original[valid]))

    def test_temporal_vs_hybrid_receptive_fields(self):
        for hybrid in [False, True]:
            with self.subTest(hybrid=hybrid):
                model = TemporalStockModel(4, self.config, hybrid=hybrid).eval()
                x = torch.randn(1, 3, 3, 4, requires_grad=True)
                model(x, torch.ones(1, 3, dtype=torch.bool))[0, 0].backward()
                self.assertGreater(x.grad[0, 0, 0].abs().sum().item(), 1e-9)
                other_stock_gradient = x.grad[0, 1:].abs().sum().item()
                if hybrid:
                    self.assertGreater(other_stock_gradient, 1e-9)
                else:
                    self.assertEqual(other_stock_gradient, 0.)

    def test_future_values_do_not_change_fit_or_prediction(self):
        rng = np.random.default_rng(8)
        original_x = rng.normal(size=(22, 5, 4)).astype('float32')
        original_y = rng.normal(size=(22, 5)).astype('float32')
        valid = np.ones((22, 5), dtype=bool)
        train, val = np.arange(3, 12), np.arange(13, 16)
        for architecture in ['temporal', 'hybrid']:
            with self.subTest(architecture=architecture):
                x, y = original_x.copy(), original_y.copy()
                model1, log = fit_network(x, y, valid, train, val, self.config,
                                          architecture=architecture)
                with torch.no_grad():
                    pred = predict_batch(model1, torch.from_numpy(x), torch.from_numpy(valid), [17]).clone()
                x[18:], y[16:] = 10000, -10000
                model2, _ = fit_network(x, y, valid, train, val, self.config,
                                        architecture=architecture)
                for a, b in zip(model1.parameters(), model2.parameters()):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                with torch.no_grad():
                    torch.testing.assert_close(pred, predict_batch(model2, torch.from_numpy(x),
                                                                  torch.from_numpy(valid), [17]))
                self.assertGreater(log['parameter_count'], 0)


if __name__ == '__main__':
    unittest.main()
