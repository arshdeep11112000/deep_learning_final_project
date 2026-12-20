import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from scripts.seed_summary import summarize_seeds


class SeedSummaryTests(unittest.TestCase):
    def fixture(self, root):
        for seed, lift in [(42, 0.), (123, .04)]:
            p = root / f'seed_{seed}'
            p.mkdir()
            (p / 'config.json').write_text(json.dumps({'experiment': {'seed': seed, 'epochs': 60},
                                                       'smoke_test': False}))
            rows = []
            for i, (name, file) in enumerate([
                ('ML ensemble', 'ml'), ('Transformer', 'transformer'),
                ('Temporal Transformer', 'temporal'), ('Hybrid Transformer', 'hybrid'),
                ('MLP ablation', 'mlp'), ('Market (Benchmark)', 'market')]):
                rows.append({'Strategy': name, 'CAGR': .05 + lift + i * .01,
                             'Sharpe': .3 + lift + i * .1, 'Sortino': .4, 'Max Drawdown': -.2})
                pd.DataFrame({'date': ['2020-01-03', '2020-01-10'],
                              'rank_ic': [.01, .03]}).to_csv(p / f'{file}_weekly.csv', index=False)
            pd.DataFrame(rows).to_csv(p / 'performance_metrics.csv', index=False)

    def test_mean_sample_std_and_matched_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            summary = summarize_seeds(root, [42, 123])
            row = summary.loc[(summary.Strategy == 'Transformer') & (summary.metric == 'CAGR')].iloc[0]
            self.assertAlmostEqual(row['mean'], .08)
            self.assertAlmostEqual(row['std'], .04 / (2 ** .5))
            self.assertEqual(row['count'], 2)
            self.assertIn('Temporal Transformer', summary.Strategy.values)
            self.assertIn('Hybrid Transformer', summary.Strategy.values)
            differences = pd.read_csv(root / 'baseline_differences_by_seed.csv')
            self.assertTrue(((differences.loc[differences.model == 'Transformer', 'CAGR difference'] - .01).abs() < 1e-10).all())

    def test_rejects_mismatched_dates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            p = root / 'seed_123' / 'transformer_weekly.csv'
            frame = pd.read_csv(p)
            frame.loc[0, 'date'] = '2019-12-27'
            frame.to_csv(p, index=False)
            with self.assertRaisesRegex(ValueError, 'identical evaluation dates'):
                summarize_seeds(root, [42, 123])

    def test_rejects_wrong_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.fixture(root)
            p = root / 'seed_123' / 'config.json'
            config = json.loads(p.read_text())
            config['experiment']['seed'] = 42
            p.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'Seed mismatch'):
                summarize_seeds(root, [42, 123])


if __name__ == '__main__':
    unittest.main()
