import unittest
from dataclasses import replace
import numpy as np
import pandas as pd
from transformer_alpha import ExperimentConfig, optimize_weights, selective_candidates, settle_portfolio


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.assets = list('ABCDEFGHIJ')
        self.sectors = {a: str(i // 5) for i, a in enumerate(self.assets)}
        self.cov = pd.DataFrame(np.eye(10)*.001, index=self.assets, columns=self.assets)
        self.cfg = ExperimentConfig(portfolio_mode='selective_ls', max_weight=.2,
                                    sector_cap=.4, tail_fraction=.2, net_exposure_cap=.25)

    def test_weak_signals_go_to_cash_and_close_existing_positions(self):
        mu = pd.Series(.001, index=self.assets)
        previous = pd.Series({'A': .1, 'J': -.1})
        w = optimize_weights(mu, self.cov, self.sectors, self.cfg, previous)
        self.assertEqual(w.abs().sum(), 0.)
        ledger, _ = settle_portfolio(previous, w, mu*0, .0002, self.cfg)
        self.assertAlmostEqual(ledger['turnover'], .2)
        self.assertAlmostEqual(ledger['transaction_cost'], .0002)
        self.assertEqual(ledger['borrow_cost'], 0.)
        self.assertAlmostEqual(ledger['return_'], 0.)

    def test_tails_alpha_gate_and_exposure_caps(self):
        mu = pd.Series(np.linspace(-.01,.01,10), index=self.assets)
        candidates = selective_candidates(mu, self.cfg)
        self.assertEqual(set(candidates[candidates!=0].index),set('ABIJ'))
        w = optimize_weights(mu, self.cov, self.sectors, self.cfg)
        self.assertTrue((w[candidates==0]==0).all())
        self.assertLessEqual(w.abs().sum(),1+1e-7)
        self.assertLessEqual(abs(w.sum()),.25+1e-7)
        self.assertLessEqual(w.abs().max(),.2+1e-7)
        self.assertTrue((w.loc[['A','B']]<=0).all())
        self.assertTrue((w.loc[['I','J']]>=0).all())
        for names in [list('ABCDE'),list('FGHIJ')]:
            self.assertLessEqual(w.loc[names].abs().sum(),.4+1e-7)

    def test_positive_signals_do_not_require_shorts_or_full_investment(self):
        mu = pd.Series(np.linspace(.003,.01,10), index=self.assets)
        w = optimize_weights(mu, self.cov, self.sectors, self.cfg)
        self.assertTrue((w>=0).all())
        self.assertAlmostEqual(w.sum(),.25,places=6)
        self.assertLess(w.abs().sum(),1.)

    def test_transaction_cost_penalty_can_prevent_an_entry(self):
        mu = pd.Series(0., index=self.assets); mu['J']=.003
        cfg = replace(self.cfg, cost_bps=40.)
        w = optimize_weights(mu, self.cov, self.sectors, cfg)
        self.assertLess(w.abs().sum(),1e-7)
        no_cost = optimize_weights(mu, self.cov, self.sectors, replace(cfg,cost_bps=0.))
        self.assertGreater(no_cost['J'],.1)

    def test_existing_eligible_position_can_be_retained_to_avoid_cost(self):
        mu = pd.Series(0., index=self.assets);mu['J']=.003
        cfg=replace(self.cfg,cost_bps=40.)
        previous=pd.Series({'J':.1})
        w=optimize_weights(mu,self.cov,self.sectors,cfg,previous)
        self.assertAlmostEqual(w['J'],.1,places=6)

    def test_short_gate_covers_borrow_and_invalid_settings_rejected(self):
        mu=pd.Series(0.,index=self.assets);mu['A']=-.0021
        self.assertEqual(selective_candidates(mu,self.cfg)['A'],0.)
        self.assertEqual(selective_candidates(mu,replace(self.cfg,short_borrow_bps_annual=0))['A'],-1.)
        for kw in [dict(alpha_cutoff_bps=-1),dict(tail_fraction=.6),dict(net_exposure_cap=-.1)]:
            with self.assertRaises(ValueError):ExperimentConfig(**kw)


if __name__=='__main__': unittest.main()
