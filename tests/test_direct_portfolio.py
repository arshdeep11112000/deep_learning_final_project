import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from transformer_alpha import ExperimentConfig, settle_portfolio
from direct_portfolio import (DirectConfig, DirectPortfolioModel, constrain_weights,
    direct_eligibility, fit_direct_model, net_sharpe, portfolio_path,
    run_direct_backtest, sector_membership)


class DirectTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = ExperimentConfig(portfolio_mode='selective_ls', history_weeks=3,
            lookback=35, validation_weeks=5, min_train_weeks=20, d_model=8,
            heads=2, layers=1, max_weight=.2, sector_cap=.5, batch_size=8)
        self.direct = DirectConfig(epochs=2, cash_fallback=False)
        self.stocks = list('ABCDEFGH')
        self.sectors = {s: str(i//4) for i,s in enumerate(self.stocks)}
        self.groups = sector_membership(self.stocks, self.sectors)

    def test_constraints_permutation_and_gradients(self):
        torch.manual_seed(13)
        scores = torch.randn(3,8,requires_grad=True)
        valid = torch.ones(3,8,dtype=torch.bool);valid[0,0]=False
        w = constrain_weights(scores,valid,self.groups,self.cfg)
        self.assertEqual(float(w[0,0]),0.)
        self.assertTrue((w.abs().max() <= .2+1e-7).item())
        self.assertTrue((w.abs().sum(1) <= 1+1e-7).all())
        self.assertTrue((w.sum(1).abs() <= .25+1e-7).all())
        self.assertTrue(((w.abs() @ self.groups.T) <= .5+1e-7).all())
        perm=torch.tensor([3,0,7,2,6,1,4,5])
        torch.testing.assert_close(constrain_weights(scores[:,perm],valid[:,perm],
            self.groups[:,perm],self.cfg),w[:,perm])
        (w * torch.arange(8)).sum().backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(scores.grad.abs().sum().item(),0.)

    def test_differentiable_ledger_matches_numpy_and_costs_have_gradients(self):
        w=torch.tensor([[.1,-.1],[.05,-.15],[0.,0.]],dtype=torch.float64,requires_grad=True)
        r=torch.tensor([[.1,-.03],[-.05,.08],[.01,.02]],dtype=torch.float64)
        rf=torch.tensor([.001,.002,.003],dtype=torch.float64)
        actual=portfolio_path(w,r,rf,self.cfg)
        prev=pd.Series(dtype=float)
        expected=[]
        for i in range(3):
            ledger,prev=settle_portfolio(prev,pd.Series(w[i].detach().numpy()),
                                        pd.Series(r[i].numpy()),float(rf[i]),self.cfg)
            expected.append(ledger)
        for column, key in [('return','return_'),('turnover','turnover'),
                             ('transaction_cost','transaction_cost'),('borrow_cost','borrow_cost')]:
            np.testing.assert_allclose(actual[column].detach(),[e[key] for e in expected],atol=1e-12)
        loss=-net_sharpe(actual['return'],rf,.001)
        loss.backward()
        self.assertTrue(torch.isfinite(w.grad).all())
        self.assertGreater(w.grad.abs().sum().item(),0.)

    def test_sharpe_objective_and_report_metric_agree(self):
        r=torch.tensor([.01,-.003,.005,.007],dtype=torch.float64)
        rf=torch.tensor([.0001,.0002,.0003,.0004],dtype=torch.float64)
        expected=float((r-rf).mean()/(r-rf).std(unbiased=True)*np.sqrt(52))
        self.assertAlmostEqual(float(net_sharpe(r,rf)),expected)
        self.assertEqual(float(net_sharpe(rf,rf)),0.)
        self.assertTrue(torch.isfinite(net_sharpe(rf,rf,.001)))
        n=json.loads((Path(__file__).resolve().parents[1]/'systematic_equity_strategy_alpha.ipynb').read_text())
        ns=dict(pd=pd,np=np,Dict=Dict,Optional=Optional)
        exec(''.join(n['cells'][32]['source']),ns)
        frame=pd.DataFrame({'return':r.numpy(),'equity':np.cumprod(1+r.numpy()),'turnover':0.,'cost':0.})
        m=ns['compute_performance_metrics'](frame,rf_returns=pd.Series(rf.numpy()))
        self.assertAlmostEqual(m['Sharpe'],expected)

    def test_missing_held_returns_raise_and_past_risk_mask_is_causal(self):
        with self.assertRaisesRegex(ValueError,'Missing forward return'):
            portfolio_path(torch.tensor([[.1,-.1]]),torch.tensor([[.01,float('nan')]]),
                           torch.tensor([0.]),self.cfg)
        valid=np.ones((80,8),dtype=bool);r=np.zeros((80,8))
        before=direct_eligibility(valid,r,self.cfg)
        self.assertFalse(before[:52].any());self.assertTrue(before[52:].all())
        r[65,0]=np.nan
        after=direct_eligibility(valid,r,self.cfg)
        np.testing.assert_array_equal(before[:66],after[:66])
        self.assertFalse(after[66,0])

    def fit_data(self):
        rng=np.random.default_rng(6)
        x=rng.normal(size=(45,8,3)).astype('float32')
        r=rng.normal(0,.01,size=(45,8)).astype('float32')
        rf=np.full(45,.0001,dtype='float32');valid=np.ones((45,8),dtype=bool)
        return x,valid,r,rf,np.arange(3,27),np.arange(28,33)

    def test_training_and_selection_do_not_read_future(self):
        x,valid,r,rf,train,val=self.fit_data()
        first,_=fit_direct_model(x,valid,r,rf,train,val,self.groups,self.cfg,self.direct)
        x[34:]=10000;r[34:]=-10000;rf[34:]=10000;valid[34:]=False
        second,_=fit_direct_model(x,valid,r,rf,train,val,self.groups,self.cfg,self.direct)
        for key,tensor in first.state_dict().items():
            torch.testing.assert_close(tensor,second.state_dict()[key],atol=0,rtol=0)

    def test_cash_selected_when_validation_does_not_beat_cash(self):
        x,valid,r,rf,train,val=self.fit_data()
        real_score=net_sharpe
        def controlled_score(net,rate,vol_floor=0.):
            if vol_floor:return real_score(net,rate,vol_floor)
            return net.mean()*0 if torch.equal(net,rate) else net.mean()*0-1
        with patch('direct_portfolio.net_sharpe',side_effect=controlled_score):
            model,log=fit_direct_model(x,valid,r,rf,train,val,self.groups,self.cfg,DirectConfig(epochs=2))
        self.assertTrue(log['selected_cash']);self.assertEqual(log['best_epoch'],0)
        self.assertEqual(float(model(torch.from_numpy(x),torch.from_numpy(valid),[34],self.groups).abs().sum()),0.)

    def test_architectures_and_empty_dates_are_finite(self):
        x=torch.randn(8,8,3);valid=torch.ones(8,8,dtype=torch.bool);valid[6]=False
        for architecture in ['cross_sectional','temporal','hybrid','mlp']:
            model=DirectPortfolioModel(3,self.cfg,DirectConfig(architecture=architecture)).eval()
            w=model(x,valid,[5,6],self.groups)
            self.assertTrue(torch.isfinite(w).all());self.assertEqual(float(w[1].abs().sum()),0.)

    def test_walk_forward_direct_outputs_and_refits(self):
        rng=np.random.default_rng(7)
        dates=pd.date_range('2010-01-01',periods=115,freq='W-FRI')
        returns=pd.DataFrame(rng.normal(0,.01,(115,8)),index=dates,columns=self.stocks)
        features={'r':returns.shift(1),'vol':returns.rolling(3).std().shift(1)}
        factors=pd.DataFrame({'RF':.0001},index=dates)
        self.cfg.refit_every=2
        result,log,weights=run_direct_backtest(features,returns,factors,self.sectors,self.cfg,
            DirectConfig(epochs=1),start=str(dates[95].date()),max_periods=3)
        self.assertTrue(result.index.equals(dates[96:99]))
        self.assertEqual(len(log),2);self.assertEqual(len(weights),24)
        self.assertTrue(np.isfinite(result['return']).all())
        np.testing.assert_allclose(result['return'],result.gross_return-result.cost)
        self.assertTrue((result.net_exposure.abs()<=.25+1e-7).all())
        self.assertTrue((log.validation_end<log.refit_date).all())


if __name__=='__main__':unittest.main()
