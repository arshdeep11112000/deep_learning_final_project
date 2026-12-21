"""Safety checks for the development submission. No holdout or training runs."""
import unittest
import numpy as np
import pandas as pd
from integrated_run import load_risk,simulate
from integrated_eval import weights,metrics,account,interval,holm,block_weights
from portfolio import allocate_return,holding_return,weekly_covariance
from backtest import total_prices
from transformer_alpha import ExperimentConfig,split_dates
from integrated_data import WINDOWS

class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.c=load_risk()

    def test_cut_and_purge(self):
        self.assertEqual(list(WINDOWS),['development'])
        self.assertEqual(str(self.m['dates'][-1])[:10],'2018-10-26')
        self.assertEqual(len(self.m['tickers']),100)
        self.assertEqual(len(self.m['features']),21)
        for i in range(200,305):
            tr,val=split_dates(i,ExperimentConfig())
            self.assertLess(tr[-1]+1,val[0])
            self.assertLess(val[-1]+1,i)

    def test_reinvestment(self):
        close=pd.DataFrame({'stock':[100.,90.,99.]})
        distributions=pd.DataFrame({'stock':[0.,10.,0.]})
        np.testing.assert_allclose(total_prices(close,distributions).stock,[100,100,110])

    def test_accounting(self):
        w=np.array([[.6,.4,0],[0,.4,.6]])
        r=np.array([[.1,0,.2],[.1,.05,0.]])
        b=account(w,r,np.array([np.eye(3)]*2))
        old=pd.Series(dtype=float)
        for t in range(2):
            old,gross,turn,fee,missing=holding_return(old,pd.Series(w[t])[lambda s:s>0],pd.Series(r[t]))
            np.testing.assert_allclose([b.gross[t],b.turn[t],b.net[t]],[gross,turn,gross-fee])
        self.assertAlmostEqual(b.turn[0],1.)
        self.assertAlmostEqual(metrics(b,np.zeros(2))['FeesBP'],b.turn.mean()*520)

    def test_dense_solver_and_risk(self):
        names=self.m['tickers']
        g=self.m['groups']
        sectors=dict(zip(names,self.m['sectors'][g.argmax(0)]))
        rng=np.random.default_rng(11)
        for i in [0,52,103]:
            z=rng.normal(size=len(names));z=(z-z.mean())/z.std()
            m=self.m['common'][i]
            c=self.c['LW52'][i]
            actual=weights(c,g,m+.0025*z)
            ref,status=allocate_return(pd.Series(z,index=names),pd.DataFrame(c,index=names,columns=names),
                                       sectors,'max_sharpe',m,0.)
            np.testing.assert_allclose(actual,ref.reindex(names,fill_value=0),atol=5e-5)
        # The penultimate signal index is the last observation permitted for risk.
        # At row 60 use holdings 7..58; row 59 ends on the execution date.
        lw=weekly_covariance(pd.DataFrame(self.m['returns'][7:59]))
        np.testing.assert_allclose(self.c['LW52'][60],lw,atol=1e-9)

    def test_paired_inference(self):
        w=block_weights(104)
        np.testing.assert_allclose(w.sum(1),1)
        self.assertEqual(interval(np.zeros(104),w)['p'],1)
        np.testing.assert_allclose(holm(np.array([.01,.04,.03])),[.03,.06,.06])

    def test_implementation_cost_decomposition(self):
        from integrated_eval import implementation_effects,BASE
        m=self.m
        w=np.full_like(m['returns'],.01)
        v=w.copy()
        v[::2,0]+=.005
        v[::2,1]-=.005
        pos={BASE:w,'same/LW52':w,'changed/LW52':v}
        books={k:account(x,m['returns'],self.c['LW52']) for k,x in pos.items()}
        d=implementation_effects(books,pos,m).set_index('model')
        np.testing.assert_allclose(d.gross_bp-d.fees_bp,d.net_bp)
        np.testing.assert_allclose(d.loc['same/LW52'].drop('ref').astype(float),0)
        self.assertAlmostEqual(d.loc['changed/LW52','active_share'],.0025)
        self.assertGreater(d.loc['changed/LW52','fees_bp'],0.)

    def test_sampler_dispatch(self):
        import torch
        from matrix_layers import Denoise,sample
        x=torch.zeros(1,5,5050)
        f=torch.zeros(1,6)
        net=Denoise()
        with self.assertRaises(ValueError):
            sample(net,x,f,'direct',1)
        out,prior,stats=sample(net,x,f,'deterministic',1)
        np.testing.assert_array_equal(out,prior)
        self.assertEqual(stats['draws'],1)
        self.assertEqual(stats['draw_sd'],0)
        self.assertEqual(stats['reverse_delta'],0)

if __name__=='__main__':unittest.main()

