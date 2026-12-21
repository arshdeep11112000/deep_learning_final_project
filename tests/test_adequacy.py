"""Independent checks of the supplementary comparisons. Development archives only."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from audit_fits import objective
from audit_smoothing import ema,match
from audit_summary import OUT,run,ev

class AdequacyTests(unittest.TestCase):
    def test_objective_masks_and_gradients(self):
        y=torch.tensor([[4.,9.,2.,5.],[2.,4.,8.,9.]])
        pred=torch.tensor([[.2,1.,3.,4.],[8.,1.,2.,3.]],requires_grad=True)
        mask=torch.tensor([[True,False,True,True],[True]*4])
        for mode in ('ic','z','raw'):
            loss=objective(pred,y,mask,mode)
            grad=torch.autograd.grad(loss,pred)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad[0,1],0.)
            if mode!='raw':
                self.assertAlmostEqual(loss.item(),objective(pred,y*2+5,mask,mode).item(),places=5)
        ref=np.mean([np.corrcoef(a.detach().numpy()[v],b.numpy()[v])[0,1]
                     for a,b,v in zip(pred,y,mask.numpy())])
        self.assertAlmostEqual(objective(pred,y,mask,'ic').item(),1-ref,places=6)

    def test_causal_smoothing(self):
        rng=np.random.default_rng(14)
        x=rng.normal(size=(104,6))
        np.testing.assert_allclose(ema(x,.5)[:45],ema(x[:45],.5))
        t=rng.uniform(size=104)
        choices=match(x,t)
        t[38:]=600
        np.testing.assert_equal(match(x,t)[:52],choices[:52])

    def test_matched_splits_and_seed_screen(self):
        m,c=run.load_risk()
        raw=run.load_alpha(m)
        for stage,n in [(2,104),(3,24)]:
            with np.load(OUT/f'stage{stage}.npz') as z:
                self.assertEqual(len(z['idx']),n)
                np.testing.assert_equal(z['dates'],m['dates'][z['idx']])
                for name in ('Cross','GAT','Hybrid'):
                    a=z[name+'_raw']
                    np.testing.assert_equal(a,raw[name][:len(a),z['idx']])
                if stage==3:
                    with np.load(OUT/'followup.npz') as f:
                        for name,case in [('Hybrid','weak'),('Cross','lr_high')]:
                            np.testing.assert_equal(f[name][0,z['idx']],z[name+'_'+case][0])

    def test_history_clock_and_equivalence(self):
        m,c=run.load_risk()
        with np.load(OUT/'history.npz') as z:
            np.testing.assert_equal(z['dates'],pd.date_range('2007-01-12','2018-10-26',freq='W-FRI').values)
            np.testing.assert_equal(z['history'][-104:],m['returns'])
            np.testing.assert_equal(z['labels'][-104:],m['labels'])
            self.assertEqual(z['Hybrid'].shape,(3,616,100))
            self.assertGreater((z['common']<0).sum(),0)
        paths=pd.read_csv(OUT/'history_weekly.csv')
        results=pd.read_csv(OUT/'history.csv')
        self.assertEqual(len(paths),616*4)
        for row in results.query("period=='pooled'").itertuples():
            a=paths[paths.policy==row.policy].pivot(index='date',columns='model',values='net')
            self.assertAlmostEqual((a.Hybrid-a.UpdatedML).mean()*52e4,row.gain,places=6)
            self.assertAlmostEqual(row.gross_bp+row.fee_saving,row.gain,places=6)
            self.assertEqual(row.net_equiv,row.low90>-100 and row.high90<100)
            self.assertEqual(row.ic_equiv,row.ic_low90>-.01 and row.ic_high90<.01)

