"""Audit the portable evidence without fitting models or reading any source prices."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from integrated_run import load_risk,load_alpha,DEST
from integrated_eval import BASE,PRIMARY,signals

@unittest.skipUnless((DEST/'metrics.csv').exists(),'Awaiting completed portfolio run')
class SubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market,cls.covs=load_risk()
        cls.raw=load_alpha(cls.market)
        cls.stats=pd.read_csv(DEST/'metrics.csv',index_col='model')
        cls.weekly=pd.read_csv(DEST/'weekly.csv',parse_dates=['date'])

    def test_coverage(self):
        self.assertEqual(len(self.raw),12)
        self.assertEqual(set(self.stats.index),
            {a+'/'+r for a in signals(self.raw) for r in
             (self.covs if a in ['Combined','UpdatedML'] else ['LW52'])})
        dates=pd.DatetimeIndex(self.market['dates'])
        self.assertEqual(len(self.weekly),104*len(self.stats))
        self.assertFalse(self.weekly.duplicated(['model','date']).any())
        for _,g in self.weekly.groupby('model'):
            self.assertTrue(dates.equals(pd.DatetimeIndex(g.date)))
        fits=pd.read_csv(DEST/'training.csv',parse_dates=['decision','train_end'])
        self.assertEqual(len(fits),104+11*78)
        self.assertFalse(fits.duplicated(['name','seed','decision']).any())
        for (name,seed),g in fits.groupby(['name','seed']):
            self.assertEqual(len(g),104 if name=='UpdatedML' else 26)
            expected=self.market['decision'][::1 if name=='UpdatedML' else 4]
            np.testing.assert_array_equal(g.decision.values,expected)
            if name=='UpdatedML':
                self.assertTrue((g.train_end+pd.Timedelta(weeks=1)<g.decision).all())
            else:
                ends=pd.to_datetime(g.val_end)
                self.assertTrue((g.train_end+pd.Timedelta(weeks=1)<ends-pd.Timedelta(weeks=19)).all())
                self.assertTrue((ends+pd.Timedelta(weeks=1)<g.decision).all())
        edges=fits.pivot(index=['decision','seed'],columns='name',values='edges')
        pd.testing.assert_series_equal(edges.GAT,edges.RandomGAT,check_names=False)
        self.assertTrue((edges.SelfGAT.dropna()==0).all())

    def test_all_metrics_from_weekly(self):
        # Use a separate log-return NAV calculation and downside formula.
        for name,g in self.weekly.groupby('model'):
            np.testing.assert_allclose(g.net,g.gross-.001*g.turn,atol=1e-13)
            self.assertAlmostEqual(g.turn.iloc[0],1.)
            s=self.stats.loc[name]
            x=g.net.values-self.market['rf']
            nav=np.exp(np.log1p(g.net).cumsum())
            dd=(nav/nav.cummax().clip(lower=1)-1).min()
            cagr=np.sqrt(nav.iloc[-1])-1
            np.testing.assert_allclose([s.CAGR,s.MaxDD,s.Calmar,s.WinRate,s.Turnover,s.Sharpe,s.Sortino],
                [cagr,dd,cagr/-dd,(g.net>0).mean(),g.turn.mean(),np.sqrt(52)*x.mean()/x.std(ddof=1),
                 np.sqrt(52*len(x))*x.mean()/np.linalg.norm(x[x<0])],atol=1e-10)

    def test_contrasts(self):
        tab=pd.read_csv(DEST/'contrasts.csv')
        planned=tab.dropna(subset=['holm'])
        for k in (8,12,26):
            rows=planned[planned.block==k]
            self.assertEqual(len(rows),5)
            self.assertEqual(set(rows.model),set(PRIMARY))
            self.assertTrue((rows.ref==BASE).all())
            self.assertTrue((rows.holm>=rows.p-1e-12).all())
            np.testing.assert_allclose(rows.gain,(self.stats.loc[rows.model,'Net']-self.stats.loc[BASE,'Net'])*1e4)
        fees=pd.read_csv(DEST/'sensitivity.csv')
        ten=fees.query("tilt == 25 and cost == 10").set_index('model')
        np.testing.assert_allclose(ten.loc[list(PRIMARY),'gain'],planned[planned.block==12].set_index(
            'model').loc[list(PRIMARY),'gain'])
        seeds=pd.read_csv(DEST/'seeds.csv')
        self.assertEqual(len(seeds),24)
        self.assertEqual(set(seeds.seed),{42,123,2024})

    def test_submission_notebook(self):
        book=nbformat.read(Path('systematic_equity_strategy.ipynb'),as_version=4)
        nbformat.validate(book)
        self.assertIn('Development study',book.cells[0].source)
        cells=[c for c in book.cells if c.cell_type=='code']
        self.assertEqual([c.execution_count for c in cells],list(range(1,len(cells)+1)))
        self.assertTrue(any('RETRAIN = False' in c.source for c in cells))
        self.assertFalse(any(o.output_type=='error' for c in cells for o in c.outputs))
        self.assertGreaterEqual(sum('image/png' in o.get('data',{}) for c in cells for o in c.outputs),3)

    def test_frequency_control(self):
        with np.load(DEST/'cadence.npz') as f:
            np.testing.assert_array_equal(f['dates'],self.market['dates'])
            self.assertEqual(f['key'],self.market['key'])
            weekly=self.raw['UpdatedML'][0]
            np.testing.assert_array_equal(np.isfinite(f['scores']),np.isfinite(weekly))
            np.testing.assert_allclose(f['scores'][::4],weekly[::4],atol=1e-7,rtol=1e-6)
        table=pd.read_csv(DEST/'cadence_metrics.csv',index_col='model')
        for name in (BASE,'Hybrid/LW52'):
            np.testing.assert_allclose(table.loc[name],self.stats.loc[name])
        rows=pd.read_csv(DEST/'cadence_effects.csv')
        np.testing.assert_allclose(rows.gross_bp-rows.fees_bp,rows.gain)

