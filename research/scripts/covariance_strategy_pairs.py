"""Cross-check strategy comparisons and estimate paired intervals."""
from covariance_strategy import out,np,pd,dates,interval
frames={}
rows=[]
for method in ('Sharpe','H4'):
    for key in pd.read_csv(out/'strategy_diagnostics.csv').model:
        d=pd.read_csv(out/f'portfolio_{method}_{key}.csv',parse_dates=['date'])
        assert len(d)==3*len(dates)
        for spec,v in d.groupby('spec'):
            v=v.set_index('date')
            assert dates.equals(v.index) and (v.variance>0).all()
            np.testing.assert_allclose(v.net,v.gross-.001*v.turn)
            frames[method,key,spec]=v
        np.testing.assert_allclose(frames[method,key,'zero'].select_dtypes('number').iloc[:52],
                                   frames[method,key,'calibrated'].select_dtypes('number').iloc[:52])
    for spec in ('calibrated','zero','fixed'):
        for key,ref in [('FactorVAE_direct','FactorAE_direct'),('FactorVAE_direct','Multi'),
                        ('Multi','LW52raw'),('Scale','Multi')]:
            a,b=frames[method,key,spec],frames[method,ref,spec]
            for label,x in [('net_bp',(a.net-b.net)*52e4),('gross_bp',(a.gross-b.gross)*52e4),
                            ('risk_gain_bp',2.5*(b.gross**2-a.gross**2)*52e4),
                            ('forecast_ratio',a.gross**2/a.variance)]:
                lo,hi=interval(x)
                val=x.mean()
                if label=='forecast_ratio':
                    val,lo,hi=np.sqrt([val,lo,hi])
                rows.append(dict(method=method,spec=spec,key=key,ref=ref,metric=label,value=val,low=lo,high=hi))
table=pd.DataFrame(rows)
table.to_csv(out/'strategy_pairs.csv',index=False)
print(table[(table.spec=='calibrated')&(table.method=='Sharpe')].round(3).to_string(index=False))
