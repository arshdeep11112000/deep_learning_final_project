"""Paired economic and forecast changes on identical weeks."""
from covariance_economics import (np,pd,dates,ids,out,models,standard,period,score,
                                  scale,threadpool_limits,interval,log)


def economic():
    frames = []
    for name,_ in models():
        frame = pd.read_csv(out/f'economic_{name}.csv',parse_dates=['date'])
        assert frame.date.nunique()==len(ids) and len(frame)==11*len(ids)
        frames.append(frame)
    data = pd.concat(frames)
    rows = []
    for book,group in data.groupby('book'):
        tables = {key:group.pivot(index='date',columns='model',values=key)
                  for key in ['square','gross','turn','pnl','downside']}
        loss = tables['square']
        ref = loss.Multi
        for key in loss:
            # Relative to Multi, in annual basis points per unit of capital/exposure.
            risk = np.sqrt(52*loss[key].mean())
            relative = 100*(risk/np.sqrt(52*ref.mean())-1)
            risk_value = 52*10000*2.5*(ref-loss[key])
            savings = 52*10*(tables['turn'].Multi-tables['turn'][key])
            benefit = risk_value+savings
            lo,hi = interval(benefit)
            rlo,rhi = interval(risk_value)
            pnl = tables['pnl'][key]
            rows.append(dict(model=key,book=book,rms=risk,relative_pct=relative,
                             gross=tables['gross'][key].mean(),turn=tables['turn'][key].mean(),
                             downside=np.sqrt(52*tables['downside'][key].mean()),
                             gross_risk_bps=risk_value.mean(),gross_low=rlo,gross_high=rhi,
                             cost_saving_bps=savings.mean(),net_bps=benefit.mean(),low=lo,high=hi,
                             worst_week=pnl.min(),tail=pnl.nsmallest(15).mean()))
    results = pd.DataFrame(rows)
    results.to_csv(out/'economic.csv',index=False)
    for col in ('rms','net_bps'):
        print(results.pivot(index='model',columns='book',values=col)[['Full','Basket','GMV','LongOnly','Gross150','Persistent']].round(5 if col=='rms' else 1).to_string())


def compare():
    qrows = []
    z = standard[period][ids]
    for name,matrix in models():
        q,mse = score(matrix,z)
        q += 2*np.log(scale[ids]).mean(1)
        if name=='Multi':
            refq,refm = q,mse
        qrows.append(dict(model=name,qlike=q.mean(),mse=mse.mean(),gain_q=(refq-q).mean(),
                          gain_mse=(refm-mse).mean(),q_low=interval(refq-q)[0],q_high=interval(refq-q)[1],
                          mse_low=interval(refm-mse)[0],mse_high=interval(refm-mse)[1]))
    stat = pd.DataFrame(qrows).set_index('model')
    value = pd.read_csv(out/'economic.csv')
    for metric in ('relative_pct','gross_risk_bps','net_bps'):
        table = value.pivot(index='model',columns='book',values=metric)
        table['hypothetical'] = table[['Random','Neutral','Sector','Sparse','Factor','Persistent']].mean(1)
        stat = stat.join(table.add_prefix(metric+'_'))
    stat.to_csv(out/'comparison.csv')
    print(stat[['gain_q','gain_mse','relative_pct_Full','relative_pct_GMV','relative_pct_hypothetical']].round(5).to_string())


if __name__=='__main__':
    import sys
    with threadpool_limits(1):
        {'economic':economic,'compare':compare}[sys.argv[1]]()
