"""Compare model spreads within settings and changes in the same spreads."""
from covariance_caps import folder,limits,np,pd,dates,out,threadpool_limits
def report():
    keys=['Sector']+pd.read_csv(out/'strategy_diagnostics.csv').model.tolist()
    labels=[k for k in limits if all((folder/f'{k}_{m}.csv').exists() for m in keys)]
    assert 'original' in labels
    rf=pd.read_parquet(out/'development_factors.parquet').RF.loc[dates].values
    rng=np.random.default_rng(441)
    n=len(dates)
    inds=((rng.integers(n,size=(4000,26))[:,:,None]+np.arange(12))%n).reshape(4000,-1)[:,:n]
    wt=np.vstack([np.ones(n),*[np.bincount(row,minlength=n) for row in inds]])/n
    rows=[]
    results={}
    for label in labels:
        for key in keys:
            df=pd.read_csv(folder/f'{label}_{key}.csv',parse_dates=['date'])
            assert len(df)==3*n
            for spec,d in df.groupby('spec'):
                assert pd.DatetimeIndex(d.date).equals(dates)
                net=d.net.values
                gross=d.gross.values
                means=wt@np.column_stack([net,net**2,gross,gross**2,d.turn])
                vol=np.sqrt((means[:,1]-means[:,0]**2)*52*n/(n-1))
                stats=dict(net_bp=52e4*means[:,0],vol_bp=1e4*vol,gross_bp=52e4*means[:,2],
                    utility_bp=52e4*(means[:,0]-2.5*means[:,3]),cost_bp=520*means[:,4])
                results[label,key,spec]=stats
                rows.append(dict(setting=label,model=key,spec=spec,net=52*net.mean(),
                    vol=vol[0],sharpe=np.sqrt(52)*(net-rf).mean()/(net-rf).std(ddof=1),
                    turn=d.turn.mean(),effective=d.effective.median(),max_stock=d.peak.max(),
                    max_sector=d.sector.max(),stock_binding=(d.peak>=limits[label][0]-1e-5).mean(),
                    sector_binding=(d.sector>=limits[label][1]-1e-5).mean(),
                    standardized=np.sqrt((gross**2/d.variance).mean()),
                    fee_bp=stats['cost_bp'][0]))
    tab=pd.DataFrame(rows)
    tab.to_csv(folder/'summary.csv',index=False)
    pairs=[]
    for label in labels:
        for spec in ('zero','fixed','calibrated'):
            for key in keys:
                for ref in keys:
                    if key==ref:continue
                    row=dict(setting=label,spec=spec,model=key,ref=ref)
                    for metric in results[label,key,spec]:
                        def gap(setting):
                            return results[setting,key,spec][metric]-results[setting,ref,spec][metric]
                        cur=gap(label)
                        for suffix,values in [('',cur),('_change',cur-gap('original'))]:
                            col=metric+suffix
                            row[col]=values[0]
                            row[col+'_lo'],row[col+'_hi']=np.quantile(values[1:],[.025,.975])
                    pairs.append(row)
    p=pd.DataFrame(pairs)
    p.to_csv(folder/'paired.csv',index=False)
    print(tab.query("spec=='calibrated'")[['setting','model','net','vol','turn','effective','max_stock','max_sector','sector_binding','standardized']].round(4).to_string(index=False))
    print(p.query("spec=='calibrated' and ref=='Sector' and model in ['Multi','LW52raw','FactorVAE_direct']")[['setting','model','net_bp_change','net_bp_change_lo','net_bp_change_hi','vol_bp_change','vol_bp_change_lo','vol_bp_change_hi']].round(1).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):
        report()
