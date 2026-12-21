"""Post hoc sensitivity to historical volatility calibration and simultaneous upper limits."""
from covariance_rotation_report import (np,pd,dates,forecasts,root,weights,s,y,score,cache,threadpool_limits)
def run():
    table=pd.read_csv(root/'weekly.csv',parse_dates=['date'])
    raw=table.pivot(index='date',columns='model',values='q')
    assert raw.index.equals(dates)
    vol=pd.read_csv(cache/'headroom'/'volatility.csv',index_col=0,parse_dates=True).loc[dates]
    np.testing.assert_allclose(vol.Selected,vol.HAR)
    base=['Sector','linear','mlp','mixture','diffusion','tree']
    fixed=['Sector']+[k+'_fixed' for k in base[1:]]
    scores={'Raw':raw[base],'Fixed':raw[fixed].set_axis(base,axis=1)}
    for col in ['HAR','Ridge']:
        scores[col]=pd.DataFrame(index=dates)
    for k,c in forecasts():
        if k not in fixed:continue
        for col in ['HAR','Ridge']:
            matrix=c*vol[col].values[:,None,None]
            scores[col][k.split('_')[0]]=score(matrix,y)[0]+2*np.log(s).mean(1)
    pd.concat(scores,axis=1).to_csv(root/'scale_scores.csv')
    results=[]
    for length in (8,12,26):
        w=weights(len(dates),length)
        for key,p in scores.items():
            # Studentized maximum of centered, sign-reversed estimation errors
            # gives an approximate simultaneous one-sided upper bound.
            draws=w@(p[['mlp','mixture','diffusion']].rsub(p.linear,axis=0).values)
            se=draws[1:].std(0)
            q=np.quantile(((draws[0]-draws[1:])/se).max(1),.95)
            for i,m in enumerate(['mlp','mixture','diffusion','linear','Sector','tree']):
                gain=w@(p.Sector-p[m]).values
                lo,hi=np.quantile(gain[1:],[.025,.975])
                results.append(dict(scale=key,block=length,model=m,qlike=p[m].mean(),vs_sector=gain[0],
                     lo=lo,hi=hi,vs_linear=(p.linear-p[m]).mean(),
                     upper95=draws[0,i]+se[i]*q if i<3 else np.nan))
    result=pd.DataFrame(results)
    result.to_csv(root/'bounds.csv',index=False)
    print(result.query('block==12').round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(1):run()
