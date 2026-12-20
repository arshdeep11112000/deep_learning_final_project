"""Walk-forward common variance calibration on development data."""
from scipy.optimize import minimize
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.preprocessing import StandardScaler
from covariance_multiscale import (np,pd,standard,holding,signals,out,vol,period,interval,
                                   threadpool_limits,log,panel)
from covariance_vae import torch,nn


def recurrence(x, mean, a, b):
    forecast = np.empty(len(x))
    state = mean
    for i, value in enumerate(x):
        forecast[i] = state
        state = (1-a-b)*mean+a*value+b*state
    return forecast


def garch(y,n):
    # Variance targeting on the standardized weekly risk observations.
    def loss(params):
        v = recurrence(y[:n],y[:n].mean(),*params)
        return (np.log(v)+y[:n]/v).mean()
    result = minimize(loss,[.15,.65],method='SLSQP',bounds=[(0,.999)]*2,
                      constraints={'type':'ineq','fun':lambda ab:.999-ab.sum()})
    assert result.success
    return recurrence(y,y[:n].mean(),*result.x)[n:]


def neural(x,y,test,seed):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[1],16),nn.SiLU(),nn.Linear(16,1))
    optimizer = torch.optim.AdamW(net.parameters(),lr=.005,weight_decay=.01)
    features = torch.Tensor(x)
    target = torch.Tensor(y)
    for _ in range(60):
        logvar = net(features).flatten()
        loss = (logvar+target*torch.exp(-logvar)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return net(torch.Tensor(test)).flatten().exp().numpy()


def run():
    matrix = np.load(out/'multi.npz')['matrix']
    risk = (standard*np.linalg.solve(matrix,standard[:,:,None])[:,:,0]).mean(1)
    features = pd.read_csv(out/'features.csv',index_col=0,parse_dates=True)
    assert pd.DatetimeIndex(features.index).equals(signals)
    np.testing.assert_allclose(features.all_1.values[1:],risk[:-1]-1,atol=1e-7)
    previous = pd.Series(risk,index=signals).shift()
    har = pd.concat([previous.rolling(k).mean() for k in (1,4,13)],axis=1)
    predictions = []
    coefficients = []
    for year in range(2008,2019):
        train = (holding.year>=2002)&(holding.year<year)
        valid = holding.year==year
        assert holding[train].max()<=signals[valid].min()
        y = risk[train]
        frame = pd.DataFrame(index=holding[valid])
        frame['Raw'] = 1.
        frame['Constant'] = y.mean()
        for half in (1,2,4,8,13,26):
            frame[f'EWMA{half}'] = previous.ewm(halflife=half,adjust=False).mean().values[valid]
        frame['GARCH'] = garch(risk[train|valid],len(y))
        frame['HAR'] = LinearRegression().fit(har.values[train],y).predict(har.values[valid])
        for name,cols in [('Ridge',features.columns),('LagOnly',features.columns[13:]),
                          ('MarketOnly',features.columns[:13]),('OwnLag', ['all_1','all_13'])]:
            values = features[cols].values
            scaler = StandardScaler().fit(values[train])
            x,test = scaler.transform(values[train]),scaler.transform(values[valid])
            fit = Ridge(alpha=100).fit(x,y)
            frame[name] = fit.predict(test)
            if name=='Ridge':
                coefficients.append(pd.Series(fit.coef_,index=cols,name=year))
                for seed in (1,2,42):
                    frame[f'NN{seed}'] = neural(x,y,test,seed)
        frame['Neural'] = frame[['NN1','NN2','NN42']].mean(axis=1)
        predictions.append(frame.clip(.5,2))
    pred = pd.concat(predictions)
    coef = pd.DataFrame(coefficients)
    coef.to_csv(out/'vol_coefficients.csv')
    print(coef.loc[2013:].mean().sort_values(key=abs,ascending=False).head(6))
    truth = pd.Series(risk,index=holding).loc[pred.index]
    losses = np.log(pred)+pred.rdiv(truth,axis=0)
    early = losses.loc[:'2012'].mean()
    ewma = early.filter(like='EWMA').idxmin()
    winner = early[['Constant','GARCH','HAR',ewma,'Ridge','Neural']].idxmin()
    log('earlier selection',ewma,winner)
    pred['Selected'] = pred[winner]
    pred.to_csv(out/'volatility.csv')
    later = losses.loc['2013':]
    old = pd.read_csv(out/'error_predictions.csv').query("model=='ridge' and target=='all'")
    np.testing.assert_allclose(pred.loc['2013':,'Ridge'],np.clip(1+old.pred,.5,2),atol=1e-7)
    # Portfolio calibration on a fixed equal-weight exposure.
    weights = vol[period]/100
    variance = np.einsum('ij,ijk,ik->i',weights,matrix[period],weights)
    realized = panel['outcome'][period].mean(1)**2
    ratio = realized/variance
    rows = []
    for name in losses:
        multiplier = pred.loc['2013':,name].values
        gain = later.Raw-later[name]
        low,high = interval(gain)
        rows.append(dict(model=name,early_gain=early.Raw-early[name],gain=gain.mean(),low=low,high=high,
                         vs_selected=(later[winner]-later[name]).mean(),
                         equal_gain=(ratio-np.log(multiplier)-ratio/multiplier).mean(),
                         rms=np.sqrt((truth.loc['2013':]/multiplier).mean())))
    summary = pd.DataFrame(rows).sort_values('gain',ascending=False)
    summary.to_csv(out/'vol_summary.csv',index=False)
    print(summary.round(5).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(1):
        run()
