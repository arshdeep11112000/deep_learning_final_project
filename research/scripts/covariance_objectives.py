"""Annual comparison of reconstruction, direct and hybrid total-risk objectives."""
import sys
from covariance_vae import (torch, nn, np, pd, cache, history, signals, holding, standard,
                            FactorNet, target, threadpool_limits, log, score)

dest = cache/'objectives'
dest.mkdir(exist_ok=True)
outcomes = torch.tensor(standard,dtype=torch.float32)
stock = torch.tensor(history,dtype=torch.float32).transpose(1,2)
stock = (stock-stock.mean(-1,keepdim=True))/stock.std(-1,correction=0,keepdim=True)
settings = dict(Pair=dict(width=32,latent=2,rank=2,depth=2,window=104,beta=4.686156148760819e-6),
                VAE=dict(width=96,latent=4,rank=32,depth=2,window=104,beta=6.50223236107635e-5))


def qlike(matrix, realized):
    root = torch.linalg.cholesky(matrix)
    errors = torch.linalg.solve_triangular(root, realized.unsqueeze(-1), upper=False)
    return (2*root.diagonal(dim1=-2,dim2=-1).log()+errors.squeeze(-1).square()).mean()


def fit_year(name, objective, year, seed, factory):
    start, end = holding.searchsorted([str(year),str(year+1)])
    assert holding[start-1] <= signals[start] < holding[start]
    first = max(0,start-260)
    path = dest/f'{name}_{objective}_{year}_{seed}.npz'
    if path.exists():
        return np.load(path)['correlation']
    torch.manual_seed(seed)
    model, predict, beta = factory(name)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    for epoch in range(12):
        model.train()
        for batch in torch.randperm(start-first).split(52):
            idx = first+batch
            matrix, kl = predict(idx)
            loss = beta*kl
            if objective != 'reconstruction':
                loss = loss + qlike(matrix,outcomes[idx])
            if objective != 'direct':
                weight = 1 if objective=='reconstruction' else 5
                loss = loss + weight*(matrix-target[idx]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        matrix, _ = predict(torch.arange(start,end))
        result = matrix.numpy()
        np.testing.assert_allclose(np.diagonal(result,axis1=1,axis2=2),1,atol=1e-5)
        np.testing.assert_allclose(qlike(matrix.double(),outcomes[start:end].double()).item(),
            score(result.astype(float),outcomes[start:end].numpy())[0].mean(),rtol=1e-5)
    np.savez(path,correlation=result,signals=signals[start:end].values,training_end=holding[start-1])
    return result


def stock_model(name):
    config = settings['Pair' if name.startswith('Pair') else 'VAE']
    model = FactorNet(name,**config)
    return model, lambda idx:model(stock[idx]), config['beta']


def compare(names, objectives, factory, years, seeds=(42,)):
    for name in names:
        for objective in objectives:
            rows = []
            for seed in seeds:
                for year in years:
                    matrix = fit_year(name,objective,year,seed,factory)
                    start,end = holding.searchsorted([str(year),str(year+1)])
                    loss,mse = score(matrix.astype(float),standard[start:end])
                    rows.append(pd.DataFrame(dict(date=holding[start:end],seed=seed,
                                                  loss=loss,mse=mse)))
                    log(name,objective,year,seed,round(loss.mean(),5))
            result = pd.concat(rows)
            result.to_csv(dest/f'{name}_{objective}.csv',index=False)
            print(result.groupby(result.date.dt.year>=2013)[['loss','mse']].mean())


if __name__=='__main__':
    assert '--matched' in sys.argv
    with threadpool_limits(1):
        compare(['Pair','PairAE','VAE','AE'],['direct','hybrid','reconstruction'],
                stock_model,[2008,2011,2012,*range(2013,2019)])
