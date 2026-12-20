"""Intervene on the market state with the stock path held fixed."""
import json
import sys
from covariance_vae import train_model, torch, cache, holding, standard, log, score, np, pd, threadpool_limits

folder = cache/'latent'
folder.mkdir(exist_ok=True)


@torch.no_grad()
def diagnose(model, train, test, reference, realized):
    local = model.encoder(test)
    mean = model.market(local.mean(1))
    train_mean = model.market(model.encoder(train).mean(1))
    variational = model.family in ('Pair','VAE')
    if variational:
        mean, logvar = mean.chunk(2,-1)
        train_mean = train_mean.chunk(2,-1)[0]
        sigma = (.5*logvar).exp()
        kl = .5*(mean.square()+logvar.exp()-logvar-1)
    base = model.decode(test,local,mean)
    if reference is not None:
        np.testing.assert_allclose(base.numpy(),reference,atol=1e-5)
    data = dict(mean_sd=float(mean.std(0).mean()), active=int((mean.var(0)>.01).sum()))
    states = {'base':mean, 'fixed':train_mean.mean(0).expand_as(mean),
              'zero':torch.zeros_like(mean)}
    predictions = {}
    if variational:
        data.update(kl=kl.sum(1).numpy(), sigma=sigma.mean(1).numpy())
        draws = torch.zeros_like(base)
        noise = torch.zeros(len(test))
        for _ in range(16):
            sample = model.decode(test, local, mean+sigma*torch.randn_like(mean))
            draws += sample/16
            noise += (sample-base).square().sum((1,2))/9900/16
        data['noise_rms'] = noise.sqrt().numpy()
        predictions['average'] = draws
    for key, state in states.items():
        predictions[key] = model.decode(test,local,state)
    for key, forecast in predictions.items():
        data[key+'_rms'] = ((forecast-base).square().sum((1,2))/9900).sqrt().numpy()
        data[key], data[key+'_mse'] = score(forecast.numpy().astype(float),realized)
    return pd.DataFrame(data), predictions


def run(multiplier, years, seeds, families=('Pair','VAE')):
    rows = []
    for year in years:
        start,end = holding.searchsorted([str(year),str(year+1)])
        for family in families:
            config = json.loads((cache/family/'config.json').read_text())
            config['beta'] *= multiplier
            for seed in seeds:
                path = folder/f'{family}_{year}_{seed}_{multiplier:g}'
                if not (folder/(path.name+'.csv')).exists():
                    model, train, test = train_model(config,family,start,end,seed)
                    ref = None
                    if multiplier == 1 and seed == 42:
                        ref = np.load(cache/family/f'{year}.npz')['correlation']
                    frame, predictions = diagnose(model,train,test,ref,standard[start:end])
                    frame['date'] = holding[start:end]
                    frame['family'], frame['seed'] = family,seed
                    frame['multiplier'] = multiplier
                    np.savez(str(path)+'.npz',**{k:v.numpy() for k,v in predictions.items()})
                    frame.to_csv(str(path)+'.csv',index=False)
                    log(year,family,seed,multiplier,'fixed RMS',round(frame.fixed_rms.mean(),5),
                        'fixed minus base',round((frame.fixed-frame.base).mean(),6))
                rows.append(pd.read_csv(str(path)+'.csv'))
    return pd.concat(rows)


def report():
    frames = pd.concat([pd.read_csv(path) for path in folder.glob('*_*_*_*.csv')])
    frames['year'] = pd.to_datetime(frames.date).dt.year
    for mode in ['fixed','zero','average']:
        for suffix in ['', '_mse']:
            frames[mode+suffix+'_delta'] = frames[mode+suffix]-frames['base'+suffix]
    annual = frames.groupby(['year','family','multiplier','seed']).mean(numeric_only=True)
    annual.to_csv(folder/'annual.csv')
    late = frames.query('year >= 2013 and multiplier == 1 and seed == 42')
    rows = []
    for family, group in late.groupby('family'):
        group = group.sort_values('date')
        assert len(group) == group.date.nunique() == 304
        starts = np.random.default_rng(441).integers(len(group),size=(4000,38))
        blocks = (starts[...,None] + np.arange(8)) % len(group)
        for col in group.filter(regex='_delta$'):
            diff = group[col].values
            low,high = np.quantile(diff[blocks].mean((1,2)),[.025,.975])
            rows.append(dict(family=family,measure=col,change=diff.mean(),low=low,high=high))
    result = pd.DataFrame(rows)
    result.to_csv(folder/'paired.csv',index=False)
    print(result.round(7).to_string(index=False))


if __name__ == '__main__':
    with threadpool_limits(1):
        if sys.argv[1] == 'report':
            report()
            sys.exit()
        if sys.argv[1] == 'calibrate':
            result = pd.concat([run(beta,[2008,2011,2012],[42,1]) for beta in (1,.01,100)])
        elif sys.argv[1] == 'controls':
            result = run(1,[2008,2011,2012],[42,1],('PairAE','AE'))
        else:
            years = [2008,2011,2012] if sys.argv[1]=='early' else range(2013,2019)
            result = run(1,years,[42])
        print(result.groupby(['family','multiplier']).mean(numeric_only=True).T)
