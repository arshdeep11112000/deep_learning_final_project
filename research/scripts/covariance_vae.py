"""CPU walk-forward experiment. Run pilot, search, then replay."""
import sys
import json
from time import perf_counter
from pathlib import Path
sys.path.insert(0, str(Path("outputs/covariance_env").resolve()))
import torch
from torch import nn
from covariance_models import (cache, signals, holding, standard, history, evaluate,
                               np, pd, log, threadpool_limits, score)

torch.set_num_threads(1)
target = torch.from_numpy(np.load(cache/'LW104.npy'))
defaults = dict(width=64, latent=8, rank=4, depth=1, window=52, years=0,
                lr=.001, beta=.001, decay=.0001, batch=16, epochs=20)


class FactorNet(nn.Module):
    def __init__(self, family, width, latent, rank, depth, window, **unused):
        super().__init__()
        self.family = family
        layers = [nn.Linear(window, width), nn.SiLU()]
        for _ in range(depth-1):
            layers.extend([nn.Linear(width, width), nn.SiLU()])
        self.encoder = nn.Sequential(*layers)
        self.market = nn.Linear(width, latent if family.endswith('AE') and family != 'VAE' else 2*latent)
        features = width*(2 if family.startswith('Pair') else 1) + latent
        self.decoder = nn.Sequential(nn.Linear(features, width), nn.SiLU(), nn.Linear(width, rank))

    def forward(self, x):
        local = self.encoder(x)
        z = self.market(local.mean(1))
        kl = x.new_zeros(())
        if self.family in ('VAE','Pair'):
            z, logvar = z.chunk(2, -1)
            kl = .5*(z.square() + logvar.exp() - logvar - 1).mean()
            if self.training:
                z = z + torch.randn_like(z) * (.5*logvar).exp()
        return self.decode(x, local, z), kl

    def decode(self, x, local, z):
        features = [local, z[:,None].expand(-1, x.size(1), -1)]
        if self.family.startswith('Pair'):
            corr = x @ x.transpose(1,2) / x.size(2)
            features.append(corr @ local / x.size(1))
        loads = self.decoder(torch.cat(features, -1))
        scale = (1 + loads.square().sum(-1)).rsqrt()
        unit = loads * scale.unsqueeze(-1)
        return unit @ unit.transpose(1,2) + torch.diag_embed(scale.square())


def train_model(config, family, start, end, seed):
    torch.manual_seed(seed)
    first = max(0, start-config['years']*52) if config['years'] else 0
    x = torch.tensor(history[first:end, -config['window']:], dtype=torch.float32).transpose(1,2)
    x = (x-x.mean(-1,keepdim=True))/x.std(-1,keepdim=True,correction=0)
    model = FactorNet(family, **config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['decay'])
    n = start-first
    for epoch in range(config['epochs']):
        for batch in torch.randperm(n).split(config['batch']):
            pred, kl = model(x[batch])
            loss = (pred-target[first+batch]).square().mean() + config['beta']*kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model, x[:n], x[n:]


def fit(config, family, start, end, seed=0, check=False):
    model, _, test = train_model(config, family, start, end, seed)
    with torch.no_grad():
        forecasts, kl = model(test)
        if check:
            perm = torch.randperm(100)
            torch.testing.assert_close(model(test[:,perm])[0], forecasts[:,perm][:,:,perm],
                                       atol=1e-5, rtol=1e-5)
            log(family, "parameters", sum(p.numel() for p in model.parameters()), "KL",float(kl))
    return forecasts.numpy()


def pilot():
    for family in ['AE','VAE','Pair']:
        begin = perf_counter()
        forecasts = fit(defaults, family, 260, 312, check=True)
        evaluate(family, forecasts, 260)
        log("fit and score seconds",round(perf_counter()-begin,2))


def candidates():
    rng = np.random.default_rng(131)
    for i in range(24):
        config = defaults.copy()
        if i:
            config.update(width=int(rng.choice([16,32,64,96])), depth=int(rng.choice([1,2])),
                latent=int(rng.choice([2,4,8,16,32])), rank=int(rng.choice([2,4,8,16,32])),
                lr=10**rng.uniform(-3.7,-1.6), beta=10**rng.uniform(-6,-1),
                decay=10**rng.uniform(-7,-1), years=[0,5,10][i%3],
                window=[52,104][i%2], batch=int(rng.choice([16,32,64])))
        yield config


def search():
    configs = list(candidates())
    rows = []
    def trial(i, family, year, seed, epochs, stage):
        start, end = holding.searchsorted([str(year), str(year+1)])
        config = dict(configs[i], epochs=epochs)
        path = cache/f'{stage}_{i}_{family}_{year}_{seed}.npy'
        if not path.exists():
            forecast = fit(config, family, start, end, seed)
            np.save(path, forecast)
        loss, mse = score(np.load(path).astype(float), standard[start:end])
        rows.append(dict(stage=stage, trial=i, family=family, year=year, seed=seed,
                         loss=loss.mean(), mse=mse.mean(), **config))
        pd.DataFrame(rows).to_csv(cache/'search.csv', index=False)
        log(stage,i,family,year,seed,round(loss.mean(),5))

    for i in range(len(configs)):
        trial(i, ['VAE','Pair'][i//2%2], 2010, 0, 6, 'screen')
    screen = pd.DataFrame(rows).sort_values('loss')
    finalists = screen.groupby('family').head(2)
    for row in finalists.itertuples():
        for year in (2008,2011,2012):
            for seed in (1,2):
                trial(row.trial, row.family, year, seed, 16, 'confirm')
    confirmed = pd.DataFrame(rows).query("stage == 'confirm'")
    leaders = confirmed.groupby(['family','trial']).loss.mean().sort_values()
    log(leaders)
    winners = {family: configs[leaders.loc[family].idxmin()] for family in ['Pair','VAE']}
    (cache/'settings.json').write_text(json.dumps(winners,indent=2))


if __name__ == '__main__':
    with threadpool_limits(1):
        {'pilot':pilot, 'search':search}[sys.argv[1]]()
