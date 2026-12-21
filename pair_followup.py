"""Post-review replay of the original pairwise VAE. No model selection here."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits
import final_risk as fr
import integrated_data as data
import integrated_eval as ev
from integrated_risk import lw_corr, log

OUT = Path("reports/pair_followup")
OUT.mkdir(exist_ok=True, parents=True)

# From research/scripts/covariance_vae.py. History and target are explicit
# arguments here to avoid importing that script's original development panel.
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


def train_model(config, family, start, end, seed, history, target):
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


def fit(config, family, start, end, history, target, seed=0, check=False):
    model, _, test = train_model(config, family, start, end, seed, history, target)
    with torch.no_grad():
        forecasts, kl = model(test)
        if check:
            perm = torch.randperm(100)
            torch.testing.assert_close(model(test[:,perm])[0], forecasts[:,perm][:,:,perm],
                                       atol=1e-5, rtol=1e-5)
            log(family, "parameters", sum(p.numel() for p in model.parameters()), "KL",float(kl))
    return forecasts.numpy()



def prepare(d):
    data.WINDOWS["final"] = ("2018-11-09","2020-11-20")
    p = data.panel("final")
    assert p.key == d["key"].item()
    np.testing.assert_array_equal(p.returns.columns.values, d["tickers"])
    np.testing.assert_array_equal(p.dates.values,d["dates"])
    # Refit each January on the last 260 historical matrices. Include the
    # pre-November 2018 rows as prediction rows only, preserving refit timing.
    dates = p.returns.index
    start = dates.searchsorted("2018-01-01") - 260
    pos = np.arange(start,p.positions[-1]+1)
    h = p.returns.values[pos[:,None]+np.arange(-104,0)]
    assert np.isfinite(h).all()
    loc = np.searchsorted(pos,p.positions)
    np.testing.assert_allclose(h[loc,-52:],d["history"])
    target = torch.tensor(np.array([lw_corr(x) for x in h]),dtype=torch.float32)
    cfg = json.loads((OUT/"config.json").read_text())
    years = dates[pos].year
    out = {}
    for family in ["Pair","PairAE"]:
        mats = []
        for y in [2018,2019,2020]:
            te = np.flatnonzero(years==y)
            assert len(te)>0 and te[0]>=260 and years[te[0]-1]<y
            mats.append(fit(cfg,family,te[0],te[-1]+1,h,target,seed=42,check=True))
            print(family,y,"training information through",dates[pos[te[0]-1]-1],flush=True)
        c = np.concatenate(mats)[loc-260].astype(float)
        np.testing.assert_allclose(c.diagonal(axis1=1,axis2=2),1,atol=1e-6)
        np.linalg.cholesky(c)
        out[family] = c*d["sd"][:,:,None]*d["sd"][:,None,:]
    i,j=np.triu_indices(100)
    np.savez_compressed(OUT/"risk.npz",key=d["key"],dates=d["dates"],
                        **{k:v[:,i,j] for k,v in out.items()})

if __name__=="__main__":
    with threadpool_limits(1):
        import sys
        d, covs = fr.load()
        if "--prepare" in sys.argv:
            prepare(d)
        with np.load(OUT/"risk.npz") as z:
            assert z["key"] == d["key"]
            np.testing.assert_array_equal(z["dates"],d["dates"])
            i,j=np.triu_indices(100)
            for k in ["Pair","PairAE"]:
                c=np.empty_like(covs["LW52"])
                c[:,i,j]=c[:,j,i]=z[k]
                covs[k]=c
        contrasts=[("Pair",ref) for ref in ("LW52","PairAE","LW104","Constant","Zero")]
        fr.diagnostics(d,covs,out=OUT,pairs=contrasts)
        fr.evaluate(d,covs,out=OUT,models=("Pair","PairAE","LW52"),pairs=contrasts)

