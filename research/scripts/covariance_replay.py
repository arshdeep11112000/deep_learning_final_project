"""Replay tuned models annually and summarize paired losses on later development dates."""
import json
from covariance_vae import fit, cache, signals, holding, evaluate, pd, np, log, threadpool_limits
from covariance_models import WEEKLY_PATH, panel, vol, score


def replay():
    settings = json.loads((cache/'settings.json').read_text())
    for family, key in [('Pair','Pair'), ('VAE','VAE'), ('AE','VAE'), ('PairAE','Pair')]:
        config = dict(settings[key], epochs=16)
        folder = cache/family
        folder.mkdir(exist_ok=True)
        if (folder/'config.json').exists():
            assert json.loads((folder/'config.json').read_text()) == config
        (folder/'config.json').write_text(json.dumps(config,indent=2))
        for year in range(2002,2019):
            start, end = holding.searchsorted([str(year),str(year+1)])
            path = folder/f'{year}.npz'
            if path.exists():
                continue
            matrices = fit(config, family, start, end, seed=42)
            assert np.isfinite(matrices).all()
            np.savez(path, correlation=matrices, names=panel['names'][start:end],
                     signal=signals[start:end].values, training_end=signals[start-1].to_datetime64(),
                     volatility=vol[start:end])
            log(family, year)


def summarize(additional=None, output=cache):
    first = holding.searchsorted('2013' if additional else '2002')
    confirm = holding.searchsorted('2013')
    weekly = pd.read_parquet(WEEKLY_PATH)
    names = panel['names']
    indices = np.arange(confirm, len(holding)-3, 4)
    future = np.stack([weekly.loc[holding[i:i+4], names[i]].values/vol[i] for i in indices])
    valid = np.isfinite(future).all((1,2))
    log('complete four-week windows', valid.sum(), 'of',len(indices))
    indices, future = indices[valid], future[valid]
    results, monthly, calibration = [], {}, []
    reference = np.load(cache/'LW104.npy', mmap_mode='r')[first:]
    eigenvectors = np.linalg.eigh(reference[confirm-first:].astype(float))[1]
    realized = (eigenvectors.transpose(0,2,1) @ (panel['outcome'][confirm:]/vol[confirm:])[...,None])[:,:,0]
    models = ['Zero','Constant','LW52','LW104','OAS52','OAS104']
    models.extend(additional or ['VAE','AE','Pair','PairAE'])
    for name in models:
        if additional and name in additional:
            matrices = additional[name]()
        elif name in ('Zero','Constant'):
            identity = np.eye(reference.shape[-1])
            matrices = np.broadcast_to(identity, reference.shape)
            if name == 'Constant':
                i,j = np.triu_indices(len(identity),1)
                mean = reference[:,i,j].astype(float).mean(1)
                matrices = matrices + mean[:,None,None]*(1-identity)
        elif (cache/f'{name}.npy').exists():
            matrices = np.load(cache/f'{name}.npy')[first:]
        else:
            matrices = np.concatenate([np.load(cache/name/f'{y}.npz')['correlation']
                                       for y in range(2002,2019)])
        results.append(evaluate(name,matrices,first))
        later = matrices[confirm-first:].astype(float)
        i, j = np.triu_indices(later.shape[-1], 1)
        results[-1].loc[confirm-first:,'mean_abs_corr'] = np.abs(later[:, i, j]).mean(1)
        z = panel['outcome'][confirm:]/vol[confirm:]
        risk = (z*np.linalg.solve(later,z[...,None])[...,0]).mean(1)
        results[-1].loc[confirm-first:,'standardized_risk'] = risk
        predicted = (eigenvectors * (later @ eigenvectors)).sum(1)
        for group, section in [('lowest25',slice(25)),('middle74',slice(25,99)),('largest',slice(99,100))]:
            ratio = np.sqrt(predicted[:,section].mean()/(realized[:,section]**2).mean())
            calibration.append(dict(model=name,group=group,predicted_over_realized=ratio))
        selected = matrices[indices-first].astype(float)
        monthly[name] = np.mean([score(selected, future[:,k])[0] for k in range(4)],axis=0)
        monthly[name] += 2*np.log(vol[indices]).mean(1)
    full = pd.concat(results)
    full['period'] = np.where(full.date.dt.year<2013,'retrospective','later development')
    full.to_csv(output/'weekly.csv',index=False)
    monthly = pd.DataFrame(monthly,index=holding[indices])
    monthly.to_csv(output/'four_week.csv')
    late = full[full.date.dt.year>=2013]
    summary = late.groupby('model')[['qlike','offdiag','minimum','condition','top5']].mean()
    summary['four_week'] = monthly.mean()
    summary['mean_abs_corr'] = late.groupby('model').mean_abs_corr.mean()
    summary['standardized_rms'] = np.sqrt(late.groupby('model').standardized_risk.mean())
    pd.DataFrame(calibration).to_csv(output/'calibration.csv',index=False)
    for metric in ['qlike','offdiag']:
        summary[metric+'_gain_vs_zero'] = summary.loc['Zero',metric]-summary[metric]
        summary[metric+'_gain_vs_constant'] = summary.loc['Constant',metric]-summary[metric]
    rng = np.random.default_rng(441)
    n = late.date.nunique()
    starts = rng.integers(n,size=(4000,(n+7)//8))
    blocks = ((starts[...,None]+np.arange(8))%n).reshape(4000,-1)[:,:n]
    for col in ['qlike','offdiag']:
        losses = late.pivot(index='date', columns='model',values=col)
        for name in losses:
            diff = (losses[name]-losses.LW104).values
            summary.loc[name,[col+'_low',col+'_high']] = np.quantile(
                diff[blocks].mean(axis=1), [.025,.975])
            references = ['Constant', 'Zero']
            if additional:
                references.extend(['FF5','Long'])
                if name.startswith('Spectrum'):
                    references.append('FixedShrink')
                if name.startswith('Factor') and name != 'FactorScale':
                    references.append('FactorScale')
                for vae, control in [('Pair_', 'PairAE_'),('VAE_', 'AE_'),('FactorVAE_', 'FactorAE_')]:
                    if name.startswith(vae):
                        references.append(name.replace(vae,control))
                reconstruction = name.split('_')[0]+'_reconstruction'
                if reconstruction in losses:
                    references.append(reconstruction)
            if name in ('Pair', 'VAE'):
                references.append('PairAE' if name == 'Pair' else 'AE')
            for ref in references:
                gain = (losses[ref]-losses[name]).values
                label = col+'_'+ref.lower()+'_gain'
                summary.loc[name,[label+'_low',label+'_high']] = np.quantile(
                    gain[blocks].mean(axis=1), [.025,.975])
    summary.to_csv(output/'summary.csv')
    print(summary[['qlike','offdiag','four_week','condition','standardized_rms']].sort_values('qlike').round(6))


if __name__ == '__main__':
    with threadpool_limits(1):
        replay()
        summarize()
