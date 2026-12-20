"""Forecast correlations with common 52-week volatilities. Run after covariance_study.py prepare."""
from covariance_study import OUT, log, np, pd, sys, threadpool_limits, ledoit_wolf, oas
import hashlib
from pathlib import Path

from covariance_study import PANEL_PATH, WEEKLY_PATH
panel = np.load(PANEL_PATH)
history, outcome = panel["history"], panel["outcome"]
signals = pd.DatetimeIndex(panel["signals"])
holding = pd.DatetimeIndex(panel["holding"])
vol = history[:, -52:].std(axis=1, ddof=1)
standard = outcome / vol
version = hashlib.sha256(PANEL_PATH.read_bytes()).hexdigest()[:12]
cache = OUT/version
cache.mkdir(exist_ok=True)
assert (signals < holding).all() and (holding[:-1] == signals[1:]).all()


def correlation(matrix):
    scale = np.sqrt(matrix.diagonal(axis1=-2, axis2=-1))
    return matrix / scale[..., None, :] / scale[..., :, None]


def score(matrix, realized):
    chol = np.linalg.cholesky(matrix)
    errors = np.linalg.solve(chol, realized[..., None])[..., 0]
    logdet = 2*np.log(chol.diagonal(axis1=-2, axis2=-1)).sum(-1)
    loss = (logdet + (errors**2).sum(-1))/matrix.shape[-1]
    residual = matrix - realized[..., None] * realized[:, None, :]
    i,j = np.triu_indices(matrix.shape[-1], 1)
    return loss, (residual[:, i, j]**2).mean(1)


def evaluate(name, matrices, start=0):
    rows = []
    for i in range(0, len(matrices), 64):
        c = matrices[i:i+64].astype(float)
        section = slice(start+i, start+i+len(c))
        loss, mse = score(c, standard[section])
        eig = np.linalg.eigvalsh(c)
        rows.append(pd.DataFrame(dict(date=holding[section], model=name,
            qlike=loss + 2*np.log(vol[section]).mean(1), offdiag=mse,
            minimum=eig[:,0], condition=eig[:,-1]/eig[:,0], top5=eig[:,-5:].sum(1)/100)))
    result = pd.concat(rows, ignore_index=True)
    log(name, result[['qlike','offdiag']].mean().round(6).to_dict(),
        'median condition', round(result.condition.median(), 1))
    return result


def baselines():
    results = []
    for window in [52,104]:
        for method, estimator in [('LW', ledoit_wolf), ('OAS', oas)]:
            name = f"{method}{window}"
            # Shrink the spectrum of the sample correlation toward identity.
            path = cache/f"{name}.npy"
            if not path.exists():
                samples = history[:, -window:]
                matrices = np.array([correlation(estimator(x/x.std(0))[0])
                                     for x in samples], dtype='float32')
                np.save(path, matrices)
            results.append(evaluate(name, np.load(path)))
    pd.concat(results).to_csv(cache/'baselines.csv', index=False)
    log(cache)


if __name__ == '__main__':
    with threadpool_limits(1):
        baselines()
