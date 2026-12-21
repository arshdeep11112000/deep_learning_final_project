"""Part C. Replay fixed risk forecasts without fitting or selecting an alpha."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits
from scipy.optimize import minimize
import integrated_eval as ev

OUT = Path("reports/holdout")
MODELS = ("LW52", "Zero", "Constant", "Sector", "AE", "VAE", "Direct", "Diffusion")
PAIRS = [("VAE","LW52"), ("Diffusion","LW52"), ("VAE","AE"), ("Diffusion","Direct"),
         ("VAE","LW104"), ("Diffusion","Sector"), ("VAE","Sector")]


def load():
    with np.load(OUT/"market.npz") as f:
        d = dict(f)
    covs = {}
    i, j = np.triu_indices(100)
    with np.load(OUT/"risk.npz") as f:
        assert d["key"] == f["key"]
        np.testing.assert_array_equal(d["dates"], f["dates"])
        for model in (*MODELS, "LW104"):
            a = np.empty((107,100,100))
            a[:,i,j] = a[:,j,i] = f[model]
            covs[model] = a
    assert ((d["dates"]-d["decision"]) == np.timedelta64(7,"D")).all()
    return d, covs


def portfolio(name, d, matrices):
    previous = np.zeros(len(d["tickers"]))
    positions, rows = [], []
    for t, mask in enumerate(d["eligible"]):
        # Part B fits LW on exactly the eligible subset. Neural estimates
        # use a fixed panel and take a principal submatrix before trading.
        n = mask.sum()
        a = matrices[t][np.ix_(mask, mask)]
        if name == "LW52":
            a = ledoit_wolf(d["history"][t][:,mask])[0]
        # Identical SLSQP problem to Part B. Supply exact linear constraint
        # derivatives to avoid repeated finite differences over 100 names.
        g = d["groups"][:,mask]
        constraints = [dict(type="eq", fun=lambda x: x.sum()-1, jac=lambda x: np.ones(n)),
                       dict(type="ineq", fun=lambda x: .25-g@x, jac=lambda x: -g)]
        sol = minimize(lambda x: 2.5*(x@a@x), np.full(n,1/n), jac=lambda x: 5*a@x,
            method="SLSQP", bounds=[(0,.02)]*n, constraints=constraints,
            options=dict(ftol=1e-10, maxiter=500))
        if not sol.success:
            raise RuntimeError(sol.message)
        w = np.zeros_like(previous)
        w[mask] = sol.x
        assert abs(w.sum()-1)<1e-7 and w.min()>=-1e-8 and w.max()<=.0200001
        assert (d["groups"]@w).max()<=.2500001
        # Full traded notional includes sales of names leaving the universe.
        turnover = np.abs(w-previous).sum()
        gross = w@d["returns"][t] + (1-w.sum())*d["rf"][t]
        net = gross - .001*turnover
        previous = w*(1+d["returns"][t])/(1+net)
        positions.append(w)
        rows.append(dict(model=name, date=pd.Timestamp(d["dates"][t]), gross=gross,
                         net=net, turnover=turnover, predicted_var=w[mask]@a@w[mask]))
    f = pd.DataFrame(rows)
    equity = (1+f.net).cumprod()
    f["drawdown"] = equity/equity.cummax().clip(lower=1)-1
    x = f.net-d["rf"]
    cagr = equity.iloc[-1]**(52/len(f))-1
    result = dict(model=name, CAGR=cagr, volatility=f.net.std()*np.sqrt(52),
        Sharpe=x.mean()/x.std()*np.sqrt(52),
        Sortino=x.mean()*np.sqrt(52/np.mean(np.minimum(x,0)**2)),
        maxDD=f.drawdown.min(), Calmar=-cagr/f.drawdown.min(),
        win=(f.net>0).mean(), turnover=f.turnover.mean())
    print(pd.Series(result).to_string(), flush=True)
    return result, f, np.array(positions)


def diagnostics(d,covs,*,out=OUT,pairs=PAIRS):
    metrics, _, weekly = ev.matrix_diagnostics(covs,d["returns"],d["sd"])
    metrics.to_csv(out/"matrix.csv",index=False)
    weekly["date"] = d["dates"][weekly.week]
    weekly.to_csv(out/"matrix_weekly.csv", index=False)
    print(metrics.to_string(index=False),flush=True)
    rows = []
    for metric in ["q","pair"]:
        panel = weekly.pivot(index="week",columns="model",values=metric)
        for model,ref in pairs:
            diff = (panel[ref]-panel[model]).values
            rows.append(dict(metric=metric,model=model,ref=ref,
                             **ev.interval(diff,ev.block_weights(len(diff),8))))
    pd.DataFrame(rows).to_csv(out/"matrix_gains.csv",index=False)


def evaluate(d,covs,*,out=OUT,models=MODELS,pairs=PAIRS):
    stats, weekly, weights = [], [], {}
    for name in models:
        result, frame, weights[name] = portfolio(name,d,covs[name])
        if name=="LW52":
            # d33c5c2 reports/gnn/reference_portfolios_seed42.csv
            np.testing.assert_allclose(list(result.values())[1:],
                [.12313667,.21515138,.58378227,.77750172,-.27697332,
                 .44457953,.64485981,.09582456],atol=.0001)
        stats.append(result)
        weekly.append(frame)
        pd.DataFrame(stats).to_csv(out/"portfolio.csv",index=False)
        pd.concat(weekly).to_csv(out/"ledger.csv",index=False)
        np.savez_compressed(out/"weights.npz",**weights)
    panel = pd.concat(weekly).pivot(index="date",columns="model",values="net")
    n = len(panel)
    blocks = ev.block_weights(n,8)
    def vols(x):
        return np.sqrt(52*n/(n-1)*(blocks@(x*x)-(blocks@x)**2))
    rows = []
    for model,ref in pairs:
        if ref not in panel:
            continue
        x,y = panel[model].values,panel[ref].values
        gain = np.sqrt(52)*(y.std(ddof=1)-x.std(ddof=1))
        draws = vols(y)-vols(x)
        lo,hi = np.quantile(draws,[.025,.975])
        p = (1+(abs(draws-gain)>=abs(gain)).sum())/(1+len(draws))
        ret = ev.interval(52*(x-y),blocks)
        rows.append(dict(model=model,ref=ref,vol_reduction=gain,lo=lo,hi=hi,p=p,
            annual_mean_gain=ret["gain"],return_lo=ret["lo"],return_hi=ret["hi"],
            active_share=.5*np.abs(weights[model]-weights[ref]).sum(1).mean()))
    table = pd.DataFrame(rows)
    table.loc[:3,"holm"] = ev.holm(table.p.iloc[:4].values)
    print(table.to_string(index=False))
    table.to_csv(out/"portfolio_gains.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        data, covs = load()
        if "--reference" in sys.argv:
            portfolio("LW52", data, covs["LW52"])
        else:
            diagnostics(data,covs)
            evaluate(data,covs)
