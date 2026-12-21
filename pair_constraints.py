"""Exploratory cap sensitivity with frozen pairwise and LW52 forecasts."""
from pathlib import Path
import clarabel
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits
import final_risk as fr
from integrated_eval import block_weights, interval

ROOT = Path("reports/pair_followup")
LIMITS = {"both": (.02,.25), "stock_only": (.02,1.), "sector_only": (1.,.25), "neither": (1.,1.)}


def solve(c,g,stock,sector):
    # Fully invested, long only. Unit caps are redundant for this feasible set.
    n = len(c)
    a = sp.csc_matrix(np.vstack([np.ones(n),-np.eye(n),np.eye(n),g]))
    b = np.r_[1.,np.zeros(n),np.full(n,stock),np.full(len(g),sector)]
    settings = clarabel.DefaultSettings()
    settings.verbose=False
    settings.max_threads=1
    settings.tol_gap_abs=settings.tol_gap_rel=settings.tol_feas=1e-10
    sol = clarabel.DefaultSolver(sp.triu(sp.csc_matrix(c*1e4),format="csc"),np.zeros(n),
        a,b,[clarabel.ZeroConeT(1),clarabel.NonnegativeConeT(len(b)-1)],settings).solve()
    assert str(sol.status) in ("Solved","AlmostSolved")
    w = np.maximum(sol.x,0.)
    w /= w.sum()
    assert w.max()<=stock+1e-7 and (g@w).max()<=sector+1e-7
    return w


def replay(w,d):
    gross = (w*d["returns"]).sum(1)
    prev = np.zeros(w.shape[1])
    turn = []
    for t,row in enumerate(w):
        turn.append(abs(row-prev).sum())
        prev = row*(1+d["returns"][t])/(1+gross[t]-.001*turn[-1])
    return pd.DataFrame(dict(gross=gross,turn=turn,net=gross-.001*np.array(turn),date=d["dates"]))


def main():
    d,_ = fr.load()
    with np.load(ROOT/"risk.npz") as z:
        assert z["key"] == d["key"]
        np.testing.assert_array_equal(d["dates"],z["dates"])
        pair=np.empty((107,100,100))
        i,j=np.triu_indices(100)
        pair[:,i,j]=pair[:,j,i]=z["Pair"]
    # Reproduce the original ledger exactly, then solve all four scenarios
    # with the same higher-precision quadratic solver for cap attribution.
    weights={}
    books={}
    saved=pd.read_csv(ROOT/"ledger.csv")
    with np.load(ROOT/"weights.npz") as z:
        for model in ("Pair","LW52"):
            weights["published",model]=z[model]
            book=replay(z[model],d)
            np.testing.assert_allclose(book.net,saved[saved.model==model].net,atol=1e-10)
            books["published",model]=book
    for rule,limits in LIMITS.items():
        for m in ("Pair","LW52"):
            w=np.zeros_like(d["returns"])
            for t,ok in enumerate(d["eligible"]):
                c=pair[t][np.ix_(ok,ok)] if m=="Pair" else ledoit_wolf(d["history"][t][:,ok])[0]
                w[t,ok]=solve(c,d["groups"][:,ok],*limits)
            weights[rule,m]=w
            books[rule,m]=replay(w,d)
    n=len(pair)
    boot=block_weights(n,8)
    def vol(x):
        return np.sqrt(52*n/(n-1)*(boot@(x*x)-(boot@x)**2))
    def annual(x):
        return np.std(x,ddof=1)*np.sqrt(52)
    rows=[]
    for rule in ("published",*LIMITS):
        x,y = books[rule,"Pair"],books[rule,"LW52"]
        share=.5*np.abs(weights[rule,"Pair"]-weights[rule,"LW52"]).sum(1)
        delta=vol(x.net.values)-vol(y.net.values)
        gap=annual(x.net)-annual(y.net)
        if rule=="both":
            base_delta,base_gap,base_share=delta,gap,share
        lo,hi=np.quantile(delta,[.025,.975])
        ret=interval((x.net-y.net).values*52e4,boot)
        r=dict(rule=rule,share=share.mean(),vol_pair=annual(x.net),vol_lw=annual(y.net),
            vol_gap=gap,lo=lo,hi=hi,gross_vol_gap=annual(x.gross)-annual(y.gross),
            turnover_pair=x.turn.mean(),turnover_lw=y.turn.mean(),
            gross_bp=(x.gross-y.gross).mean()*52e4,fee_bp=(x.turn-y.turn).mean()*520,
            net_bp=ret["gain"],net_lo=ret["lo"],net_hi=ret["hi"],
            tracking_error=annual(x.net-y.net))
        if rule!="published":
            r["change"]=gap-base_gap
            r["change_lo"],r["change_hi"]=np.quantile(delta-base_delta,[.025,.975])
            change=interval(share-base_share,boot)
            r.update(share_delta=change["gain"],share_lo=change["lo"],share_hi=change["hi"])
        np.testing.assert_allclose(r["gross_bp"]-r["fee_bp"],r["net_bp"])
        rows.append(r)
    table=pd.DataFrame(rows)
    print(table.T.to_string())
    table.to_csv(ROOT/"constraints.csv",index=False)
    pd.concat(books,names=["rule","model","week"]).to_csv(ROOT/"cap_ledger.csv")
    np.savez_compressed(ROOT/"cap_weights.npz",**{r+"_"+m:w for (r,m),w in weights.items()})


if __name__=="__main__":
    with threadpool_limits(1):
        main()
