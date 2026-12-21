"""Stage 1. Deliberately strong positive controls and label permutations."""
from audit_fits import *
import sys
from threadpoolctl import threadpool_limits

def run(p,name):
    start=time.monotonic()
    cfg=tf.ExperimentConfig(seed=42)
    t=p.positions[0]
    tr,val=tf.split_dates(t,cfg)
    te=p.positions[:26]
    ok=tf.history_eligibility(p.eligible,12)
    rng=np.random.default_rng(803)
    # Observable momentum and reversal features, with nonlinear interaction and a lag.
    # Use only current and past features. The positive control is intentionally easy.
    x=p.x
    signal=1.2*x[:,:,0]-.7*x[:,:,4]+.5*np.tanh(x[:,:,3]*x[:,:,6])
    signal[3:]+=.4*x[:-3,:,1]
    planted=signal+rng.normal(size=signal.shape)*.5
    def permute(a):
        b=a.copy()
        for i in np.r_[tr,val]:
            k=ok[i]&np.isfinite(a[i])
            b[i,k]=rng.permutation(a[i,k])
        return b
    # Same shuffled arrays across networks.
    targets={'real':p.y,'shuffled':permute(p.y),'planted':planted,'placebo':permute(planted)}
    logs=[];stats=[];forecasts={}
    tiny=tf.ExperimentConfig(seed=42,epochs=240,learning_rate=.004,dropout=0.,weight_decay=0.)
    curve=fit(p,name,tiny,tr[-1:],val,te,memo=True)
    base=np.nanmean(p.y[tr[-1],ok[tr[-1]]]**2)
    tiny_r2=1-curve[-1][1]/base
    logs.extend([('memorize',*r) for r in curve])
    for test,y in targets.items():
        pred,epoch,best,curve=fit(p,name,cfg,tr,val,te,target=y,trace=True)
        logs.extend([(test,*r) for r in curve])
        truth=signal[te] if test in ['planted','placebo'] else p.y[te]
        forecasts[test]=pred
        stats.append(dict(name=name,test=test,epoch=epoch,val=best,
                          ic=ev.rank_ic(pred,truth).mean(),tiny_r2=tiny_r2))
        print(name,test,stats[-1],round(time.monotonic()-start),flush=True)
    pd.DataFrame(logs,columns=['test','epoch','train','validation']).assign(name=name).to_csv(OUT/f'{name}_curve.csv',index=False)
    pd.DataFrame(stats).to_csv(OUT/f'{name}_checks.csv',index=False)
    save_np(CACHE/f'{name}_checks.npz',key=p.key,dates=p.dates[:26].values,**forecasts)

if __name__=='__main__':
    with threadpool_limits(1):
        p=panel()
        for name in sys.argv[1:] or NAMES:run(p,name)

