"""One extra capacity and decay check at the selected stopping point."""
import covariance_trials as trials
from covariance_trial_evaluate import *
def expand(t,mode,run=True):
    path=t.folder/f'{mode}_expansion.json'
    if path.exists():
        info=json.loads(path.read_text())
        trials.configs=lambda:info['configs']
        return
    j,e=select(t,mode)
    orig=trials.configs()
    cfg=list(orig[j])
    width=cfg[0]//2 if cfg[0]==16 else cfg[0]*2
    decay=cfg[4]*10 if cfg[4]==.01 else cfg[4]/10
    extra=[(width,*cfg[1:]),(*cfg[:4],decay,cfg[5])]
    if cfg[0]==32 and cfg[1]==2:
        extra[0]=(32,1,*cfg[2:])
    new=orig+extra
    trials.configs=lambda:new
    basefile=t.folder/f'{mode}_extended.csv'
    base=pd.read_csv(basefile if basefile.exists() else t.folder/f'{mode}_confirm.csv')
    rows=[base[(base.trial==j)&(base.epoch==e)]]
    for k in range(len(orig),len(new)):
        for year,seed in itertools.product(folds,seeds):
            d=fit(t,mode,k,year,seed,e)
            rows.append(d[d.epoch==e])
        log(k,mode)
    a=pd.concat(rows)
    a.to_csv(t.folder/f'{mode}_expansion.csv',index=False)
    r=a.groupby('trial').valid.mean()
    winner=int(r.idxmin())
    print(r)
    path.write_text(json.dumps(dict(configs=new,initial=[j,e],winner=[winner,e])))
    (t.folder/f'{mode}_selected.json').write_text(json.dumps([winner,e]))
if __name__=='__main__':
    if 'residual' in sys.argv:
        from covariance_trial_residual import Residual as Factor
    else:
        from covariance_trial_factor import Factor
    with threadpool_limits(1):
        t=Factor()
        mode=sys.argv[2]
        expand(t,mode)
        if 'residual' not in sys.argv:replay(t,[mode])
