"""Check a stopping boundary once using only prespecified development folds."""
from covariance_trial_evaluate import *
def check(t,mode):
    screen_df=pd.read_csv(t.folder/f'{mode}_screen.csv')
    confirm=pd.read_csv(t.folder/f'{mode}_confirm.csv')
    def rank(d):
        return d.groupby(['trial','epoch']).valid.mean().reset_index().sort_values('valid').drop_duplicates('trial')
    fixed=mode in ('linear','constant')
    ss=seeds[:1] if fixed else seeds
    if fixed:
        used=set()
        for j in rank(screen_df).trial:
            params=configs()[j][2:5]
            if params in used: continue
            used.add(params)
            if j not in confirm.trial.values:
                confirm=pd.concat([confirm,*[fit(t,mode,j,yr,42) for yr in folds]])
            if len(used)==2:break
    best=rank(confirm).iloc[0]
    j,e=int(best.trial),int(best.epoch)
    year=confirm[confirm.trial==j].groupby(['year','epoch']).valid.mean().unstack()
    wins=(year.idxmin(axis=1)==e).sum()
    log(mode,'checkpoint wins',wins,'of',len(year))
    extra=[1,3] if e==6 else [192] if e==96 and wins>=4 else []
    if extra:
        results=[]
        for epoch in extra:
            for yr in folds:
                for seed in ss:
                    results.append(fit(t,mode,j,yr,seed,epoch))
                log(mode,epoch,yr)
        extended=pd.concat(results)
        confirm=pd.concat([confirm,extended[extended.epoch.isin(extra)]])
    confirm.to_csv(t.folder/f'{mode}_extended.csv',index=False)
    best=rank(confirm).iloc[0]
    choice=[int(best.trial),int(best.epoch)]
    (t.folder/f'{mode}_selected.json').write_text(json.dumps(choice))
    log(mode,choice,best.valid)
if __name__=='__main__':
    if sys.argv[2]=='factor':
        from covariance_trial_factor import Factor as Task
    else:
        from covariance_trial_residual import Residual as Task
    with threadpool_limits(1):
        t=Task()
        for name in sys.argv[3:]:check(t,name)
