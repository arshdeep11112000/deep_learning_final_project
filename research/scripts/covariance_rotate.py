"""Development-only generalized eigenvalue experiment. Run --matched prepare, early, late."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path("outputs/covariance_env").resolve()))
import torch
from torch import nn
from covariance_trial_verify import np,pd,holding,signals,vol,standard,cache,score,interval,folder,threadpool_limits
from covariance_models import panel,history,log
assert '--matched' in sys.argv and holding.max()==pd.Timestamp('2018-10-26')
torch.set_num_threads(1)
bank=folder('residual')/'base.npz'
root=cache/'trials'/'rotation_v1'
root.mkdir(exist_ok=True)
modes=['linear','mlp','mixture','diffusion']
steps=[32,128,512]
seeds=[42,1,2,7,19]
yr=holding.year
late=yr>=2013
train0=yr>=2004
def tr(a):return a.swapaxes(-1,-2)

def prepare():
    f=np.load(bank)
    np.testing.assert_array_equal(f['dates'],holding.values)
    base=f['c']
    b=np.load(cache/'headroom'/'beta_predictions.npz')
    np.testing.assert_array_equal(b['dates'],holding.values)
    # Separate the market direction in whitened space. Diagonalize a recent
    # exponentially weighted second moment on the orthogonal complement.
    l=np.linalg.cholesky(base)
    u=tr(l)@(vol*b['w'])[:,:,None]
    u=u/np.linalg.norm(u,axis=1,keepdims=True)
    q=np.linalg.qr(u,mode='complete')[0][:,:,1:]
    hist=history/vol[:,None,:]
    white=tr(np.linalg.solve(l,tr(hist)))@q
    weight=2.**(np.arange(1-white.shape[1],1)/26)
    weight/=weight.sum()
    ev,v=np.linalg.eigh((tr(white)*weight)@white)
    basis=q@v
    load=l@basis
    np.testing.assert_allclose(tr(load)@(vol*b['w'])[:,:,None],0,atol=1e-10)
    y=(tr(basis)@np.linalg.solve(l,standard[:,:,None]))[:,:,0]
    z=white@v
    # Direction statistics are invariant to eigenvector sign.
    sec=pd.read_csv('data/sp500_metadata.csv').set_index('ticker').sector.to_dict()
    group=np.array([[str(sec.get(t,'Unknown')) for t in row] for row in panel['names']])
    same=(group[:,:,None]==group[:,None,:]).astype(float)
    energy=(load**2).sum(1)
    a=load/np.sqrt(energy[:,None,:])
    features=[np.log(ev.clip(1e-8)),np.log(energy),np.sqrt((a**4).sum(1)),
              (a*(same@a)).sum(1),(a**2*np.log(vol[:,:,None])).sum(1)]
    for n in (4,13,52,104):
        zz=z[:,-n:]**2
        features.extend([np.log(zz.mean(1)+1e-6),zz.max(1)/(zz.sum(1)+1e-6),
                         np.broadcast_to(np.log(zz.mean((1,2)))[:,None],ev.shape)])
    x=np.stack(features,-1)
    initial=x[yr==2004]
    x=((x-initial.mean((0,1)))/initial.std((0,1)).clip(.001)).clip(-5,5)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    # Check that scalar QLIKE differences reproduce full dense scores.
    ix=np.arange(0,len(x),17)
    scale=np.exp(.2*x[ix,:,1])
    changed=base[ix]+(load[ix]*(scale-1)[:,None,:])@tr(load[ix])
    delta=score(changed,standard[ix])[0]-score(base[ix],standard[ix])[0]
    np.testing.assert_allclose(delta,gap(y[ix],scale),atol=1e-10)
    np.savez(root/'data.npz',x=x.astype('f'),y=y,load=load,dates=holding.values)
    log('checked dense QLIKE, market invariance and inputs',x.shape)

def gap(y,s):
    return (np.log(s)+y**2*(1/s-1)).sum(1)/100

def mix(out):
    # Normalized mixture with conditional variance scale and ordered tails.
    scale=torch.exp(1.25*torch.tanh(out[:,0]))
    p=.02+.38*torch.sigmoid(out[:,1])
    r=1+9*torch.sigmoid(out[:,2])
    v=scale/(1+p*(r-1))
    return torch.stack([1-p,p],1),torch.stack([v,v*r],1)

def loss(mode,out,y):
    if mode in ('linear','mlp'):
        h=1.25*torch.tanh(out[:,0])
        return (h+y.square()*torch.exp(-h)).mean()
    p,var=mix(out)
    if mode=='mixture':
        return -torch.logsumexp(p.log()-.5*(var.log()+y[:,None].square()/var),1).mean()
    # Variance-preserving diffusion. Forward marginals are exactly known
    # for this conditional family. Fit their score by noise prediction.
    a=torch.cos(torch.rand_like(y)*torch.pi/2).square()
    noise=torch.randn_like(y)
    z=a.sqrt()*y+(1-a).sqrt()*noise
    noisy=a[:,None]*var+(1-a[:,None])
    post=torch.softmax(p.log()-.5*(noisy.log()+z[:,None].square()/noisy),1)
    predicted=(1-a).sqrt()*z*(post/noisy).sum(1)
    return (predicted-noise).square().mean()

def fit(mode,seed,year,x,y,epochs):
    train=train0&(yr<year)
    test=yr==year
    assert holding[train].max()<=signals[test].min()
    X=torch.from_numpy(x[train].reshape(-1,x.shape[-1]))
    Y=torch.tensor(y[train].ravel(),dtype=torch.float32)
    testx=torch.from_numpy(x[test].reshape(-1,x.shape[-1]))
    torch.manual_seed(seed)
    dim=X.shape[1]
    net=nn.Sequential(nn.Linear(dim,1)) if mode=='linear' else nn.Sequential(
        nn.Linear(dim,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,1 if mode=='mlp' else 3))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    gen=torch.Generator().manual_seed(seed+year)
    preds={}
    for i in range(1,max(epochs)+1):
        k=torch.randint(len(X),(1024,),generator=gen)
        obj=loss(mode,net(X[k]),Y[k])
        optimizer.zero_grad()
        obj.backward()
        optimizer.step()
        if i in epochs:
            with torch.no_grad():
                out=net(testx)
                pred=(1.25*out[:,0].tanh()).exp()
                if mode in ('mixture','diffusion'):
                    p,var=mix(out)
                    torch.testing.assert_close(pred,(p*var).sum(1))
                preds[i]=pred.numpy().reshape(-1,99)
    return preds

def run(early):
    f=np.load(root/'data.npz')
    np.testing.assert_array_equal(f['dates'],holding.values)
    x,y=f['x'],f['y']
    settings=root/'lock.json'
    years=range(2006,2013) if early else range(2013,2019)
    ix=np.isin(yr,years)
    digest=hashlib.sha256(Path(__file__).read_bytes()+x.tobytes()+y[yr<2013].tobytes()).hexdigest()
    lock={'digest':digest} if early else json.loads(settings.read_text())
    assert lock['digest']==digest
    rows=[]
    for mode in modes:
        epochs=steps if early else [lock[mode]['steps']]
        path=root/(mode+('_early' if early else '_late')+'.npz')
        if path.exists():
            saved=np.load(path)
            assert saved['digest'].item()==digest and saved['epochs'].tolist()==epochs
            forecasts=saved['forecasts']
        else:
            forecasts=[]
            for seed in seeds:
                blocks=[fit(mode,seed,year,x,y,epochs) for year in years]
                forecasts.append([np.concatenate([b[e] for b in blocks]) for e in epochs])
                log(mode,seed)
            forecasts=np.array(forecasts,dtype=float)
            np.savez(path,forecasts=forecasts,digest=digest,epochs=epochs)
        for e,pred in zip(epochs,forecasts.mean(0)):
            for strength in ([.125,.25,.5,1.] if early else [lock[mode]['strength']]):
                s=1+strength*(pred-1)
                d=gap(y[ix],s)
                rows.append(dict(model=mode,steps=e,strength=strength,loss_delta=d.mean()))
                if not early:
                    np.save(root/(mode+'.npy'),s)
        if early:
            lock[mode]=min([r for r in rows if r['model']==mode],key=lambda r:r['loss_delta'])
        log(lock[mode])
    if early:
        lock['primary']=min(modes[1:],key=lambda k:lock[k]['loss_delta'])
        lock['control']='linear' if lock['linear']['loss_delta']<0 else 'Sector'
        settings.write_text(json.dumps(lock,indent=2))
    pd.DataFrame(rows).to_csv(root/('early.csv' if early else 'late.csv'),index=False)
    print(lock,flush=True)

if __name__=='__main__':
    with threadpool_limits(1):
        if sys.argv[2]=='prepare':prepare()
        else:
            assert sys.argv[2] in ('early','late')
            run(sys.argv[2]=='early')
