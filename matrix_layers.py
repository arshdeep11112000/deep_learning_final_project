"""Pure layers from research/scripts/covariance_matrix_{vae,diffusion,log}.
Separated from those scripts' import-time research caches for a portable notebook.
"""
import torch
from torch import nn
import numpy as np

def correlation(c):
    s=np.sqrt(c.diagonal(axis1=-2,axis2=-1))
    return c/s[...,None,:]/s[..., :,None]

def encode_input(raw,k):
    # Restrict to the first k eigendirections. Signs cancel in the decoded Gram matrix.
    ev,v=np.linalg.eigh(raw)
    ev=ev[:,::-1][:,:k].copy()
    v=v[:,:,::-1][:,:,:k].copy()
    assert ev.min()>0
    scores=v*np.sqrt(ev[:,None,:])
    f=np.stack([np.log(ev),np.log(100*(v**4).sum(1)),np.broadcast_to(ev[:,:1]/50,ev.shape),
                np.broadcast_to(np.arange(k)/24,ev.shape)],2)
    return torch.Tensor(scores),torch.Tensor(f)

class MatrixVAE(nn.Module):
    def __init__(self,variational):
        super().__init__()
        self.stoch=variational
        self.enc=nn.Sequential(nn.Linear(4,24),nn.SiLU(),nn.Linear(24,16),nn.SiLU(),nn.Linear(16,2))
        self.dec=nn.Sequential(nn.Linear(1,16),nn.SiLU(),nn.Linear(16,1))
        for final in (self.enc[-1],self.dec[-1]):
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)
    def decode(self,z):
        energy=torch.log1p(z.square().sum(1))
        gain=torch.exp(.65*torch.tanh(self.dec(energy.unsqueeze(-1)).squeeze(-1)))
        b=z*gain[:,None,:]
        systematic=b@b.mT
        diag=systematic.diagonal(dim1=1,dim2=2)
        unique=.015+torch.nn.functional.softplus(1-diag-.015,beta=25)
        a=systematic+torch.diag_embed(unique)
        inv=(diag+unique).rsqrt()
        return a*inv[:,:,None]*inv[:,None,:]
    def forward(self,x,f):
        p=self.enc(f)
        mu=x*torch.exp(.7*torch.tanh(p[:,None,:,0]))
        lv=(-8+p[:,:,1]).clamp(-15,-1)
        kl=.5*(mu.square().mean()+(lv.exp()-lv-1).mean())
        z=mu
        if self.training and self.stoch:z=mu+torch.randn_like(mu)*(.5*lv[:,None]).exp()
        return self.decode(z),kl,lv

class Denoise(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,32),nn.SiLU())
        self.prior=nn.Linear(32,5)
        self.gate=nn.Sequential(nn.Linear(35,16),nn.SiLU(),nn.Linear(16,2))
    def forward(self,bank,context,z=None,a=None):
        h=self.encoder(context)
        w=torch.softmax(self.prior(h),1)
        # Predict x0, a clean residual in units of 0.1 in the chosen coordinates.
        mu=((w[:,None,:]@bank).squeeze(1)-bank[:,0])*10
        if z is None:return mu
        innovation=z-a.sqrt()*mu
        g=self.gate(torch.cat([h,a,innovation.square().mean(1,keepdim=True),
                                (innovation*bank[:,0]).mean(1,keepdim=True)],1))
        # Learned time-dependent bounded residual correction with symmetric
        # elementwise nonlinearity. The high-noise endpoint ignores pure noise.
        gain=torch.sigmoid(g[:,:1])*a.sqrt()
        return mu+gain*(innovation+.5*torch.tanh(g[:,1:])*torch.tanh(innovation))

a,b=np.triu_indices(100)
# Squared vector distance equals half the symmetric Frobenius distance.
scale=np.where(a==b,1/np.sqrt(2),1.)
def spectral(v,d):
    return (v*d[:,None,:])@v.transpose(0,2,1)

def decode(vec):
    m=np.empty((len(vec),100,100))
    m[:,a,b]=m[:,b,a]=vec/scale
    ev,v=np.linalg.eigh(m)
    c=correlation(spectral(v,np.exp(ev)))
    assert np.isfinite(c).all()
    np.testing.assert_allclose(c.diagonal(axis1=1,axis2=2),1,atol=1e-10)
    return c

def encode(c,label):
    ev,v=np.linalg.eigh(c)
    d=ev.clip(1e-8)
    packed=spectral(v,np.log(d))[:,a,b]*scale
    restored=decode(packed)
    err=np.max(abs(restored-c))
    drift=np.linalg.norm(restored-c,axis=(1,2)).max()
    print(label,'min',ev.min(),'floored',sum(ev[:,0]<1e-8),'roundtrip',err,'max Frobenius',drift,flush=True)
    assert err<1e-6
    return packed

@torch.no_grad()
def sample(net,bank,context,mode,seed):
    if mode not in ('deterministic','diffusion'):
        raise ValueError(f'Unknown sampler {mode}')
    source=bank[:,0]
    prior=decode((source+.1*net(bank,context)).numpy())
    draws=[]
    if mode=='deterministic':
        draws=[prior]
    else:
        gen=torch.Generator().manual_seed(seed+901)
        times=torch.cos(torch.linspace(torch.pi/2,0,9)).square()
        times[0]=0
        for _ in range(4):
            z=torch.randn(source.shape,generator=gen)
            for start,end in zip(times[:-1],times[1:]):
                pred=net(bank,context,z,start.expand(len(z),1))
                noise=(z-start.sqrt()*pred)/(1-start).sqrt()
                z=end.sqrt()*pred+(1-end).sqrt()*noise
            draws.append(decode((source+.1*z).numpy()))
    c=np.mean(draws,0)
    eig=np.linalg.eigvalsh(np.concatenate(draws))
    assert eig.min()>0
    stats=dict(min_ev=eig.min(),max_cond=(eig[:,-1]/eig[:,0]).max(),
        below_old_floor=int((eig[:,0]<.001).sum()),draws=len(eig),
        draw_sd=np.std(draws,axis=0).mean(),reverse_delta=np.sqrt(((c-prior)**2).mean()))
    return c,prior,stats

