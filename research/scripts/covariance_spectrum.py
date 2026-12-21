"""Learn a shared eigenvalue adjustment from the trailing 104-week correlation."""
import sys
from covariance_objectives import torch, nn, compare, threadpool_limits, stock


class Spectrum(nn.Module):
    def __init__(self):
        super().__init__()
        self.adjust = nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
        nn.init.zeros_(self.adjust[-1].weight)
        nn.init.zeros_(self.adjust[-1].bias)

    def forward(self, features, vectors):
        # Start at 50% shrinkage toward identity. The inputs include the current eigenvalue,
        # relative rank, market share and concentration of the spectrum.
        values = (features[:,:,0]+self.adjust(features).squeeze(-1)).clamp(-6,6).exp()
        raw = (vectors*values.unsqueeze(1)) @ vectors.transpose(1,2)
        scale = raw.diagonal(dim1=1,dim2=2).rsqrt()
        return raw*scale[:,:,None]*scale[:,None,:],raw.new_zeros(())


if __name__=='__main__':
    assert '--matched' in sys.argv
    with threadpool_limits(1):
        values, vectors = torch.linalg.eigh(stock.double() @ stock.double().transpose(1,2)/104)
        vectors = vectors.float()
        values = values.float()
        features = torch.stack([(.5+.5*values).log(),
                                torch.linspace(-1,1,100).expand_as(values),
                                (values[:,-1:]/100).expand_as(values),
                                (values.square().sum(1,keepdim=True)/10000).expand_as(values)],-1)

        def factory(name):
            model = Spectrum()
            return model, lambda idx:model(features[idx],vectors[idx]), 0.

        compare(['Spectrum'],['direct','hybrid'],factory,[2008,2011,2012,*range(2013,2019)])
