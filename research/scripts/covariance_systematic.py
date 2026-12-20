"""Learn a positive definite FF5 covariance adjustment with fixed residual risk."""
import sys
from covariance_objectives import torch, nn, cache, compare, np, threadpool_limits


def normalize(matrix):
    inv = matrix.diagonal(dim1=-2,dim2=-1).rsqrt()
    return matrix*inv.unsqueeze(1)*inv.unsqueeze(2)


def inputs():
    # Express each recent factor covariance in the 104-week Cholesky basis.
    f = torch.tensor(np.load(cache/'factor_inputs.npz')['factors'],dtype=torch.float64)
    rows, cols = torch.tril_indices(5,5)
    features = []
    for horizon in [104,52,13]:
        series = f[:,-horizon:]
        centered = series-series.mean(1,keepdim=True)
        covariance = centered.transpose(1,2) @ centered / (horizon-1)
        if horizon == 104:
            inv = torch.linalg.inv(torch.linalg.cholesky(covariance))
            features.append((covariance*10000)[:,rows,cols].asinh())
        else:
            relative = inv @ covariance @ inv.transpose(1,2)
            features.append((relative-torch.eye(5))[:,rows,cols].asinh())
    variants = np.load(cache/'variants.npz')
    return (torch.cat(features,1).float(), torch.tensor(variants['Long']).float(),
            torch.tensor(variants['Long_noise']).float())


class Systematic(nn.Module):
    def __init__(self, variational):
        super().__init__()
        self.variational = variational
        self.encoder = nn.Sequential(nn.Linear(45,32),nn.SiLU(),nn.Linear(32,8 if variational else 4))
        self.decoder = nn.Sequential(nn.Linear(4,32),nn.SiLU(),nn.Linear(32,15))
        self.rows,self.cols = torch.tril_indices(5,5)

    def forward(self, features, loading, residual):
        z = self.encoder(features)
        kl = z.new_zeros(())
        if self.variational:
            z, logvar = z.chunk(2,-1)
            kl = .5*(z.square()+logvar.exp()-logvar-1).mean()
            if self.training:
                z = z + torch.randn_like(z)*(.5*logvar).exp()
        change = self.decoder(z)
        triangular = change.new_zeros(len(z),5,5)
        triangular[:,self.rows,self.cols] = change
        diagonal = triangular.diagonal(dim1=-2,dim2=-1).clamp(-3,3).exp()
        transform = triangular.tril(-1) + torch.diag_embed(diagonal)
        adjusted = loading @ transform
        matrix = residual + adjusted @ adjusted.transpose(1,2)
        return normalize(matrix),kl


if __name__=='__main__':
    assert '--matched' in sys.argv
    with threadpool_limits(1):
        features, loading, residual = inputs()
        reference = normalize(residual+loading @ loading.transpose(1,2))
        np.testing.assert_allclose(reference.numpy(),np.load(cache/'Long.npy'),atol=1e-6)

        def factory(name):
            model = Systematic(name=='FactorVAE')
            return model, lambda idx:model(features[idx],loading[idx],residual[idx]), .0001

        compare(['FactorVAE','FactorAE'],['direct','hybrid'],factory,
                [2008,2011,2012,*range(2013,2019)],seeds=(42,1,2))
