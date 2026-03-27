import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pyro.nn import PyroModule, PyroParam
from torch.distributions import constraints
import pandas as pd
import numpy as np
from pathlib import Path


blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0)
wavenumbers = np.array(blanks.columns, dtype=float)

cluster_names = blanks.index.unique().tolist()
cluster_to_idx = {c: i for i, c in enumerate(cluster_names)}

X_all = []
cluster_ids = []

for cluster_id in cluster_names:
    samples = blanks.loc[cluster_id].values.astype(np.float32)
    if samples.ndim == 1:
        samples = samples[None, :]
    X_all.append(samples)
    cluster_ids.extend([cluster_to_idx[cluster_id]] * len(samples))

X_all = np.vstack(X_all)
cluster_ids = torch.tensor(cluster_ids, dtype=torch.long)
X = torch.tensor(X_all, dtype=torch.float32)

# model (from paper)
D = X.shape[1]     # input dimension
K = len(cluster_names)
d_latent = 9       # latent dimension

class PPCA_SharedW(PyroModule):
    def __init__(self, D, d_latent, K):
        super().__init__()
        self.mu = PyroParam(torch.zeros(D), constraint=constraints.real)
        self.W = PyroParam(torch.randn(D, d_latent) * 0.01, constraint=constraints.real)
        self.sigma2 = PyroParam(torch.tensor(1.0), constraint=constraints.positive)
        self.offsets = PyroParam(torch.zeros(K, D), constraint=constraints.real)

    def model(self, X, cluster_ids):
        N, D = X.shape
        W = self.W
        mu = self.mu
        sigma2 = self.sigma2
        offsets = self.offsets

        with pyro.plate("data", N):
            z = pyro.sample("z", dist.Normal(0, 1).expand([d_latent]).to_event(1))
            c = cluster_ids  # shape [N]
            b = offsets[c]   # shape [N, D]
            recon = mu + torch.matmul(z, W.T) + b
            pyro.sample("X_obs", dist.Normal(recon, sigma2.sqrt()).to_event(1), obs=X)

    def guide(self, X, cluster_ids):
        N = X.shape[0]
        z_loc = pyro.param("z_loc", torch.zeros(N, d_latent))
        z_scale = pyro.param("z_scale", torch.ones(N, d_latent), constraint=constraints.positive)
        with pyro.plate("data", N):
            pyro.sample("z", dist.Normal(z_loc, z_scale).to_event(1))

#train
pyro.clear_param_store()
model = PPCA_SharedW(D, d_latent, K)
optimizer = Adam({"lr": 0.005})
svi = SVI(model.model, model.guide, optimizer, loss=Trace_ELBO())

print("Training PPCA (shared W, cluster offsets)...")
for step in range(3000):
    loss = svi.step(X, cluster_ids)
    if step % 100 == 0:
        print(f"[{step}] ELBO: {-loss:.2f} | sigma²: {model.sigma2.item():.6f}")

# === Save learned parameters ===
Path("./ppca/sharedW_clusterOffset").mkdir(parents=True, exist_ok=True)
torch.save({
    "mu": model.mu.detach().numpy(),
    "W": model.W.detach().numpy(),
    "sigma2": model.sigma2.item(),
    "offsets": model.offsets.detach().numpy(),
    "cluster_names": cluster_names
}, "./ppca/sharedW_clusterOffset/ppca_model.pt")

print("Saved shared-W PPCA model with cluster offsets.")


#load with: state = torch.load("./ppca/sharedW_clusterOffset/ppca_model.pt")
#mu = state["mu"]
#W = state["W"]
#sigma2 = state["sigma2"]
#offsets = state["offsets"]
#cluster_names = state["cluster_names"]