import numpy as np
import pandas as pd
from scipy.linalg import svd
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from torch.distributions import constraints
from pathlib import Path

blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0)
wn = np.array(blanks.columns, dtype=float)
filter_ids = blanks.index.values
blank_values = blanks.values.astype(np.float32)

# cluster blanks by lots
filter_types = np.unique(filter_ids)
clustered_blanks = {filt: blanks.loc[blanks.index == filt].values.astype(np.float32) for filt in filter_types}
cluster_idx_map = {filt: i for i, filt in enumerate(filter_types)}
sample_cluster_indices = torch.tensor([cluster_idx_map[filt] for filt in filter_ids], dtype=torch.long)

# ppca per cluster
def run_ppca(X, ncomp=9):
    mu = np.mean(X, axis=0)
    A = (X - mu) / np.sqrt(X.shape[0])
    _, d, V = svd(A)
    d = d**2
    removed_variance = np.sum(d[ncomp:])
    epsilon = 1e-8
    var_hat = max(removed_variance / max(X.shape[1] - ncomp, epsilon), epsilon)
    d = d[:ncomp]
    V = V[:ncomp, :].T
    W = V * np.sqrt(np.maximum(d - var_hat, 0))
    return mu, W, var_hat

cluster_params = {}
for filt, X in clustered_blanks.items():
    mu_k, W_k, sigma2_k = run_ppca(X, ncomp=9)
    cluster_params[filt] = {"mu": mu_k, "W": W_k, "sigma2": sigma2_k}

K = len(cluster_params)
D = next(iter(cluster_params.values()))["mu"].shape[0]
d_latent = next(iter(cluster_params.values()))["W"].shape[1]

mu_shared = np.mean([v["mu"] for v in cluster_params.values()], axis=0)
W_all = np.stack([v["W"] for v in cluster_params.values()])  # [K, D, d_latent]
sigma_all = np.array([v["sigma2"] for v in cluster_params.values()])  # [K]

# to torch
mu_shared = torch.tensor(mu_shared, dtype=torch.float32)
W_all = torch.tensor(W_all, dtype=torch.float32)            # [K, D, d_latent]
sigma_all = torch.tensor(sigma_all, dtype=torch.float32)    # [K]
z_data = torch.tensor(blank_values, dtype=torch.float32)    # [N, D]

N = z_data.shape[0]

 #use pyro for the m part
d_latent = W_all.shape[2]

def model():
    with pyro.plate("data", N):
        u = pyro.sample("u", dist.Normal(0, 1).expand([d_latent]).to_event(1))  # [N, d_latent]
        W_k = W_all[sample_cluster_indices]                                     # [N, D, d_latent]
        recon = mu_shared + torch.einsum("nij,nj->ni", W_k, u)                  # [N, D]
        sigma_k = sigma_all[sample_cluster_indices].unsqueeze(-1)               # [N, 1]
        pyro.sample("z", dist.Normal(recon, sigma_k.sqrt()).to_event(1), obs=z_data)

def guide():
    u_loc = pyro.param("u_loc", torch.zeros(N, d_latent), constraint=constraints.real)
    u_scale = pyro.param("u_scale", torch.ones(N, d_latent) * 0.1, constraint=constraints.positive)
    with pyro.plate("data", N):
        pyro.sample("u", dist.Normal(u_loc, u_scale).to_event(1))

#train
pyro.clear_param_store()
optimizer = Adam({"lr": 0.01})
svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

print("Training...")
for step in range(2000):
    loss = svi.step()
    if step % 100 == 0:
        print(f"[{step}] Loss: {loss:.2f}")


Path("./ppca_shared_model").mkdir(exist_ok=True)
torch.save(pyro.get_param_store().get_state(), "./ppca_shared_model/fitted_model.pt")
print("Training completed and model saved.")
