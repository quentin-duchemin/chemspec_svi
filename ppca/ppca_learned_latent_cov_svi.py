import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import pyro
import pyro.distributions as dist
import pyro.optim as optim
from pyro.infer import SVI, Trace_ELBO
from torch.distributions import constraints


spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)
blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
wn = np.array(spc.columns, dtype=float)


X_np = blanks.values.astype(np.float32)
X = torch.tensor(X_np, dtype=torch.float32)
N, D = X.shape
q = 5  # latent dimension

def compute_Sigma_u(raw_L):
    #lower triangular
    L = torch.tril(raw_L)
    diag = torch.diag(L)
    #ensure positivity
    L = L - torch.diag(diag) + torch.diag(torch.exp(diag))
    Sigma_u = L @ L.t()
    return Sigma_u

batch_size = 20  # mini-batch size

def model(X):
    N, D = X.shape
    mu = pyro.param("mu", torch.mean(X, dim=0))
    W = pyro.param("W", 0.01 * torch.randn(D, q))
    log_sigma2 = pyro.param("log_sigma2", torch.tensor(0.0))
    log_l = pyro.param("log_l", torch.tensor(0.0))
    raw_L = pyro.param("raw_L", torch.eye(q))
    
    sigma2 = torch.exp(log_sigma2)
    Sigma_u = compute_Sigma_u(raw_L)
    
    with pyro.plate("data", size=N, subsample_size=batch_size) as ind:
         X_batch = X[ind]  
         # u ~ N(0, sigma_u)
         u = pyro.sample("u", dist.MultivariateNormal(torch.zeros(len(ind), q), covariance_matrix=Sigma_u))#.to_event(1))
         # mu + W u
         loc = mu + torch.matmul(W, u.transpose(0,1)).transpose(0,1)  
         noise_std = torch.sqrt(sigma2) * torch.ones(D)
         # (each dimension independent)
         obs_dist = dist.Independent(dist.Normal(loc, noise_std), 1)
         pyro.sample("obs", obs_dist, obs=X_batch)


def guide(X):
    N, D = X.shape
    u_loc_full = pyro.param("u_loc", torch.zeros(N, q))
    u_scale_full = pyro.param("u_scale", torch.ones(N, q), constraint=constraints.positive)
    with pyro.plate("data", size=N, subsample_size=batch_size) as ind:
         pyro.sample("u", dist.Normal(u_loc_full[ind], u_scale_full[ind]).to_event(1))

pyro.clear_param_store()
optimizer = optim.Adam({"lr": 1e-3})
svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

num_iterations = 3000
losses = []
for it in range(num_iterations):
    loss = svi.step(X)
    losses.append(loss)
    if it % 500 == 0:
        sigma2_val = torch.exp(pyro.param("log_sigma2")).item()
        print(f"Iteration {it:4d}, Loss: {loss:.2f}, sigma^2: {sigma2_val:.4f}")

mu_learned = pyro.param("mu").detach().numpy()
W_learned = pyro.param("W").detach().numpy()
sigma2_learned = torch.exp(pyro.param("log_sigma2")).item()
Sigma_u_learned = compute_Sigma_u(pyro.param("raw_L")).detach().numpy()

print("Learned mu shape:", mu_learned.shape)
print("Learned W shape:", W_learned.shape)
print("Learned sigma^2:", sigma2_learned)
print("Learned Σ_u:", Sigma_u_learned)

pyro.get_param_store().save("model_params_learned_latent_cov.pt")

plt.figure()
plt.plot(wn, mu_learned, label='Learned Mean Spectrum')
plt.xlabel("Wavenumber")
plt.ylabel("Absorbance")
plt.title("Learned Mean Spectrum (SVI, PPCA with u ~ N(0, Σ_u))")
plt.legend()
plt.show()

plt.figure()
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("ELBO Loss")
plt.title("SVI Loss over Iterations")
plt.show()
