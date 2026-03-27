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

#B[i, j] = sigma² * exp(-¦i - j¦/l)
def decay_B(D, sigma2, l, bandwidth):
    #inidices from 0 to D-1
    indices = torch.arange(D, dtype=torch.float32)
    diff = torch.abs(indices.unsqueeze(0) - indices.unsqueeze(1))
    mask = (diff <= bandwidth).float()  # Only keep entries within the bandwidth
    B = sigma2 * torch.exp(-diff / l) * mask
    return B


batch_size = 20  # mini-batch size

def model(X):
    N, D = X.shape
    mu = pyro.param("mu", torch.mean(X, dim=0))
    W = pyro.param("W", 0.01 * torch.randn(D, q))
    log_sigma2 = pyro.param("log_sigma2", torch.tensor(0.0))
    log_l = pyro.param("log_l", torch.tensor(0.0))
    bandwidth = pyro.param("bandwidth", torch.tensor(70.0), constraint=constraints.positive)
    #ensure they are positive
    sigma2 = torch.exp(log_sigma2)
    l = torch.exp(log_l)
    
    epsilon = 1e-3 #neede to add some jitter as otherwise sometimes it turns to a non positive definite mattrix
    B = decay_B(D, sigma2, l, bandwidth) + epsilon * torch.eye(D)
    
    #process data in mini-batches
    with pyro.plate("data", size=N, subsample_size=batch_size) as ind:
         X_batch = X[ind]
         # sample in mini batch, to_event(1) treates the last dimension as multivaritae normal over q dimensions
         u = pyro.sample("u", dist.Normal(torch.zeros(len(ind), q), torch.ones(len(ind), q)).to_event(1))
         # model means mu + W u for u with batch size q (batch matrix multpilication)
         mean = mu + torch.matmul(W, u.transpose(0,1)).transpose(0,1)
         # condition on the observed data using mult. var. nomral with cov matrix B 
         pyro.sample("obs", dist.MultivariateNormal(mean, covariance_matrix=B), obs=X_batch)


def guide(X):
    N, D = X.shape
    u_mean_full = pyro.param("u_mean", torch.zeros(N, q))
    u_scale_full = pyro.param("u_scale", torch.ones(N, q), constraint=constraints.positive)
    with pyro.plate("data", size=N, subsample_size=batch_size) as ind:
         pyro.sample("u", dist.Normal(u_mean_full[ind], u_scale_full[ind]).to_event(1))


pyro.clear_param_store()
optimizer = optim.Adam({"lr": 1e-4})
svi = SVI(model, guide, optimizer, loss=Trace_ELBO())

num_iterations = 3000
losses = []
for it in range(num_iterations):
    loss = svi.step(X)
    losses.append(loss)
    if it % 250 == 0:
        sigma2_val = torch.exp(pyro.param("log_sigma2")).item()
        l_val = torch.exp(pyro.param("log_l")).item()
        bandwidth_val = pyro.param("bandwidth").item()
        print(f"Iteration {it:4d}, Loss: {loss:.2f}, sigma^2: {sigma2_val:.4f}, l: {l_val:.4f}, bandwidth: {bandwidth_val:.2f}")


mu_learned = pyro.param("mu").detach().numpy()
W_learned = pyro.param("W").detach().numpy()
sigma2_learned = torch.exp(pyro.param("log_sigma2")).item()
l_learned = torch.exp(pyro.param("log_l")).item()
bandwidth_learned = pyro.param("bandwidth").item()
B_learned = decay_B(D, sigma2_learned, l_learned, bandwidth_learned).detach().numpy()



pyro.get_param_store().save("model_params.pt")



print("Learned mu shape:", mu_learned.shape)
print("Learned W shape:", W_learned.shape)
print("Learned sigma^2:", sigma2_learned)
print("Learned l:", l_learned)
print("Learned bandwidth:", bandwidth_learned)

plt.figure()
plt.plot(wn, mu_learned, label='Learned Mean')
plt.xlabel("Wavenumber")
plt.ylabel("Absorbance")
plt.title("Learned Mean Spectrum (Blank Filter)")
plt.legend()
plt.show()

plt.figure()
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("ELBO Loss")
plt.title("SVI Loss over Iterations")
plt.show()