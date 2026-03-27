import torch
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)
blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
wn = np.array(spc.columns, dtype=float)

#check
for i in range(blanks.shape[0]):
    plt.plot(wn, blanks.iloc[i, :])
plt.ylabel("Absorbance")
plt.xlabel("Wavenumber")
plt.title("Blank Filter Spectra")
plt.show()

#X.shape = Nxwn
X = blanks.values.astype(np.float32)
X = torch.tensor(X, dtype=torch.float32)
N, D = X.shape
q = 5  # latent dimension (adjust as needed)

#initialize model parameters
mu = torch.nn.Parameter(torch.mean(X, dim=0))        
W = torch.nn.Parameter(0.01 * torch.randn(D, q))      
log_sigma2 = torch.nn.Parameter(torch.tensor(0.0))    #scalar
raw_L = torch.nn.Parameter(torch.eye(q))           

optimizer = optim.Adam([mu, W, log_sigma2, raw_L], lr=1e-3)


def compute_sigma_u(raw_L):
    """
    Given raw_L (a q x q tensor), extract its lower-triangular part,
    and enforce positive diagonals via an exponential transform.
    Returns Σ_u = L_u L_u^T.
    """
    L = torch.tril(raw_L) #lower triangular part of matrix
    diag = torch.diag(L)
    #enforce that the diagional entrirs of chol. factor L are positive -> (exp (original value diagionals))
    L = L - torch.diag(diag) + torch.diag(torch.exp(diag))
    sigma_u = L @ L.t()
    return sigma_u

#loglikelihod with model z ~N (mu, WWt + B) and sigma_u = L_u * L_ut
#ida: directly maximize the marginal log likelihood of tthe data using Adam

#chapter 2.2. Cholesky-based parametrizations (reasoning about L just taken from here)
#https://www.sciencedirect.com/science/article/pii/S2452306222000168

def log_likelihood(X, mu, W, sigma2, raw_L):

    Sigma_u = compute_sigma_u(raw_L)  # (q x q)
    cov = W @ Sigma_u @ W.t() + sigma2 * torch.eye(D) # p(z) = N(z; mu, W * sigma_u* wt + sigma² I)
    
    L_cov = torch.linalg.cholesky(cov)
    diff = X - mu  # (N x D)
    # Solve L_cov y = diff^T
    sol = torch.linalg.solve_triangular(L_cov, diff.t(), upper=False)
    quad = torch.sum(sol**2, dim=0)  # (N,)
    logdet = 2.0 * torch.sum(torch.log(torch.diag(L_cov)))
    ll = -0.5 * (logdet + quad + D * np.log(2 * np.pi))
    return torch.sum(ll)

#optimize
num_epochs = 5000
losses = []
for epoch in range(num_epochs):
    optimizer.zero_grad()
    sigma2 = torch.exp(log_sigma2)
    ll = log_likelihood(X, mu, W, sigma2, raw_L)
    loss = -ll
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    if epoch % 500 == 0:
        print(f"Epoch {epoch:4d}, Loss: {loss.item():.2f}, sigma^2: {sigma2.item():.4f}")


mu_learned = mu.detach().numpy()
W_learned = W.detach().numpy()
sigma2_learned = torch.exp(log_sigma2).item()
Sigma_u_learned = compute_sigma_u(raw_L).detach().numpy()
Cov_learned = W_learned @ Sigma_u_learned @ W_learned.T + sigma2_learned * np.eye(D)

print("Learned mu shape:", mu_learned.shape)
print("Learned W shape:", W_learned.shape)
print("Learned sigma^2:", sigma2_learned)
print("Learned Σ_u:", Sigma_u_learned)

torch.save({
    "mu": mu.detach().cpu(),
    "W": W.detach().cpu(),
    "log_sigma2": log_sigma2.detach().cpu(),
    "log_ell": raw_L.detach().cpu()
}, "learned_latent_cov_likelihood_model_params.pt")



plt.figure()
plt.plot(wn, mu_learned, label='Learned Mean Spectrum')
plt.xlabel("Wavenumber")
plt.ylabel("Absorbance")
plt.title("Learned Mean Spectrum (PPCA with u ~ N(0, Σ_u))")
plt.legend()
plt.show()

plt.figure()
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Negative Log Likelihood")
plt.title("Training Loss")
plt.show()
