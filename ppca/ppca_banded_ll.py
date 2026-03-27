import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.optim as optim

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

##

#B_ij = {simga² if i = j, sigma²*r if ¦i - j¦ = 1, 0 otherwise} 
#enforce sigma² > 0 by parameterizint sigma² = exp(log(sigma²)) and ¦r¦ < 1 (r = tanh(r_raw))
#z~N(mu, WWt + B) where W = D x q (q == latent dimension)

##

# initialize model parameters
mu = torch.nn.Parameter(torch.mean(X, dim=0))
W = torch.nn.Parameter(torch.randn(D, q) * 0.01)
log_sigma2 = torch.nn.Parameter(torch.tensor(0.0))
raw_r = torch.nn.Parameter(torch.tensor(0.0)) # tridiagonal case
log_l = torch.nn.Parameter(torch.tensor(0.0)) #exp(log_l later)

optimizer = optim.Adam([mu, W, log_sigma2, log_l], lr=1e-3)


#d x D tridiagonal noise covariance matrix B, diagonal sigma2, off-diagonals sigma2*r to test
def tri_B(D, sigma2, r):
    B = sigma2 * torch.eye(D)
    if D > 1:
        off_diag = sigma2 * r * torch.ones(D- 1)
        B += torch.diag(off_diag, diagonal=1)
        B += torch.diag(off_diag, diagonal=-1)
    return B

#B[i, j] = sigma² * exp(-¦i - j¦/l)
def decay_B(D, sigma2, l):
    #inidices from 0 to D-1
    indices = torch.arange(D, dtype=torch.float32)
    diff = torch.abs(indices.unsqueeze(0) - indices.unsqueeze(1)) #broadcasted diff
    B = sigma2 * torch.exp(-diff/l)
    return B

#loglikelihod with model z ~N (mu, WWt + B)
#ida: directly maximize the marginal log likelihood of tthe data using Adam

#chapter 2.2. Cholesky-based parametrizations (reasoning about L just taken from here)
#https://www.sciencedirect.com/science/article/pii/S2452306222000168
def log_likelihood(X, mu, W, sigma2, l):

    B = decay_B(D, sigma2, l)
    cov = W@W.t() + B #DxD
    #print(Cov.shape)
    L = torch.linalg.cholesky(cov) 
    #center data
    diff = X - mu #(N,D)

    #L y = diff^t using triangular solve
    sol = torch.linalg.solve_triangular(L, diff.t(), upper=False)
    #sum(sol²) for all samples
    quad = torch.sum(sol**2, dim=0)
    #log(det(Cov)) = 2 * sum(log(diag(L)))
    logdet = 2 * torch.sum(torch.log(torch.diag(L)))


    ll = -0.5*(logdet + quad + D * np.log(2*np.pi))
    return torch.sum(ll)


#optimize
num_epochs = 5000
losses = []
for epoch in range(num_epochs):
    optimizer.zero_grad()
    
    sigma2 = torch.exp(log_sigma2)  # sigma2 > 0
    l = torch.exp(log_l)          # l > 0
    
    ll = log_likelihood(X, mu, W, sigma2, l)
    loss = -ll  # Negative log likelihood
    
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
    
    if epoch % 500 == 0:
        print(f"Epoch {epoch:4d}, Loss: {loss.item():.2f}, sigma2: {sigma2.item():.4f}, l: {l.item():.4f}")

print("Training complete.")

#learned parameters
mu_learned = mu.detach().numpy()
sigma2_learned = torch.exp(log_sigma2).item()
l_learned = torch.exp(log_l).item()

print("Learned sigma^2:", sigma2_learned)
print("Learned ell:", l_learned)



torch.save({
    "mu": mu.detach().cpu(),
    "W": W.detach().cpu(),
    "log_sigma2": log_sigma2.detach().cpu(),
    "log_ell": log_l.detach().cpu()
}, "banded_likelihood_model_params.pt")


# learned mean spectrum
plt.figure()
plt.plot(wn, mu_learned, label='Learned Mean')
plt.xlabel("Wavenumber")
plt.ylabel("Absorbance")
plt.title("Learned Mean Spectrum (Blank Filter)")
plt.legend()
plt.show()


plt.figure()
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Negative Log Likelihood")
plt.title("Training Loss")
plt.show()