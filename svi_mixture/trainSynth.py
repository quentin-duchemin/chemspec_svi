
import torch
import pyro
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import lognorm
import matplotlib.pyplot as plt
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pyro import poutine
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from MeanFieldSynth import MeanField

pyro.clear_param_store()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

class LabeledDataset(Dataset):
    def __init__(self, y, g, is_clean, f_clean):
        self.y = y
        self.g = g
        self.is_clean = is_clean
        self.f_clean = f_clean

    def __len__(self):
        return self.y.shape[0]

    def __getitem__(self, idx):
        return {
            "y": self.y[idx],
            "g": self.g[idx],
            "is_clean": self.is_clean[idx],
            "f_clean": self.f_clean[idx]
        }

def log_likelihood_terms(y, g, model, guide):
    guide_trace = poutine.trace(guide).get_trace(y, g)
    model_trace = poutine.trace(poutine.replay(model, trace=guide_trace)).get_trace(y, g)
    model_trace.compute_log_prob()
    logp_y = model_trace.nodes["y"]["log_prob"].sum().item()
    logp_g = model_trace.nodes["g"]["log_prob"].sum().item()
    N, D = y.shape
    m = g.shape[1]
    return logp_y / (N * D), logp_g / (N * m)

# Parameterss
num_steps = 30_000
lr = 2e-5
samples_per_class = 100

save_path = "./svi_mixture/params_synth/30k_onlyAmbiguous_sample100_weight50.pt"
Path(save_path).parent.mkdir(exist_ok=True, parents=True)

# Load data
y_mixed = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
g_mixed = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
# Load full clean synthetic data
y_clean_full = np.load("./data/synthetic_data_1ColumnEven/synthetic_y_train.npy").astype(np.float32)
g_clean_full = np.load("./data/synthetic_data_1ColumnEven/synthetic_g_train.npy").astype(np.float32)
f_clean_full = np.load("./data/synthetic_data_1ColumnEven/synthetic_fstar_train.npy").astype(np.float32)

# Extract exactly 100 samples per subspecies
# Identify ambiguous species and their subspecies
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)

# Keep only relevant chemical species (already filtered by you later)
chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
A_df = A_df.loc[chemical_names]

# Species with contributions from multiple subspecies
ambiguous_species = A_df.index[(A_df > 0).sum(axis=1) > 1]

# Subspecies involved in ambiguous species
ambiguous_subspecies = A_df.loc[ambiguous_species].columns[(A_df.loc[ambiguous_species] > 0).any()]

# Map subspecies to column indices
subspecies_names = A_df.columns.tolist()
sub_idx_map = {name: idx for idx, name in enumerate(subspecies_names)}
target_indices = [sub_idx_map[s] for s in ambiguous_subspecies]


indices = []

for j in target_indices:
    mask = (f_clean_full[:, j] > 0) & (f_clean_full.sum(axis=1) == f_clean_full[:, j])
    class_indices = np.where(mask)[0]
    if len(class_indices) < samples_per_class:
        raise ValueError(f"Not enough clean samples for subspecies {subspecies_names[j]}")
    selected = np.random.choice(class_indices, size=samples_per_class, replace=False)
    indices.extend(selected)

# Subset clean data accordingly
y_clean = y_clean_full[indices]
g_clean = g_clean_full[indices]
f_clean = f_clean_full[indices]


y_combined = np.concatenate([y_mixed, y_clean])
g_combined = np.concatenate([g_mixed, g_clean])
d_f = f_clean.shape[1]
f_mixed = np.zeros((y_mixed.shape[0], d_f), dtype=np.float32)
f_combined = np.concatenate([f_mixed, f_clean], axis=0)

is_clean = np.concatenate([np.zeros(len(y_mixed), dtype=bool), np.ones(len(y_clean), dtype=bool)])

print("y_combined:", y_combined.shape)
print("g_combined:", g_combined.shape)
print("is_clean:", is_clean.shape)
print("f_combined:", f_combined.shape)


y_train, y_val, g_train, g_val, is_clean_train, is_clean_val, f_clean_train, f_clean_val = train_test_split(
    y_combined, g_combined, is_clean, f_combined, test_size=0.1, random_state=42
)


y_train = torch.tensor(y_train, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train, dtype=torch.float32, device=device)
f_clean_train = torch.tensor(f_clean_train, dtype=torch.float32, device=device)
is_clean_train = torch.tensor(is_clean_train, dtype=torch.bool, device=device)

y_val = torch.tensor(y_val, dtype=torch.float32, device=device)
g_val = torch.tensor(g_val, dtype=torch.float32, device=device)


ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu = torch.tensor(ppca["mu"], dtype=torch.float32, device=device)
W = torch.tensor(ppca["W"], dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x = W.shape[1]
D = y_train.shape[1]

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
common_compounds = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common_compounds].values, dtype=torch.float32, device=device)
m, d_f = A.shape

V = torch.full((D, d_f), 5e-5, dtype=torch.float32, device=device)
theta = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
alpha = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta = torch.full((d_f,), 1e-5, dtype=torch.float32, device=device)
nu0 = torch.zeros(d_f, dtype=torch.float32, device=device)
sigma0 = torch.ones(d_f, dtype=torch.float32, device=device)

y_mean = y_train.mean(dim=0, keepdim=True)
y_std = y_train.std(dim=0, keepdim=True).clamp(min=1e-6)

vae = MeanField(D, d_f, d_x, y_mean, y_std, V, A, W, mu, sigma2, nu0, sigma0, theta, alpha, beta).to(device)

optimizer = Adam({"lr": lr})
svi = SVI(vae.model, vae.guide, optimizer, loss=Trace_ELBO())

dataset = LabeledDataset(y_train, g_train, is_clean_train, f_clean_train)
dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

nu0_hist, alpha_hist, theta_hist, steps = [], [], [], []
beta_steps, beta_hist, val_mses_y, val_mses_g = [], [], [], []

print("Training with supervised + mixed data...")
for step in range(num_steps):
    for batch in dataloader:
        y_batch = batch["y"]
        g_batch = batch["g"]
        is_clean_batch = batch["is_clean"]
        f_clean_batch = batch["f_clean"]
        loss = svi.step(y_batch, g_batch, is_clean=is_clean_batch, f_clean=f_clean_batch)

    if step % 200 == 0:
        normalized_loss = loss / (y_train.numel() + g_train.numel() * (D / m))
        beta_val = pyro.param("beta").detach()
        print(f"[{step:6d}] loss={normalized_loss:.4f}  beta mean={beta_val.mean():.2e}")

        nu0_hist.append(pyro.param("nu0").detach().cpu().numpy())
        alpha_hist.append(pyro.param("alpha").detach().cpu().numpy())
        theta_hist.append(pyro.param("theta").detach().cpu().numpy())
        steps.append(step)

        with torch.no_grad():
            y_norm = (y_val - y_mean) / y_std
            x_mu, _ = vae.x_encoder(y_norm)
            f_mu, f_s = vae.f_encoder(y_norm)
            f_star_val = torch.exp(f_mu + 0.5 * f_s ** 2)
            recon_y = vae.mu + x_mu @ vae.W.T + f_star_val @ pyro.param("V").T
            g_pred_val = f_star_val @ vae.A.T

            val_mse_y = ((recon_y - y_val)**2).mean().item()
            val_mse_g = ((g_pred_val - g_val)**2).mean().item()
            logp_y_avg, logp_g_avg = log_likelihood_terms(y_val, g_val, vae.model, vae.guide)
            #print("Max deviation from true f_clean:", (f_star_val.cpu() - f_clean).abs().max())


    

        print(f"         val MSE y = {val_mse_y:.7f},   g = {val_mse_g:.7f}")
        print(f"         log p(y) per element = {logp_y_avg:.7f}")
        print(f"         log p(g) per element = {logp_g_avg:.7f}")

        beta_steps.append(step)
        beta_hist.append(beta_val.cpu().clone())
        val_mses_y.append(val_mse_y)
        val_mses_g.append(val_mse_g)

# Save model
torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "theta": pyro.param("theta").detach().cpu(),
    "alpha": pyro.param("alpha").detach().cpu(),
    "nu0": pyro.param("nu0").detach().cpu(),
    "sigma0": pyro.param("sigma0").detach().cpu(),
    "beta": pyro.param("beta").detach().cpu(),
    "V": pyro.param("V").detach().cpu(),
    "y_mean": y_mean.cpu(),
    "y_std": y_std.cpu()
}, save_path)
print("Model saved to:", save_path)