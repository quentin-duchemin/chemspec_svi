import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import lognorm
from MeanField import MeanField, Encoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from torch.distributions import constraints

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


num_steps   = 50_000
lr          = 1e-4
phase1_path = "./svi/params_sparse/phase1_60k_1e4.pt"
save_path   = "./svi/params_sparse/phase2_50k_1e4.pt"
Path("./svi/params_sparse").mkdir(exist_ok=True)


ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"],     dtype=torch.float32, device=device)  # [D]
W      = torch.tensor(ppca["W"],      dtype=torch.float32, device=device)  # [D, d_x]
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]

#y_df   = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
#y_np   = y_df.values.astype(np.float32)
g_df   = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
#g_np   = g_df.values.astype(np.float32)
y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)


# train/val split (still numpy)
y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(
    y_np, g_np, test_size=0.1, random_state=42
)
# then to torch on device
y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np,   dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np,   dtype=torch.float32, device=device)
N_train, D = y_train.shape
m          = g_train.shape[1]

state = torch.load("./svi/params_sparse/50k_vlearned.pt", map_location=device)
y_mean = state["y_mean"]   # Tensor shape [1, D]
y_std  = state["y_std"]     # Tensor shape [1, D]

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
common_compounds = [c for c in g_df.columns if c in A_df.index]
A_df_aligned     = A_df.loc[common_compounds]
A = torch.tensor(A_df_aligned.values, dtype=torch.float32, device=device)  # [m,d_f]
m, d_f = A.shape


V_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
V    = torch.tensor(V_df.values, dtype=torch.float32, device=device)        # [D,d_f]


beta = torch.full((d_f,), 1e-5, dtype=torch.float32, device=device)


f_encoder = Encoder(D, d_f).to(device)
f_encoder.load_state_dict(state["f_encoder"])
theta  = state["theta"].to(device)
alpha  = state["alpha"].to(device)
nu0    = state["nu0"].to(device)
sigma0 = state["sigma0"].to(device)


#with torch.no_grad():
#    f_mu_tr, f_sigma_tr = f_encoder(y_train)
#    f_star_phase1      = torch.exp(f_mu_tr + 0.5*f_sigma_tr**2)
#    f_mu_val, f_sigma_val = f_encoder(y_val)
#    f_fixed_val           = torch.exp(f_mu_val + 0.5*f_sigma_val**2)
with torch.no_grad():
    y_tr_norm = (y_train - y_mean) / y_std
    f_mu_tr,  f_sigma_tr  = f_encoder(y_tr_norm)
    f_star_phase1       = torch.exp(f_mu_tr  + 0.5*f_sigma_tr  ** 2)

    y_val_norm = (y_val   - y_mean) / y_std
    f_mu_val, f_sigma_val = f_encoder(y_val_norm)
    f_fixed_val          = torch.exp(f_mu_val + 0.5*f_sigma_val ** 2)





vae = MeanField(D, d_f, d_x, y_mean, y_std,
                   V, A, W, mu, sigma2,
                   nu0, sigma0, theta, alpha, beta).to(device)



for p in vae.f_encoder.parameters():
    p.requires_grad_(False)
pyro.module("f_encoder", vae.f_encoder)

def model_phase2(y, g):
    N = y.size(0)
    V = pyro.param("V", vae.V, constraint=constraints.positive)
    with pyro.plate("data", N):
        x = pyro.sample("x", dist.Normal(
            torch.zeros(N, d_x, device=device),
            torch.ones(N,  d_x, device=device)
        ).to_event(1))
        # use fixed f*
        mean_y = vae.mu + x @ vae.W.T + f_star_phase1 @ V.T
        pyro.sample("y", dist.Normal(mean_y, vae.sigma2.sqrt()).to_event(1), obs=y)

def guide_phase2(y, g):
    y_norm = (y - y_mean) / y_std
    x_mu, x_std = vae.x_encoder(y_norm)
    with pyro.plate("data", y.size(0)):
        pyro.sample("x", dist.Normal(x_mu, x_std).to_event(1))

pyro.clear_param_store()
svi = SVI(model_phase2, guide_phase2, Adam({"lr": lr}), loss=Trace_ELBO())

val_mses = []
print("\nTraining Phase 2 (V & x-encoder)…")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)
    if step % 500 == 0:
        with torch.no_grad():
            yv_norm = (y_val - y_mean) / y_std
            x_mu_v, _ = vae.x_encoder(yv_norm)
            recon_v   = mu + x_mu_v @ W.T + f_fixed_val @ pyro.param("V").T
            mse_v     = ((recon_v - y_val)**2).mean().item()
        print(f"[{step:5d}] loss={loss:.2f} | val MSE={mse_v:.4e}")
        val_mses.append(mse_v)


torch.save({
    "f_encoder": f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "V":         pyro.param("V").detach().cpu(),
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu()
}, save_path)
print("Saved Phase 2 model to", save_path)

plt.figure(figsize=(6,4))
plt.plot(np.arange(len(val_mses))*250, val_mses, label="Val MSE")
plt.xlabel("Step")
plt.ylabel("MSE")
plt.title("Phase 2 Validation MSE")
plt.grid(True)
plt.tight_layout()
plt.show()
