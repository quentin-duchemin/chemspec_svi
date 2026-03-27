import os
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import lognorm
from MeanFieldSpline import MeanFieldSpline, Encoder  # your VAE and encoder
from scipy.interpolate import BSpline
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from torch.distributions import constraints

torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_steps = 50_000
lr = 1e-4
log_interval = 500


save_dir = "./svi_spline/params_real"
phase1_ckpt = os.path.join(save_dir, "phase1_80k_2e4.pt")
phase2_ckpt = os.path.join(save_dir, "phase2_50k_1e4.pt")
Path(save_dir).mkdir(exist_ok=True, parents=True)


ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu = torch.tensor(ppca["mu"], dtype=torch.float32, device=device)  # [D]
W = torch.tensor(ppca["W"], dtype=torch.float32, device=device)    # [D, d_x]
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x = W.shape[1]


chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]

# Load synthetic spectra & mg (or real if switched)
#y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
#g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
#
#y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
#g_df = pd.DataFrame(g_np, columns=chemical_names)

y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
g_np = g_df.values.astype(np.float32)
y_np = y_df.values.astype(np.float32)

# Train/val split
y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(
    y_np, g_np, test_size=0.1, random_state=42
)

y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np,   dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np,   dtype=torch.float32, device=device)

N_train, D = y_train.shape
m = g_train.shape[1]

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
common = [c for c in chemical_names if c in A_df.index]
A_df_aligned = A_df.loc[common]
A = torch.tensor(A_df_aligned.values, dtype=torch.float32, device=device)  # [m, d_f]
m, d_f = A.shape

state1 = torch.load(phase1_ckpt, map_location=device)
f_encoder = Encoder(D, d_f).to(device)
f_encoder.load_state_dict(state1["f_encoder"])
f_encoder.eval()
U = state1["U"].to(device)  # B-spline basis

y_mean = state1["y_mean"].to(device)  # [1, D]
y_std  = state1["y_std"].to(device)   # [1, D]

# Build VAEs initial VAE with spline M to learn
nu0    = torch.zeros(d_f, dtype=torch.float32, device=device)
sigma0 = torch.ones(d_f,  dtype=torch.float32, device=device)
theta  = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
alpha  = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta   = torch.full((d_f,),1e-5, dtype=torch.float32, device=device)
# Initialize spline coefficients M small positive
L = U.shape[1]
M_init = torch.full((L, d_f), 1e-5, dtype=torch.float32, device=device)

with torch.no_grad():
    y_tr_norm  = (y_train - y_mean) / y_std
    f_mu_tr, f_sigma_tr = f_encoder(y_tr_norm)
    f_star_train = torch.exp(f_mu_tr + 0.5 * f_sigma_tr**2)
    y_val_norm = (y_val - y_mean) / y_std
    f_mu_val, f_sigma_val = f_encoder(y_val_norm)
    f_fixed_val = torch.exp(f_mu_val + 0.5 * f_sigma_val**2)


def redistribute_projection(f_star, A):
    AAT_inv   = torch.linalg.pinv(A @ A.T)
    projector = A.T @ AAT_inv @ A
    return f_star @ projector.T

f_star_redist = redistribute_projection(f_star_train, A)
f_fixed_val   = redistribute_projection(f_fixed_val,   A)


print("\nRetraining f_encoder to match redistributed f*…")
f_encoder.train()
opt_f = torch.optim.Adam(f_encoder.parameters(), lr=1e-5)
loss_fn = torch.nn.MSELoss()

for epoch in range(70_000):
    y_norm = (y_train - y_mean) / y_std
    mu_pred, _ = f_encoder(y_norm)
    loss = loss_fn(mu_pred, torch.log(f_star_redist + 1e-6))
    opt_f.zero_grad(); loss.backward(); opt_f.step()
    if epoch % 1000 == 0:
        print(f"  Epoch {epoch:5d} | MSE={loss.item():.6f}")
f_encoder.eval()

# quick check
with torch.no_grad():
    f_mu_new, f_std_new = f_encoder((y_train - y_mean) / y_std)
    f_star_new          = torch.exp(f_mu_new + 0.5 * f_std_new**2)




vae = MeanFieldSpline(D, d_f, d_x,
                       y_mean, y_std, U, M_init, A, W, mu, sigma2,
                       nu0, sigma0, theta, alpha, beta).to(device)

W_T     = vae.W.T
sigma_y = vae.sigma2.sqrt()

# Phase 2: fit M (and x-encoder)
def model_phase2(y, g):
    N = y.shape[0]
    M = pyro.param("M", vae.M, constraint=constraints.positive)
    V = vae.U @ M  # reconstruct V from spline
    with pyro.plate("data", N):
        x = pyro.sample("x",
            dist.Normal(
                torch.zeros(N, d_x, device=device),
                torch.ones(N,  d_x, device=device)
            ).to_event(1)
        )
        mean_y = vae.mu + x @ W_T + f_star_redist @ V.T
        pyro.sample("y",
            dist.Normal(mean_y, sigma_y).to_event(1),
            obs=y
        )

def guide_phase2(y, g):
    y_norm = (y - y_mean) / y_std
    x_mu, x_sigma = vae.x_encoder(y_norm)
    with pyro.plate("data", y.shape[0]):
        pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))

pyro.clear_param_store()
optimizer = Adam({"lr": lr})
svi       = SVI(model_phase2, guide_phase2, optimizer, loss=Trace_ELBO())

val_mses = []
print("Training Phase 2 (spline M fitting)…")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)
    if step % log_interval == 0:
        norm_loss = loss / (y_train.numel())
        M_cur     = pyro.param("M").detach()
        V_cur     = U @ M_cur
        # validation MSE\ n        
        with torch.no_grad():
            x_mu_val, _ = vae.x_encoder((y_val - y_mean)/y_std)
            recon_val   = mu + x_mu_val @ W.T + f_fixed_val @ V_cur.T
            mse_val     = ((recon_val - y_val)**2).mean().item()
        val_mses.append(mse_val)
        print(f"[{step:05d}] loss={norm_loss:.4f} | Val MSE={mse_val:.6f}")

torch.save({
    "f_encoder": f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "M":         pyro.param("M").cpu(),
    "U":         U.cpu(),
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu()
}, phase2_ckpt)
print("Saved Phase 2 spline params to", phase2_ckpt)

# Plot validation curve
plt.figure(figsize=(6,4))
plt.plot(np.arange(0,len(val_mses))*log_interval, val_mses)
plt.xlabel("Step")
plt.ylabel("Validation MSE")
plt.title("Phase 2: Validation MSE over Training")
plt.grid(True)
plt.tight_layout()
plt.show()
