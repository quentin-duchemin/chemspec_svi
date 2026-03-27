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
from scipy.interpolate import BSpline
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torch.distributions import constraints
from MeanFieldSpline import MeanFieldSpline  # your VAE class

torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_steps    = 80_000
log_interval = 2000
lr           = 2e-4
save_dir     = "./svi_spline/params_real"
save_path    = os.path.join(save_dir, "phase1_80k_2e4.pt")
Path(save_dir).mkdir(exist_ok=True, parents=True)

ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"], dtype=torch.float32, device=device)
W      = torch.tensor(ppca["W"], dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]

chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]

# Synthetic y, but real axis from CSV
#y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
#y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
## Synthetic g
#g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
#g_df = pd.DataFrame(g_np, columns=chemical_names)

y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
g_np = g_df.values.astype(np.float32)
y_np = y_df.values.astype(np.float32)

y = torch.tensor(y_np, dtype=torch.float32, device=device)
g = torch.tensor(g_df.values.astype(np.float32), dtype=torch.float32, device=device)
N, D = y.shape
m    = g.shape[1]

wavelengths = y_df.columns.astype(float).values

y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(
    y_np, g_np, test_size=0.1, random_state=42
)
y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np, dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np, dtype=torch.float32, device=device)

y_mean = y_train.mean(dim=0, keepdim=True)
y_std  = y_train.std(dim=0, keepdim=True).clamp(min=1e-6)

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
A_df_aligned = A_df.loc[[c for c in chemical_names if c in A_df.index]]
A = torch.tensor(A_df_aligned.values, dtype=torch.float32, device=device)
d_f = A.shape[1]


def generate_bspline_basis(wavelengths, num_knots=250, degree=3):
    wl_min, wl_max = wavelengths[0], wavelengths[-1]
    interior = np.linspace(wl_min, wl_max, num_knots)
    #if random:: 
    #n_dense = int(num_knots * 0.5)
    #n_sparse = num_knots - n_dense
    #
    #split_point = wl_min + 0.33 * (wl_max - wl_min)
    #dense_knots = np.random.uniform(wl_min, split_point, n_dense)
    #sparse_knots = np.random.uniform(split_point, wl_max, n_sparse)
    #interior = np.concatenate([dense_knots, sparse_knots])
    #knots = np.concatenate([
    #    np.repeat(wavelengths[0], degree),
    #    interior,
    #    np.repeat(wavelengths[-1], degree)
    #])
    knots = np.concatenate([
        np.repeat(wl_min, degree),
        interior,
        np.repeat(wl_max, degree)
    ])
    L = len(knots) - degree - 1
    U = np.zeros((len(wavelengths), L), dtype=np.float32)
    for i in range(L):
        coeffs = np.zeros(L); coeffs[i] = 1.0
        U[:, i] = BSpline(knots, coeffs, degree)(wavelengths)
    return U, knots

U_np, _ = generate_bspline_basis(wavelengths, num_knots=250)

U = torch.tensor(U_np, dtype=torch.float32, device=device)  # [D, L]
# normalize each basis function to unit L2 norm (so M scales are comparable)
U = U / U.norm(p=2, dim=0, keepdim=True)

D, L = U.shape

M = torch.rand(L, d_f, dtype=torch.float32, device=device) * 1e-3

theta = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
alpha = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta  = torch.full((d_f,),1e-5, dtype=torch.float32, device=device)

A_pinv = torch.linalg.pinv(A)
f_est  = (g_train @ A_pinv.T).cpu().numpy()
nu0_list, sigma0_list = [], []
for i in range(d_f):
    arr = f_est[:, i]
    arr = arr[np.isfinite(arr) & (arr>0)]
    if len(arr) < 10:
        nu0_list.append(0.0); sigma0_list.append(1.0)
    else:
        s, _, scale = lognorm.fit(arr, floc=0)
        nu0_list.append(np.log(scale)); sigma0_list.append(s)
nu0    = torch.tensor(nu0_list,  dtype=torch.float32, device=device)
sigma0 = torch.tensor(sigma0_list,dtype=torch.float32, device=device)

pyro.clear_param_store()

vae = MeanFieldSpline(
    D, d_f, d_x,
    y_mean.to(device), y_std.to(device),
    U, M, A, W, mu, sigma2,
    nu0, sigma0, theta, alpha, beta
).to(device)
#shape check
with torch.no_grad():
    f_mu_test, _ = vae.f_encoder((y - y_mean)/y_std)
    print("f_encoder output shape:", f_mu_test.shape)

def model_phase1(y, g):
    with pyro.plate("data", y.shape[0]):
        f = pyro.sample("f", dist.LogNormal(
            nu0.expand(y.size(0), -1),
            sigma0.expand(y.size(0), -1)
        ).to_event(1))
        Af = f @ A.T
        g_var = theta + alpha * Af.pow(2)
        pyro.sample("g",
            dist.Normal(Af, g_var.sqrt()).to_event(1),
            obs=g
        )

def guide_phase1(y, g):
    y_norm = (y - y_mean) / y_std
    f_mu, f_sigma = vae.f_encoder(y_norm)
    f_mu    = f_mu.clamp(min=-10.0, max=20.0)
    f_sigma = f_sigma.clamp(min=1e-3, max=5.0)
    with pyro.plate("data", y.size(0)):
        pyro.sample("f",
            dist.LogNormal(f_mu, f_sigma).to_event(1)
        )

optimizer = Adam({"lr": lr})
svi       = SVI(model_phase1, guide_phase1, optimizer, loss=Trace_ELBO())

print("Training Phase 1 (theta & alpha)…")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)
    if step % log_interval == 0:
        val_fmu, val_fsig = vae.f_encoder((y_val - y_mean)/y_std)
        f_val = torch.exp(val_fmu + 0.5*val_fsig**2)
        val_mse = ((f_val @ A.T - g_val)**2).mean().item()
        print(f"[{step:6d}] loss={loss/(N*m):.4f}, val MSE={val_mse:.4e}")

torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "U":          U.cpu(),
    "y_mean":     y_mean.cpu(),
    "y_std":      y_std.cpu()
}, save_path)
print("Saved Phase1 spline params to", save_path)
