import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import lognorm
from MeanField import MeanField, Encoder
from torch.distributions import constraints

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_steps   = 10_000
lr          = 2e-4
phase1_path = "./svi/params_real/phase1_40k_1e4.pt"
save_path   = "./svi/params_real/phase2_40k_2e4_noRedist.pt"
Path(save_path).parent.mkdir(exist_ok=True, parents=True)

ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"],     dtype=torch.float32, device=device)  # [D]
W      = torch.tensor(ppca["W"],      dtype=torch.float32, device=device)  # [D,d_x]
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]


y_np = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0).values.astype(np.float32)
g_np = pd.read_csv("./data/larger_dataset_2/improve_mg.csv",     index_col=0).values.astype(np.float32)
#y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
#g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
y    = torch.tensor(y_np, dtype=torch.float32, device=device)  # [N, D]
g    = torch.tensor(g_np, dtype=torch.float32, device=device)  # [N, m]
N, D = y.shape

# split
y_tr_np, y_val_np, g_tr_np, g_val_np = train_test_split(y_np, g_np, test_size=0.1, random_state=42)
y_train = torch.tensor(y_tr_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_tr_np, dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np, dtype=torch.float32, device=device)


chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
common = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common].values, dtype=torch.float32, device=device)  # [m,d_f]
m, d_f = A.shape

V_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
V    = torch.tensor(V_df.values, dtype=torch.float32, device=device)          # [D,d_f]
#V = torch.full((D, d_f), 5e-5, device=device)  # for synthetic case


torch.serialization.add_safe_globals([constraints._Interval, constraints._Real, constraints._GreaterThan])
state     = torch.load(phase1_path, map_location=device)
f_encoder = Encoder(D, d_f).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

#theta  = state["theta"].to(device)
#alpha  = state["alpha"].to(device)
#nu0    = state["nu0"].to(device)
#sigma0 = state["sigma0"].to(device)

A_pinv = torch.linalg.pinv(A)  # Shape: [16 × 9]
f_est = g @ A_pinv.T  # Shape: [N × 16]
nu_list, sigma_list = [], []
f_est_np = f_est.cpu().numpy()
for i in range(d_f):
    data = f_est_np[:, i]
    data = data[np.isfinite(data) & (data > 0)]
    if len(data) < 10:
        nu, sigma = 0.0, 1.0
    else:
        s, _, scale = lognorm.fit(data, floc=0)
        nu, sigma = np.log(scale), s
    nu_list.append(nu)
    sigma_list.append(sigma)

nu0 = torch.tensor(nu_list, dtype=torch.float32, device=device)
sigma0 = torch.tensor(sigma_list, dtype=torch.float32,device=device)

#nu0    = torch.zeros(d_f, dtype=torch.float32, device=device)
#sigma0 = torch.ones(d_f,  dtype=torch.float32, device=device)
#theta  = torch.full((m,), 0.0033435798, dtype=torch.float32, device=device)
alpha  = torch.full((m,), 1e-5,      dtype=torch.float32, device=device)
theta = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta   = torch.full((d_f,), 1e-5,        dtype=torch.float32, device=device)

y_mean = state["y_mean"].to(device)
y_std  = state["y_std"].to(device)


with torch.no_grad():
    y_tr_norm  = (y_train - y_mean) / y_std
    y_val_norm = (y_val   - y_mean) / y_std

    f_mu_tr, f_std_tr   = f_encoder(y_tr_norm)
    f_star_phase1       = torch.exp(f_mu_tr + 0.5 * f_std_tr**2)

    f_mu_val, f_std_val = f_encoder(y_val_norm)
    f_fixed_val         = torch.exp(f_mu_val + 0.5 * f_std_val**2)


"""

Redistribute f* using the A matrix weights (not normalizing)
Take for each compound the f_star value with highest mean as the correct f_star for that compound
Redistribute the other f* values using A matrix weights.
Redistribute f* values across subspecies using A matrix weights.

verbose: bool to print or not for debugging
"""
def redistribute_f_star(f_star_tensor, A_df_full, verbose=True):

    print("Starting redistribution of f_star based on A structure")
    f_star_corrected = f_star_tensor.clone()

    species_to_idx = {name: idx for idx, name in enumerate(A_df_full.columns)}
    compound_to_subs_indices = {
        compound: [species_to_idx[spec] for spec in A_df_full.columns if A_df_full.loc[compound, spec] > 0]
        for compound in A_df_full.index
    }

    for compound, subs_indices in compound_to_subs_indices.items():
        if len(subs_indices) == 1:
            idx = subs_indices[0]
            f_mean = f_star_tensor[:, idx].mean().item()
            if verbose:
                print(f"Skipping '{compound}' (only one subspecies: {A_df_full.columns[idx]}) → f* mean = {f_mean:.4f}")
            continue

        # Compute means of f* for all contributing subspecies
        means = [f_star_tensor[:, idx].mean().item() for idx in subs_indices]
        best_idx = subs_indices[np.argmax(means)]
        best_col = A_df_full.columns[best_idx]
        ref_weight = A_df_full.loc[compound, best_col]

        if verbose:
            print(f"\nRedistributing for compound '{compound}':")
            print(f"  - Subspecies indices: {subs_indices}")
            print(f"  - Means: {[f'{m:.4f}' for m in means]}")
            print(f"  Reference: {best_col} (idx={best_idx}, mean={means[np.argmax(means)]:.4f})")

        for target_idx in subs_indices:
            if target_idx == best_idx:
                continue  # skip the reference

            target_col = A_df_full.columns[target_idx]
            target_weight = A_df_full.loc[compound, target_col]

            if target_weight == 0 or ref_weight == 0:
                continue

            scale = target_weight / ref_weight
            f_star_corrected[:, target_idx] = f_star_tensor[:, best_idx] * scale
            
    return f_star_corrected

def redistribute_projection(f_star, A):
    AAT_inv   = torch.linalg.pinv(A @ A.T)
    projector = A.T @ AAT_inv @ A
    return f_star @ projector.T

f_star_redist = f_star_phase1#redistribute_projection(f_star_phase1, A)
f_fixed_val   = f_fixed_val  #redistribute_projection(f_fixed_val,   A)


print("\nRetraining f_encoder to match redistributed f*…")
f_encoder.train()
opt_f = torch.optim.Adam(f_encoder.parameters(), lr=1e-5)
loss_fn = torch.nn.MSELoss()

for epoch in range(40_000):
    y_norm = (y_train - y_mean) / y_std
    mu_pred, _ = f_encoder(y_norm)
    loss = loss_fn(mu_pred, torch.log(f_star_redist + 1e-6))
    opt_f.zero_grad(); loss.backward(); opt_f.step()
    if epoch % 500 == 0:
        print(f"  Epoch {epoch:5d} | MSE={loss.item():.6f}")
f_encoder.eval()

# quick check
with torch.no_grad():
    f_mu_new, f_std_new = f_encoder((y_train - y_mean) / y_std)
    f_star_new          = torch.exp(f_mu_new + 0.5 * f_std_new**2)

#infer V & x-encoder
vae = MeanField(
    D=y_train.shape[1], d_f=d_f, d_x=d_x, y_mean=y_mean, y_std=y_std,
    V_init=V, A=A, W=W, mu=mu, sigma2=sigma2,
    nu0=nu0, sigma0=sigma0,
    theta_init=theta, alpha_init=alpha, beta_init=beta
).to(device)
# plug in our retrained f_encoder
vae.f_encoder.load_state_dict(f_encoder.state_dict())

def model_phase2(y, g):
    N = y.size(0)
    V = pyro.param("V", vae.V, constraint=constraints.positive)
    with pyro.plate("data", N):
        x = pyro.sample("x", dist.Normal(
            torch.zeros(N, d_x, device=device),
            torch.ones(N,  d_x, device=device)
        ).to_event(1))
        # use fixed f*
        mean_y = vae.mu + x @ vae.W.T + f_star_redist @ V.T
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
