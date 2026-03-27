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
from scipy.stats import lognorm
from MeanFieldSplineSlab import MeanFieldSplineSlab, Encoder
from torch.distributions import constraints

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_steps   = 100_000
lr          = 1e-4
phase1_path = "./svi_spline_spikeSlab/params/phase1_70k_1e4_tau1.pt"
save_path   = "./svi_spline_spikeSlab/params/phase2_100k_1e4.pt"
Path(save_path).parent.mkdir(exist_ok=True, parents=True)

ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"],     dtype=torch.float32, device=device)
W      = torch.tensor(ppca["W"],      dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]

# Load data
#y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
#g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
y_np = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0).values.astype(np.float32)
g_np = pd.read_csv("./data/larger_dataset_2/improve_mg.csv",     index_col=0).values.astype(np.float32)
y    = torch.tensor(y_np, dtype=torch.float32, device=device)
g    = torch.tensor(g_np, dtype=torch.float32, device=device)
N, D = y.shape

# Train/validation split
y_tr, y_val, g_tr, g_val = train_test_split(y_np, g_np, test_size=0.1, random_state=42)
y_train = torch.tensor(y_tr, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val, dtype=torch.float32, device=device)
g_train = torch.tensor(g_tr, dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val, dtype=torch.float32, device=device)

# Load A and V
chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
common = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common].values, dtype=torch.float32, device=device)
m, d_f = A.shape


# Safe globals for constraints
torch.serialization.add_safe_globals([constraints._Interval, constraints._Real, constraints._GreaterThan])

# Load Phase 1 encoder & norms
state     = torch.load(phase1_path, map_location=device)
f_encoder = Encoder(D, d_f).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

y_mean = state["y_mean"].to(device)
y_std  = state["y_std"].to(device)
U = state["U"].to(device)  # B-spline basis
L = U.shape[1]
M = torch.full((L, d_f), 1e-5, dtype=torch.float32, device=device)

# Recompute priors from synthetic f_est
A_pinv = torch.linalg.pinv(A)
f_est  = g @ A_pinv.T
nu_list, sigma_list = [], []
f_est_np = f_est.cpu().numpy()
for i in range(d_f):
    data = f_est_np[:,i]
    data = data[np.isfinite(data)&(data>0)]
    if len(data)<10:
        nu, sigma = 0.0, 1.0
    else:
        s,_,scale = lognorm.fit(data, floc=0)
        nu, sigma = np.log(scale), s
    nu_list.append(nu); sigma_list.append(sigma)

nu0    = torch.tensor(nu_list,  dtype=torch.float32, device=device)
sigma0 = torch.tensor(sigma_list, dtype=torch.float32, device=device)
alpha  = torch.full((m,), 1e-5,    dtype=torch.float32, device=device)
theta  = torch.full((m,), 1e-5,    dtype=torch.float32, device=device)
beta   = torch.full((d_f,), 1e-5,  dtype=torch.float32, device=device)

# Compute and redistribute f* from Phase 1
with torch.no_grad():
    y_tr_norm  = (y_train - y_mean)/y_std
    f_mu_tr, f_sigma_tr   = f_encoder(y_tr_norm)
    f_star_phase1         = torch.exp(f_mu_tr + 0.5*f_sigma_tr**2)
    y_val_norm = (y_val   - y_mean)/y_std
    f_mu_val, f_sigma_val = f_encoder(y_val_norm)
    f_fixed_val           = torch.exp(f_mu_val + 0.5*f_sigma_val**2)

def redistribute_projection(f_star, A):
    AAT_inv   = torch.linalg.pinv(A@A.T)
    projector = A.T @ AAT_inv @ A
    return f_star @ projector.T

f_star_redist = f_star_phase1 #redistribute_projection(f_star_phase1, A)
f_fixed_val   = f_fixed_val #redistribute_projection(f_fixed_val,   A)

# Initialize logits_z param for future Phase 3 pickup
guide_logits_z    = state["guide_logits_z"].to(device)  # [d_f]
prior_logits_z    = state["prior_logits_z"].to(device)  # [d_f]
tau       = state["tau"].to(device)             # scalar or [d_f]
temperature = state["temperature"].to(device)
## Retrain f_encoder on redistributed f*
#f_encoder.train()
#optimizer_f = torch.optim.Adam(f_encoder.parameters(), lr=1e-5)
#loss_fn = torch.nn.MSELoss()
#for epoch in range(40_000):
#    y_norm = (y_train - y_mean)/y_std
#    mu_pred, _ = f_encoder(y_norm)
#    loss = loss_fn(mu_pred, torch.log(f_star_redist + 1e-6))
#    optimizer_f.zero_grad(); loss.backward(); optimizer_f.step()
#    if epoch%500==0:
#        print(f"Epoch {epoch} | MSE={loss.item():.6f}")
#f_encoder.eval()

# Build VAE and plug in retrained f_encoder
vae = MeanFieldSplineSlab(D, d_f, d_x, y_mean, y_std, U, M, A, W, mu, sigma2, nu0, sigma0, theta, alpha, beta, prior_logits_z, temperature, guide_logits_z, tau).to(device)
vae.f_encoder.load_state_dict(f_encoder.state_dict())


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
        mean_y = vae.mu + x @ vae.W.T + f_star_redist @ V.T
        pyro.sample("y",
            dist.Normal(mean_y, vae.sigma2).to_event(1),
            obs=y
        )

def guide_phase2(y, g):
    y_norm = (y - y_mean) / y_std
    x_mu, x_sigma = vae.x_encoder(y_norm)
    with pyro.plate("data", y.shape[0]):
        pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))


svi = SVI(model_phase2, guide_phase2, Adam({"lr": lr}), loss=Trace_ELBO())

# Training loop
val_mses = []
print("Training Phase 2 (spline M fitting)…")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)
    if step % 1000 == 0:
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
    "M":         pyro.param("M").detach().cpu(),
    "U": U.cpu(),
    "temperature": temperature.cpu(),
    "tau":     tau.cpu(),
    "prior_logits_z": prior_logits_z.cpu(),
    "guide_logits_z": guide_logits_z.cpu(),
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu()
}, save_path)
print("Saved Phase 2 model to", save_path)

# Plot validation MSE curve
plt.figure(figsize=(6,4))
plt.plot(np.arange(len(val_mses))*500, val_mses)
plt.xlabel("Step")
plt.ylabel("Validation MSE")
plt.title("Phase 2 Validation MSE")
plt.grid(True)
plt.tight_layout()
plt.show()
