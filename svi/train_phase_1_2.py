import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import lognorm
from svi.MeanField import MeanFieldVAE, Encoder
from torch.distributions import constraints
from sklearn.model_selection import train_test_split

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_steps    = 150_000
log_interval = 2000
lr           = 2e-4
save_path    = "./svi/params_sparse/phase1_2_150k.pt"
phase1_1_path = "./svi/params_sparse/FEncoderNuSig_150k_2e4_yNorm.pt"
Path(save_path).parent.mkdir(exist_ok=True, parents=True)


ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"], dtype=torch.float32, device=device)     # [D]
W      = torch.tensor(ppca["W"], dtype=torch.float32, device=device)      # [D, d_x]
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]


chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
#y_np = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False).values.astype(np.float32)
#g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
#g_np = g_df.values.astype(np.float32)
y    = torch.tensor(y_np, dtype=torch.float32, device=device)  # [N, D]
g    = torch.tensor(g_np, dtype=torch.float32, device=device)  # [N, m]
N, D = y.shape
m    = g.shape[1]

y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(
    y_np, g_np, test_size=0.1, random_state=42
)
y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np, dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np, dtype=torch.float32, device=device)




A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
common = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common].values, dtype=torch.float32, device=device)  # [m, d_f]
d_f = A.shape[1]


V_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
V    = torch.tensor(V_df.values, dtype=torch.float32, device=device)  # [D, d_f]


#theta  = torch.full((m,), 0.0033435798, dtype=torch.float32, device=device)
alpha  = torch.full((m,), 1e-5,      dtype=torch.float32, device=device)
theta = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta   = torch.full((d_f,), 1e-5,        dtype=torch.float32, device=device)

from torch.distributions import constraints
torch.serialization.add_safe_globals([
    constraints._Interval,
    constraints._Real,
    constraints._GreaterThan
])
state = torch.load(phase1_1_path, map_location=device)
f_encoder = Encoder(D, d_f)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()
nu0 = state["nu0"]
sigma0 = state["sigma0"]
beta    = torch.full((d_f,), 1e-5) # heteroskedastic scale per latent source -> change dim to d_f

vae = MeanFieldVAE(D, d_f, d_x,
                   V, A, W, mu, sigma2,
                   nu0, sigma0, theta, alpha, beta).to(device)
y_mean = state["y_mean"].to(device)
y_std  = state["y_std"].to(device)
#freze for phase 1.2
for p in vae.f_encoder.parameters():
    p.requires_grad_(False)
pyro.module("f_encoder", vae.f_encoder) 


def model_phase1(y, g):
    theta  = pyro.param("theta",  vae.theta,  constraint=constraints.positive)
    alpha  = pyro.param("alpha",  vae.alpha,  constraint=constraints.positive)
    with pyro.plate("data", y.size(0)):
        f = pyro.sample("f",
            dist.LogNormal(nu0.expand(y.size(0), -1),
                           sigma0.expand(y.size(0), -1)).to_event(1))
        Af    = f @ A.T
        g_var = theta + alpha * Af.pow(2)
        pyro.sample("g",
            dist.Normal(Af, g_var.sqrt()).to_event(1),
            obs=g)


def guide_phase1(y, g):
    y_norm = (y - y_mean) / y_std
    f_mu, f_sigma = vae.f_encoder(y_norm)
    f_mu    = f_mu.clamp(min=-10.0, max=+20.0)
    f_sigma = f_sigma.clamp(min=1e-3,   max=5.0)
    with pyro.plate("data", y.size(0)):
        pyro.sample("f", dist.LogNormal(f_mu, f_sigma).to_event(1))

theta_hist = []
alpha_hist = []
steps = []

optimizer = Adam({"lr": lr})
svi       = SVI(model_phase1, guide_phase1, optimizer, loss=Trace_ELBO())


print("Training Phase 1.2 …")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)
    if step % log_interval == 0:
        # grab current params
        theta_t = pyro.param("theta").detach().cpu().numpy()
        alpha_t = pyro.param("alpha").detach().cpu().numpy()
        steps.append(step)
        theta_hist.append(theta_t)
        alpha_hist.append(alpha_t)

        with torch.no_grad():
            #f_mu_val, f_sigma_val = vae.f_encoder(y_val)
            f_mu_val, f_sigma_val = vae.f_encoder((y_val - y_mean)/y_std)
            f_val   = torch.exp(f_mu_val + 0.5*f_sigma_val**2)
            g_pred  = f_val @ A.T
            val_mse = ((g_pred - g_val)**2).mean().item()

        print(f"[{step:6d}] loss={loss/(N*m):.4f}, val MSE={val_mse:.4e}")


steps = np.array(steps)
theta_hist = np.stack(theta_hist)  # shape [n_logs, m]
alpha_hist = np.stack(alpha_hist)

# Theta trajectories
plt.figure(figsize=(10, 4))
for i,name in enumerate(chemical_names):
    plt.plot(steps, theta_hist[:,i], label=name)
plt.xlabel("Step")
plt.ylabel("theta value")
plt.title("Phase1.2: theta trajectories per compound")
plt.legend(ncol=3, fontsize="small")
plt.grid(True)
plt.tight_layout()
plt.show()

# Alpha trajectories
plt.figure(figsize=(10, 4))
for i,name in enumerate(chemical_names):
    plt.plot(steps, alpha_hist[:,i], label=name)
plt.xlabel("Step")
plt.ylabel("alpha value")
plt.title("Phase1.2: alpha trajectories per compound")
plt.legend(ncol=3, fontsize="small")
plt.grid(True)
plt.tight_layout()
plt.show()


torch.save({
    "f_encoder": f_encoder.state_dict(),
    #"param_store": pyro.get_param_store().get_state(),
    "theta": pyro.get_param_store()["theta"].detach().clone(),
    "alpha": pyro.get_param_store()["alpha"].detach().clone(),
    "nu0": nu0,
    "sigma0": sigma0, 
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu()
}, save_path)
print("Model saved to", save_path)