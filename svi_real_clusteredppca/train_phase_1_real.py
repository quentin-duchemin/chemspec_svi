import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import lognorm
from MeanFieldReal import Encoder, MeanFieldReal
from torch.distributions import constraints
import matplotlib.pyplot as plt

torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])

num_steps    = 150_000
log_interval = 500
lr           = 1e-4
save_path    = "./svi_real/params_real/phase1_fencoder.pt"
Path(save_path).parent.mkdir(parents=True, exist_ok=True)

y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
y_np = y_df.values.astype(np.float32)
g_np = g_df.values.astype(np.float32)

print("Number of NaN in G (pre):", np.isnan(g_np).sum())
g_np[g_np < 0] = np.nan
print("Number of NaN in G (after <0 filter):", np.isnan(g_np).sum())

g_mask_np = np.isfinite(g_np)
g = torch.tensor(np.nan_to_num(g_np, nan=0.0), dtype=torch.float32)
g_mask = torch.tensor(g_mask_np, dtype=torch.bool)
y = torch.tensor(y_np, dtype=torch.float32)
sample_cluster_names = y_df.index.tolist()
chemical_names = g_df.columns.tolist()

# Load clustered PPCA
ppca = np.load("./ppca/saved_parameters_clustered/ppca_parameters_clustered.npz")

mu = torch.tensor(ppca["mu"], dtype=torch.float32)
W_dict = {k.split("W_")[1]: torch.tensor(v, dtype=torch.float32) for k, v in ppca.items() if k.startswith("W_")}
sigma2_dict = {k.split("sigma2_")[1]: float(v) for k, v in ppca.items() if k.startswith("sigma2_")}
clusters = ppca["clusters"].astype(str).tolist()

mu = torch.tensor(ppca["mu"], dtype=torch.float32)
D = y.shape[1]

A = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32).values
A = torch.tensor(A, dtype=torch.float32)  # [m, d_f]
m, d_f = A.shape
d_x = 9

# prior to f*
A_pinv_np = torch.linalg.pinv(A).numpy()
f_est_np = np.nan_to_num(g_np @ A_pinv_np.T)
nu_list, sigma_list = [], []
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

nu0 = torch.tensor(nu_list, dtype=torch.float32)
sigma0 = torch.tensor(sigma_list, dtype=torch.float32)


V = torch.full((D, d_f), 1e-4)
theta = torch.full((m,), 1e-5)
alpha = torch.full((m,), 1e-5)
beta = torch.full((d_f,), 1e-5)
sigma2 = torch.tensor(1.0)


cluster_map = [name for name in y_df.index.tolist()]  # Assumes index holds the filter label like 'MTL_248'

pyro.clear_param_store()
vae = MeanFieldReal(
    cluster_map=cluster_map,
    D=D, d_f=d_f, d_x=d_x,
    V_init=V, A=A,
    W_dict=W_dict, sigma2_dict=sigma2_dict,
    mu=mu, nu0=nu0, sigma0=sigma0,
    theta_init=theta, alpha_init=alpha, beta_init=beta
)

# Freeze all but f_encoder, reinit theta, alpha in model
for name, param in vae.named_parameters():
    if "f_encoder" not in name:
        param.requires_grad = False

def model_phase1(y, g):
    theta = pyro.param("theta", vae.theta, constraint=constraints.positive)
    alpha = pyro.param("alpha", vae.alpha, constraint=constraints.positive)
    with pyro.plate("data", y.shape[0]):
        f = pyro.sample("f", dist.LogNormal(nu0.expand(y.shape[0], -1),
                                            sigma0.expand(y.shape[0], -1)).to_event(1))
        Af = f @ A.T
        g_var = theta + alpha * (Af ** 2)
        #pyro.sample("g", dist.Normal(Af, g_var.sqrt()).mask(g_mask).to_event(1), obs=g) #-> mask if there are obvious outliers
        pyro.sample("g", dist.Normal(Af, g_var.sqrt()).to_event(1), obs=g)
def guide_phase1(y, g):
    f_mu, f_sigma = vae.f_encoder(y)
    with pyro.plate("data", y.shape[0]):
        pyro.sample("f", dist.LogNormal(f_mu, f_sigma).to_event(1))

optimizer = Adam({"lr": lr})
svi = SVI(model_phase1, guide_phase1, optimizer, loss=Trace_ELBO())

steps, theta_hist, alpha_hist = [], [], []
print("Training Phase 1 (f_encoder, theta, alpha)...")
for step in range(num_steps):
    loss = svi.step(y, g)
    if step % log_interval == 0:
        norm = loss / (y.numel() + g.numel())
        theta_val = pyro.param("theta").detach().cpu()
        alpha_val = pyro.param("alpha").detach().cpu()
        theta_hist.append(theta_val)
        alpha_hist.append(alpha_val)
        steps.append(step)
        print(f"[{step:5d}] Loss: {loss:.2f} | Norm: {norm:.4f} | "
              f"Theta μ={theta_val.mean():.2e}, Alpha μ={alpha_val.mean():.2e}")

torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "param_store": pyro.get_param_store().get_state(),
    "theta": pyro.param("theta").detach(),
    "alpha": pyro.param("alpha").detach()
}, save_path)
print(f"Saved Phase 1 model to {save_path}")

# plot theta and alpha trend
theta_hist = torch.stack(theta_hist).numpy()
alpha_hist = torch.stack(alpha_hist).numpy()
steps = np.array(steps)

plt.figure(figsize=(8, 4))
for i, name in enumerate(chemical_names):
    plt.plot(steps, theta_hist[:, i], label=name)
plt.title("Theta Trajectory"); plt.xlabel("Steps"); plt.ylabel("Theta"); plt.grid(True)
plt.legend(ncol=3, fontsize="small"); plt.tight_layout(); plt.show()

plt.figure(figsize=(8, 4))
for i, name in enumerate(chemical_names):
    plt.plot(steps, alpha_hist[:, i], label=name)
plt.title("Alpha Trajectory"); plt.xlabel("Steps"); plt.ylabel("Alpha"); plt.grid(True)
plt.legend(ncol=3, fontsize="small"); plt.tight_layout(); plt.show()
