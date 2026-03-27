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

from torch.distributions import constraints
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan
])


num_steps = 25000
lr = 5e-4
phase1_path = "./svi_real/params_real/phase1_fencoder_clustered.pt"
save_path = "./svi_real/params_real/phase2_V_clustered.pt"
Path(save_path).parent.mkdir(parents=True, exist_ok=True)

y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
y_np = y_df.values.astype(np.float32)
g_np = g_df.values.astype(np.float32)

# clean from outliers (for future work) and generate masks
g_np[g_np < 0] = np.nan
g_mask_np = np.isfinite(g_np)
g = torch.tensor(np.nan_to_num(g_np, nan=0.0), dtype=torch.float32)
g_mask = torch.tensor(g_mask_np, dtype=torch.bool)
y = torch.tensor(y_np, dtype=torch.float32)
sample_cluster_names = y_df.index.tolist()
chemical_names = g_df.columns.tolist()

# PPCA 
ppca = np.load("./ppca/saved_parameters_clustered/ppca_parameters_clustered.npz")
#cluster_map = y_df.index.tolist()  # assumes filter type is index like "MTL_248"
#cluster_map = [f"MTL_{idx}" for idx in y_df.index.tolist()]
# Extract numeric cluster ID and reformat
cluster_map = [f"MTL_{''.join(filter(str.isdigit, str(idx)))}" for idx in y_df.index.tolist()]

mu = torch.tensor(ppca["mu"], dtype=torch.float32)
W_dict = {k.split("W_")[1]: torch.tensor(v, dtype=torch.float32) for k, v in ppca.items() if k.startswith("W_")}
sigma2_dict = {k.split("sigma2_")[1]: float(v) for k, v in ppca.items() if k.startswith("sigma2_")}
clusters = ppca["clusters"].astype(str).tolist()

D = y.shape[1]


A = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32).values
A = torch.tensor(A, dtype=torch.float32)  # [m, d_f]
m, d_f = A.shape
d_x = 9  # fixed x latent dim

# phase 1
state = torch.load(phase1_path, map_location="cpu")
f_encoder = Encoder(D, d_f)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()
theta = state["theta"]
alpha = state["alpha"]

with torch.no_grad():
    f_mu_fixed, _ = f_encoder(y)
    f_fixed = torch.exp(f_mu_fixed)

# priors to f*, maybe update after phase 1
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

V = torch.full((D, d_f), 5e-5)
beta = torch.full((d_f,), 1e-5)
sigma2 = torch.tensor(1.0)
vae = MeanFieldReal(
    cluster_map=cluster_map,
    D=D, d_f=d_f, d_x=d_x,
    V_init=V, A=A,
    W_dict=W_dict, sigma2_dict=sigma2_dict,
    mu=mu, nu0=nu0, sigma0=sigma0,
    theta_init=theta, alpha_init=alpha, beta_init=beta
)

vae.theta.requires_grad = False
vae.alpha.requires_grad = False

# for x_encoder + V
# Precompute once BEFORE training
W_tensor = torch.stack([vae.W_dict[c] for c in vae.cluster_map])  # [N, D, d_x]
sigma2_tensor = torch.tensor([vae.sigma2_dict[c] for c in vae.cluster_map])  # [N]


def model_phase2(y, g, W_tensor, sigma2_tensor):
    N = y.shape[0]
    V = pyro.param("V", vae.V, constraint=constraints.positive)
    with pyro.plate("data", N):
        x = pyro.sample("x", dist.Normal(torch.zeros(N, d_x), torch.ones(N, d_x)).to_event(1))
        recon_x = torch.bmm(W_tensor, x.unsqueeze(2)).squeeze(2)  # [N, D]
        mean_y = vae.mu + recon_x + f_fixed @ V.T
        pyro.sample("y", dist.Normal(mean_y, sigma2_tensor.view(-1, 1).sqrt()).to_event(1), obs=y)

def guide_phase2(y, g, W_tensor, sigma2_tensor):
    x_mu, x_sigma = vae.x_encoder(y)
    with pyro.plate("data", y.shape[0]):
        pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))


pyro.clear_param_store()
optimizer = Adam({"lr": lr})
svi = SVI(model_phase2, guide_phase2, optimizer, loss=Trace_ELBO())

print("Training Phase 2 (x_encoder + V, fixed f*)...")
for step in range(num_steps):
    loss = svi.step(y, g, W_tensor, sigma2_tensor)
    if step % 200 == 0:
        norm_loss = loss / (y.numel() + g.numel())
        V_val = pyro.param("V")
        print(f"[{step:5d}] Loss: {loss:.2f} | Norm: {norm_loss:.4f} | V mean: {V_val.mean():.6f}, std: {V_val.std():.6f}")

        
torch.save({
    "f_encoder": f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "param_store": pyro.get_param_store().get_state(),
    "theta": theta,
    "alpha": alpha
}, save_path)
print(f"Phase 2 model saved to: {save_path}")
