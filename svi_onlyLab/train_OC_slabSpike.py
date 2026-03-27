import torch
import pyro
import pandas as pd
import numpy as np
from pathlib import Path
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from torch.distributions import constraints
from pyro import poutine
from scipy.stats import lognorm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from MeanFieldSlabSpike import MeanFieldSlabSpike

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pyro.clear_param_store()

def log_likelihood_terms(y, g, model, guide):
    guide_trace = poutine.trace(guide).get_trace(y, g)
    model_trace = poutine.trace(poutine.replay(model, trace=guide_trace)).get_trace(y, g)
    model_trace.compute_log_prob()
    logp_y = model_trace.nodes["y"]["log_prob"].sum().item()
    logp_g = model_trace.nodes["g"]["log_prob"].sum().item()
    N, D = y.shape
    m = g.shape[1]
    return logp_y / (N * D), logp_g / (N * m)

num_steps = 200_000
lr = 1e-5
save_path = "./svi_final_labIncluded/params/slabSpike2_200k_1e5.pt"
Path(save_path).parent.mkdir(parents=True, exist_ok=True)



ppca   = np.load("./ppca/saved_parameters/ppca_parameters_lab.npz")
mu     = torch.tensor(ppca["mu"],     dtype=torch.float32, device=device)
W      = torch.tensor(ppca["W"],      dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]

y_np = pd.read_csv("./data/lab_samples/organics_spc_interpolated.csv", index_col=0).values.astype(np.float32)
A_df = pd.read_csv("./data/lab_samples/A_organics.csv", index_col=0)
g_df = pd.read_csv("./data/lab_samples/g_organics.csv", index_col=0)
chemical_names = A_df.index.tolist()

g_df_aligned = g_df[A_df.index.tolist()]

print("Chemical names in A_df (rows):", A_df.index.tolist())
print("Chemical names in reordered g_df (columns):", g_df_aligned.columns.tolist())

print("\nFirst row of g_df_aligned:")
print(g_df_aligned.iloc[0])

print("\nFirst column of A_df:")
print(A_df.iloc[:, 0])

g_np = g_df_aligned.values.astype(np.float32)
y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(y_np, g_np, test_size=0.005, random_state=42)

y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np,   dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np,   dtype=torch.float32, device=device)
N_train, D = y_train.shape


y = torch.tensor(y_np, dtype=torch.float32, device=device)
g = torch.tensor(g_np, dtype=torch.float32, device=device)
y_mean = y_train.mean(dim=0, keepdim=True)
y_std  = y_train.std(dim=0, keepdim=True).clamp(min=1e-6)


A    = torch.tensor(A_df.values, dtype=torch.float32, device=device)
m, d_f = A.shape


A_pinv = torch.linalg.pinv(A)
f_est_np = (g_train.cpu().numpy() @ A_pinv.cpu().numpy().T).astype(np.float32)
nu_list, sigma_list = [], []
for i in range(d_f):
    x = f_est_np[:, i]
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < 10:
        nu, sigma = 0.0, 1.0
    else:
        s, _, scale = lognorm.fit(x, floc=0)
        nu, sigma = np.log(scale), s
    nu_list.append(nu)
    sigma_list.append(sigma)

nu0 = torch.tensor(nu_list, dtype=torch.float32, device=device)
sigma0 = torch.tensor(sigma_list, dtype=torch.float32, device=device)

theta = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
alpha = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta = torch.full((d_f,), 1e-5, dtype=torch.float32, device=device)
V = torch.full((D, d_f), 5e-5, dtype=torch.float32, device=device)
prior_logits_z = torch.full((d_f,), -2.0, dtype=torch.float32, device=device)

#guide_logits_z = torch.full((d_f,), -2.0, dtype=torch.float32, device=device)
guide_logits_z = prior_logits_z = torch.full((d_f,), -2.5, dtype=torch.float32, device=device)
temperature = torch.tensor(1.0, dtype=torch.float32, device=device)
#tau = torch.tensor(1.0, dtype=torch.float32, device=device)
tau = temperature = torch.tensor(0.5, dtype=torch.float32, device=device)



vae = MeanFieldSlabSpike(D, d_f, d_x, y_mean, y_std, V, A, W, mu, sigma2,
                nu0, sigma0, theta, alpha, beta,
                prior_logits_z, temperature, guide_logits_z, tau).to(device)

optimizer = Adam({"lr": lr})
svi = SVI(vae.model, vae.guide, optimizer, loss=Trace_ELBO())


# training
steps, beta_hist, val_mses_y, val_mses_g, val_logpy, val_logpg = [], [], [], [], [], []

print("Training slab-and-spike model…")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)

    if step % 1000 == 0:
        norm_loss = loss / (y_train.numel() + g_train.numel() * (D / m))
        beta = pyro.param("beta").detach()

        with torch.no_grad():
            y_norm = (y_val - y_mean) / y_std
            x_mu, _ = vae.x_encoder(y_norm)
            f_mu, f_s = vae.f_encoder(y_norm)
            f_star = torch.exp(f_mu + 0.5 * f_s**2)
            z_logits = pyro.param("guide_logits_z")
            tau_val = pyro.param("tau")
            z_probs = torch.sigmoid(z_logits / tau_val)
            f_masked = f_star * z_probs
            recon_y = vae.mu + x_mu @ vae.W.T + f_masked @ pyro.param("V").T
            g_pred = f_masked @ A.T

            mse_y = ((recon_y - y_val) ** 2).mean().item()
            mse_g = ((g_pred - g_val) ** 2).mean().item()
            logp_y, logp_g = log_likelihood_terms(y_val, g_val, vae.model, vae.guide)

        print(f"[{step:6d}] loss={norm_loss:.4f}  beta_mean={beta.mean():.2e}")
        print(f"         val MSE y={mse_y:.6f}, g={mse_g:.6f}")
        print(f"         log p(y)/elem={logp_y:.6f}, p(g)/elem={logp_g:.6f}")

        steps.append(step)
        beta_hist.append(beta.cpu().numpy())
        val_mses_y.append(mse_y)
        val_mses_g.append(mse_g)
        val_logpy.append(logp_y)
        val_logpg.append(logp_g)

torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "V": pyro.param("V").detach().cpu(),
    "prior_logits_z": pyro.param("prior_logits_z").detach().cpu(),
    "guide_logits_z": pyro.param("guide_logits_z").detach().cpu(),
    "temperature": pyro.param("temperature").detach().cpu(),
    "tau": pyro.param("tau").detach().cpu(),
    "theta": pyro.param("theta").detach().cpu(),
    "alpha": pyro.param("alpha").detach().cpu(),
    "beta": pyro.param("beta").detach().cpu(),
    "nu0": pyro.param("nu0").detach().cpu(),
    "sigma0": pyro.param("sigma0").detach().cpu(),
    "y_mean": y_mean.cpu(),
    "y_std": y_std.cpu()
}, save_path)
print("Checkpoint saved to:", save_path)

# Optional: plot beta trajectories or validation metrics
