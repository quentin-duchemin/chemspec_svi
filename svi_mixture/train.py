import torch
import pyro
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import lognorm
import matplotlib.pyplot as plt

from MeanFieldMixture3 import MeanFieldMixture, Encoder
from torch.distributions import constraints
from sklearn.model_selection import train_test_split
from pyro import poutine

pyro.clear_param_store()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


def log_likelihood_terms(y, g, model, guide):
    guide_trace = poutine.trace(guide).get_trace(y, g)
    model_trace = poutine.trace(poutine.replay(model, trace=guide_trace)).get_trace(y, g)
    model_trace.compute_log_prob()
    logp_y = model_trace.nodes["y"]["log_prob"].sum().item()
    logp_g = model_trace.nodes["g"]["log_prob"].sum().item()
    N, D = y.shape; m = g.shape[1]
    return logp_y / (N * D), logp_g / (N * m)


num_steps   = 400_000
lr          = 1e-5
save_path   = "./svi_mixture/params_synth/mix_400k_k3_1e5.pt"
Path(save_path).parent.mkdir(exist_ok=True, parents=True)


ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"],     dtype=torch.float32, device=device)
W      = torch.tensor(ppca["W"],      dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]



#y_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_y_train.npy").astype(np.float32)
#g_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_g_train.npy").astype(np.float32)
y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
#y_np = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0).values.astype(np.float32)
#g_np = pd.read_csv("./data/larger_dataset_2/improve_mg.csv",     index_col=0).values.astype(np.float32)

y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(y_np, g_np, test_size=0.1, random_state=42)

y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np,   dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np,   dtype=torch.float32, device=device)
N_train, D = y_train.shape


y = torch.tensor(y_np, dtype=torch.float32, device=device)
g = torch.tensor(g_np, dtype=torch.float32, device=device)
y_mean = y_train.mean(dim=0, keepdim=True)
y_std  = y_train.std(dim=0, keepdim=True).clamp(min=1e-6)

chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
common_compounds = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common_compounds].values, dtype=torch.float32, device=device)  # [m, d_f]
m, d_f = A.shape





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

nu0    = torch.zeros(d_f, dtype=torch.float32, device=device)
sigma0 = torch.ones(d_f,  dtype=torch.float32, device=device)
theta  = torch.full((m,), 0.0033435798, dtype=torch.float32, device=device)

K = 3  # number of components
d_f = 16

nu0_init = torch.stack([nu0.clone() for _ in range(K)]).to(device)       # shape [K, d_f]
sigma0_init = torch.stack([sigma0.clone() for _ in range(K)]).to(device) # shape [K, d_f]
pi_logits_init = torch.zeros(K, dtype=torch.float32, device=device)


alpha  = torch.full((m,), 1e-5,      dtype=torch.float32, device=device)
theta = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta   = torch.full((d_f,), 1e-5,        dtype=torch.float32, device=device)
V_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
V    = torch.tensor(V_df.values, dtype=torch.float32, device=device)  # [D, d_f]
#V = torch.full((D, d_f), 5e-5, dtype=torch.float32, device=device)  # [D, d_f]
vae = MeanFieldMixture(
    D, d_f, d_x, y_mean, y_std, V, A, W, mu, sigma2,
    nu0_init, sigma0_init, theta, alpha, beta, K, pi_logits_init
).to(device)


nu0_hist   = []
alpha_hist = []
theta_hist = []
steps      = []


optimizer = Adam({"lr": lr})
svi       = SVI(vae.model, vae.guide, optimizer, loss=Trace_ELBO())

beta_steps, beta_hist, val_mses_y, val_mses_g = [], [], [], []

print("Training Phase 3 (Full Model)…")
for step in range(num_steps):
    loss = svi.step(y, g)

    if step % 4000 == 0:
        normalized_loss = loss / (y.numel() + g.numel() * (D/m))
        beta = pyro.param("beta").detach()
        print(f"[{step:6d}] loss={normalized_loss:.4f}  beta mean={beta.mean():.2e}")


        nu0   = pyro.param("nu0").detach().cpu().numpy()    # shape [d_f]
        alpha = pyro.param("alpha").detach().cpu().numpy()  # shape [m]
        theta = pyro.param("theta").detach().cpu().numpy()  # shape [m]
        steps.append(step)
        nu0_hist.append(nu0)
        alpha_hist.append(alpha)
        theta_hist.append(theta)
        
        with torch.no_grad():
            # normalize y_val before encoding
            y_norm = (y_val - y_mean) / y_std
            x_mu, x_sigma = vae.x_encoder(y_norm)

            # after f_encoder:
            f_logits, f_mu, f_s = vae.f_encoder(y_norm) 
            #f_mu, f_s, f_logits = vae.f_encoder(y_norm)
            q_pi = torch.softmax(f_logits, dim=-1)  # [N, K]
            f_components = torch.exp(f_mu + 0.5 * f_s ** 2)  # [N, d_f, K]
            f_star_val = (f_components * q_pi.unsqueeze(1)).sum(dim=-1)  # [N, d_f]

            recon_y = vae.mu + x_mu @ vae.W.T + f_star_val @ V.T
            g_pred_val = f_star_val @ A.T

            pi = torch.softmax(pyro.param("pi_logits"), -1)
            print(f"Component usage: {pi.detach().cpu().numpy()}")
            grads = [p.grad.abs().max().item() for p in pyro.get_param_store().values() if p.grad is not None]
            if grads:
                print(f"Max grad: {max(grads):.4e}")
            else:
                print("No gradients found.")

            # MSE
            val_mse_y = ((recon_y   - y_val)**2).mean().item()
            val_mse_g = ((g_pred_val - g_val)**2).mean().item()

            # log-likelihood per element
            logp_y_avg, logp_g_avg = log_likelihood_terms(y_val, g_val, vae.model, vae.guide)

        print(f"         val MSE y = {val_mse_y:.7f},   g = {val_mse_g:.7f}")
        print(f"         log p(y) per element = {logp_y_avg:.7f}")
        print(f"         log p(g) per element = {logp_g_avg:.7f}")

        beta_steps.append(step)
        beta_hist.append(beta.cpu().clone())
        val_mses_y.append(val_mse_y)
        val_mses_g.append(val_mse_g)
nu0_hist   = np.stack(nu0_hist)    # shape [n_logs, d_f]
alpha_hist = np.stack(alpha_hist)  # shape [n_logs, m]
theta_hist = np.stack(theta_hist)  # shape [n_logs, m]
steps      = np.array(steps)

torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "theta":     pyro.param("theta").detach().cpu(),
    "alpha":     pyro.param("alpha").detach().cpu(),
    "nu0":       pyro.param("nu0").detach().cpu(),
    "sigma0":    pyro.param("sigma0").detach().cpu(),
    "beta":      pyro.param("beta").detach().cpu(),
    "V":         V.cpu(), #pyro.param("V").detach().cpu(),
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu(),
    "pi_logits": pyro.param("pi_logits").detach().cpu(),
    "pi_probs": torch.softmax(pyro.param("pi_logits"), dim=0).detach().cpu()

}, save_path)
print("Phase 3 model saved to:", save_path)


#alpha
plt.figure(figsize=(8,4))
for i in range(alpha_hist.shape[1]):
    plt.plot(steps, alpha_hist[:, i], label=f"alpha[{i}]")
plt.xlabel("Step")
plt.ylabel("alpha")
plt.title("alpha trajectories during Phase 3")
plt.legend(fontsize="small", ncol=4)
plt.grid(True)
plt.tight_layout()
plt.show()

#theta
plt.figure(figsize=(8,4))
for i in range(theta_hist.shape[1]):
    plt.plot(steps, theta_hist[:, i], label=f"theta[{i}]")
plt.xlabel("Step")
plt.ylabel("theta")
plt.title("theta trajectories during Phase 3")
plt.legend(fontsize="small", ncol=4)
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,4))
for i in range(nu0_hist.shape[1]):
    plt.plot(steps, nu0_hist[:, i], label=f"nu0[{i}]")
plt.xlabel("Step")
plt.ylabel("nu0")
plt.title("nu0 trajectories during Phase 3")
plt.legend(fontsize="small", ncol=4)
plt.grid(True)
plt.tight_layout()
plt.show()


beta_steps = np.array(beta_steps)
beta_hist  = torch.stack(beta_hist).numpy()
plt.figure(figsize=(8,4))
for i,name in enumerate(chemical_names):
    plt.plot(beta_steps, beta_hist[:,i], label=name)
plt.title("Phase 3: beta trajectories")
plt.xlabel("Step"); plt.ylabel("beta")
plt.legend(ncol=3, fontsize="small"); plt.grid(True)
plt.tight_layout(); plt.show()


plt.figure(figsize=(8,4))
plt.plot(np.arange(len(val_mses_y))*100, val_mses_y, label="MSE_y")
plt.plot(np.arange(len(val_mses_g))*100, val_mses_g, label="MSE_g")
plt.title("Phase 3: Val MSE")
plt.xlabel("Step"); plt.ylabel("MSE")
plt.legend(); plt.grid(True)
plt.tight_layout(); plt.show()

