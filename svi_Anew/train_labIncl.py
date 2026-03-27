import torch, pyro
import numpy as np
import pandas as pd
from pathlib import Path
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from torch.distributions import constraints
from pyro import poutine
from scipy.stats import lognorm

from MeanFieldLabIncl import MeanField

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pyro.clear_param_store()

print(f"Using device: {device}")
num_steps = 40_000
lr = 1e-5
save_path = "./svi_Anew/params_newA/svi5_testingAgain_40k.pt"

# === Load data ===
y_orig_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_orig_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)

y_lab_df = pd.read_csv("./data/lab_samples/organics_spc_interpolated.csv", index_col=0)
g_lab_df = pd.read_csv("./data/lab_samples/g_organics.csv", index_col=0)

print("Loaded y_orig_df:", y_orig_df.shape)
print("Loaded g_orig_df:", g_orig_df.shape)
print("Loaded y_lab_df:", y_lab_df.shape)
print("Loaded g_lab_df:", g_lab_df.shape)

# === Convert to tensors
y_orig = torch.tensor(y_orig_df.values, dtype=torch.float32, device=device)
g_orig = torch.tensor(g_orig_df.values, dtype=torch.float32, device=device)
y_lab  = torch.tensor(y_lab_df.values,  dtype=torch.float32, device=device)
g_lab  = torch.tensor(g_lab_df.values,  dtype=torch.float32, device=device)

N_orig, D = y_orig.shape
m_orig = g_orig.shape[1]
N_lab = y_lab.shape[0]
m_lab = g_lab.shape[1]

print(f"y_orig: {y_orig.shape}, g_orig: {g_orig.shape}")
print(f"y_lab:  {y_lab.shape},  g_lab:  {g_lab.shape}")

# === Normalize y
y_mean = y_orig.mean(dim=0, keepdim=True)
y_std  = y_orig.std(dim=0, keepdim=True).clamp(min=1e-6)

# === Load A matrices
A_orig_df = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).astype(np.float32)
A_lab_df  = pd.read_csv("./data/lab_samples/A_organics.csv", index_col=0).astype(np.float32)

# Align A_orig with g_orig
A_orig_df = A_orig_df.loc[g_orig_df.columns]
A_orig = torch.tensor(A_orig_df.values, dtype=torch.float32, device=device)
print("A_orig shape:", A_orig.shape)

# Align g_lab to A_organics
g_lab_df = g_lab_df[[s for s in A_lab_df.index if s in g_lab_df.columns]]
print("g_lab_df columns:", list(g_lab_df.columns))
print("A_lab_df index:  ", list(A_lab_df.index))
assert all(g_lab_df.columns == A_lab_df.index), "Mismatch between g_lab columns and A_lab rows!"

# Rebuild A_lab aligned to g_lab
full_subspecies = A_orig_df.columns.tolist()
A_organics_aligned = pd.DataFrame(0.0, index=g_lab_df.columns, columns=full_subspecies)
for subs in A_lab_df.columns:
    if subs in full_subspecies:
        A_organics_aligned[subs] = A_lab_df[subs]
    else:
        print(f"Subspecies {subs} in A_lab_df not in A_orig_df — skipping")

A_lab = torch.tensor(A_organics_aligned.values, dtype=torch.float32, device=device)
g_lab = torch.tensor(g_lab_df.values, dtype=torch.float32, device=device)

print("Final A_lab shape:", A_lab.shape)
print("Final g_lab shape:", g_lab.shape)

# === Define subspecies list
subspecies_names = list(A_orig_df.columns)
d_f = len(subspecies_names)
print(f"Number of subspecies: {d_f}")
print("Subspecies names (first 10):", subspecies_names[:10])

# === Load PPCA components
ppca_orig = np.load("./ppca/saved_parameters/ppca_parameters.npz")
ppca_lab  = np.load("./ppca/saved_parameters/ppca_parameters_lab.npz")

mu_orig = torch.tensor(ppca_orig["mu"], dtype=torch.float32, device=device)
W_orig  = torch.tensor(ppca_orig["W"], dtype=torch.float32, device=device)
sigma2_orig = torch.tensor(ppca_orig["var_hat"].item(), dtype=torch.float32, device=device)

mu_lab = torch.tensor(ppca_lab["mu"], dtype=torch.float32, device=device)
W_lab  = torch.tensor(ppca_lab["W"], dtype=torch.float32, device=device)
sigma2_lab = torch.tensor(ppca_lab["var_hat"].item(), dtype=torch.float32, device=device)

d_x = W_orig.shape[1]
print(f"d_x = {d_x}, D = {D}, d_f = {d_f}")

# === Estimate f for priors
A_pinv = torch.linalg.pinv(A_orig)
f_est_np = (g_orig.cpu().numpy() @ A_pinv.cpu().numpy().T).astype(np.float32)
print("f_est shape:", f_est_np.shape)

nu0_list, sigma0_list = [], []
for j in range(d_f):
    arr = f_est_np[:, j]
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if len(arr) < 10:
        nu0_j, sig0_j = 0.0, 1.0
    else:
        s, _, scale = lognorm.fit(arr, floc=0)
        nu0_j, sig0_j = np.log(scale), s
    nu0_list.append(nu0_j)
    sigma0_list.append(sig0_j)

nu0 = torch.tensor(nu0_list, dtype=torch.float32, device=device)
sigma0 = torch.tensor(sigma0_list, dtype=torch.float32, device=device)
print("nu0 and sigma0 shapes:", nu0.shape, sigma0.shape)
theta = torch.full((max(m_orig, m_lab),), 1e-5, dtype=torch.float32, device=device)
alpha = torch.full_like(theta, 1e-5)
beta  = torch.full((d_f,), 1e-5, dtype=torch.float32, device=device)

# === V Initialization
V_fixed_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
aligned_subspecies = list(V_fixed_df.columns)
learnable_subspecies = [
    "aCOH", "aCH", "COOH", "estCO", "ketCO",
    "COC", "C(O)(O)(C)H", "C(O)(O)(C)C"
]

print("Initializing V matrix with fixed and learnable components...")
V_init_cols = []
for subs in subspecies_names:
    if subs in aligned_subspecies:
        V_init_cols.append(torch.tensor(V_fixed_df[subs].values, dtype=torch.float32, device=device))
    elif subs in learnable_subspecies:
        V_init_cols.append(torch.full((D,), 1e-5, dtype=torch.float32, device=device))
    else:
        print(f"⚠️ Warning: {subs} not in V_fixed or learnable list!")
        V_init_cols.append(torch.full((D,), 1e-5, dtype=torch.float32, device=device))

V_init = torch.stack(V_init_cols, dim=1)
print("V_init shape:", V_init.shape)
assert V_init.shape == (D, d_f), f"Unexpected V_init shape: {V_init.shape}, expected ({D}, {d_f})"

# === Combine full dataset
y_all = torch.cat([y_orig, y_lab], dim=0)
g_all = torch.cat([g_orig, g_lab], dim=0)
sample_type = torch.cat([
    torch.zeros(N_orig, dtype=torch.float32, device=device),
    torch.ones(N_lab, dtype=torch.float32, device=device)
])

print("y_all shape:", y_all.shape)
print("g_all shape:", g_all.shape)
print("sample_type shape:", sample_type.shape)
assert y_all.shape[0] == g_all.shape[0] == sample_type.shape[0], "Mismatch in batch size"

vae = MeanField(
    D, d_f, d_x, y_mean, y_std,
    V_init, A_orig, A_lab, subspecies_names,
    W_orig, mu_orig, sigma2_orig,
    W_lab, mu_lab, sigma2_lab,
    nu0, sigma0, theta, alpha, beta,
    learnable_subspecies
).to(device)
optimizer = Adam({"lr": lr})
svi = SVI(vae.model, vae.guide, optimizer, loss=Trace_ELBO())


def log_likelihood_terms(y, g, sample_type, model, guide):
    guide_trace = poutine.trace(guide).get_trace(y, g, sample_type)
    model_trace = poutine.trace(poutine.replay(model, trace=guide_trace)).get_trace(y, g, sample_type)
    model_trace.compute_log_prob()
    ly = model_trace.nodes["y"]["log_prob"].sum().item()
    lg = sum(
        site["log_prob"].sum().item()
        for name, site in model_trace.nodes.items()
        if name.startswith("g_")
    )
    N, D = y.shape
    M = g.shape[1]
    return ly / (N * D), lg / (N * M)


val_mses_y, val_mses_g = [], []
val_logpy, val_logpg = [], []
y_val = y_all
g_val = g_all
sample_type_val = sample_type

print("Training started...")
for step in range(num_steps):
    loss = svi.step(y_all, g_all, sample_type)

    if step % 1000 == 0:
        with torch.no_grad():
            # === Posterior predictive ===
            y_norm = (y_val - y_mean) / y_std
            x_mu, _ = vae.x_encoder(y_norm, sample_type_val)
            f_mu, f_sigma = vae.f_encoder(y_norm, sample_type_val)
            f_star_val = torch.exp(f_mu + 0.5 * f_sigma**2)

            V_eval = vae.V_init.clone()
            V_eval[:, vae.learnable_mask] = pyro.param("V_learnable").detach()
            recon_y = torch.empty_like(y_val)
            for i in range(y_val.size(0)):
                if sample_type_val[i] < 0.5:
                    mu_i = vae.mu_orig
                    W_i = vae.W_orig
                else:
                    mu_i = vae.mu_lab
                    W_i = vae.W_lab
                recon_y[i] = mu_i + (x_mu[i] @ W_i.T) + (f_star_val[i] @ V_eval.T)
            # Predict g
            g_pred_val = torch.zeros_like(g_val)
            for i in range(y_val.size(0)):
                A_i = vae.A_lab if sample_type_val[i] > 0.5 else vae.A_orig
                g_pred_val[i, :A_i.shape[0]] = f_star_val[i] @ A_i.T

            mse_y = ((recon_y - y_val) ** 2).mean().item()
            mse_g = ((g_pred_val - g_val) ** 2).mean().item()
            logp_y_avg, logp_g_avg = log_likelihood_terms(y_val, g_val, sample_type_val, vae.model, vae.guide)

        norm_loss = loss / (y_all.numel() + g_all.numel())
        beta_val = pyro.param("beta").detach().mean().item()

        print(f"[{step:6d}] loss={norm_loss:.4f}  beta mean={beta_val:.2e}")
        print(f"         val MSE y = {mse_y:.7f},   g = {mse_g:.7f}")
        print(f"         log p(y) per element = {logp_y_avg:.7f}")
        print(f"         log p(g) per element = {logp_g_avg:.7f}")

        val_mses_y.append(mse_y)
        val_mses_g.append(mse_g)
        val_logpy.append(logp_y_avg)
        val_logpg.append(logp_g_avg)


Path(save_path).parent.mkdir(parents=True, exist_ok=True)
torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "theta":     pyro.param("theta").detach().cpu(),
    "alpha":     pyro.param("alpha").detach().cpu(),
    "nu0":       pyro.param("nu0").detach().cpu(),
    "sigma0":    pyro.param("sigma0").detach().cpu(),
    "beta":      pyro.param("beta").detach().cpu(),
    "V":         vae.V_init.clone().cpu().index_copy_(
                    1, vae.learnable_mask.cpu().nonzero().squeeze(),
                    pyro.param("V_learnable").detach().cpu()
                ),
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu()
}, save_path)

print("Model saved to", save_path)
