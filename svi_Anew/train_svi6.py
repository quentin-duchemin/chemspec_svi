import torch, pyro
import numpy as np
import pandas as pd
from pathlib import Path
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pyro import poutine
from torch.distributions import constraints
from scipy.stats import lognorm
from MeanFieldUnsupervised import MeanField

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pyro.clear_param_store()

num_steps = 200_000
lr = 1e-5
save_path = "./svi_Anew/params_newA/svi6_unfixedammnit_200.pt"

y_orig_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_orig_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
g_orig_df = g_orig_df.drop(columns=["NO3"])  # Drop NO3 from species

y_orig = torch.tensor(y_orig_df.values, dtype=torch.float32, device=device)
g_orig = torch.tensor(g_orig_df.values, dtype=torch.float32, device=device)
N_orig, D = y_orig.shape
m_orig = g_orig.shape[1]

y_lab_df = pd.read_csv("./data/lab_samples/organics_spc_interpolated.csv", index_col=0)
g_lab_df = pd.read_csv("./data/lab_samples/g_organics.csv", index_col=0)

y_lab = torch.tensor(y_lab_df.values, dtype=torch.float32, device=device)
g_lab = torch.tensor(g_lab_df.values, dtype=torch.float32, device=device)
N_lab = y_lab.shape[0]
m_lab = g_lab.shape[1]

y_mean = y_orig.mean(dim=0, keepdim=True)
y_std = y_orig.std(dim=0, keepdim=True).clamp(min=1e-6)

A_orig_df = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).astype(np.float32)
A_orig_df = A_orig_df.drop(index=["NO3"])  # Drop corresponding row in A
A_lab_df  = pd.read_csv("./data/lab_samples/A_organics.csv", index_col=0).astype(np.float32)

# Align A_orig_df to g_orig_df.columns 
g_species = g_orig_df.columns
A_orig_df = A_orig_df.loc[g_species]
A_orig = torch.tensor(A_orig_df.values, dtype=torch.float32, device=device)

full_subspecies = A_orig_df.columns.tolist()
g_lab_df = g_lab_df[[s for s in A_lab_df.index if s in g_lab_df.columns]]

A_organics_aligned = pd.DataFrame(0.0, index=g_lab_df.columns, columns=full_subspecies)
for subs in A_lab_df.columns:
    if subs in full_subspecies:
        A_organics_aligned[subs] = A_lab_df[subs]
A_lab = torch.tensor(A_organics_aligned.values, dtype=torch.float32, device=device)
g_lab = torch.tensor(g_lab_df.values, dtype=torch.float32, device=device)

print("A_lab shape after fix:", A_lab.shape)

subspecies_names = list(A_orig_df.columns)
d_f = len(subspecies_names)

ppca_orig = np.load("./ppca/saved_parameters/ppca_parameters.npz")
ppca_lab  = np.load("./ppca/saved_parameters/ppca_parameters_lab.npz")

mu_orig = torch.tensor(ppca_orig["mu"], dtype=torch.float32, device=device)
W_orig  = torch.tensor(ppca_orig["W"], dtype=torch.float32, device=device)
sigma2_orig = torch.tensor(ppca_orig["var_hat"].item(), dtype=torch.float32, device=device)

mu_lab = torch.tensor(ppca_lab["mu"], dtype=torch.float32, device=device)
W_lab  = torch.tensor(ppca_lab["W"], dtype=torch.float32, device=device)
sigma2_lab = torch.tensor(ppca_lab["var_hat"].item(), dtype=torch.float32, device=device)
d_x = W_orig.shape[1]

A_pinv = torch.linalg.pinv(A_orig)
f_est_np = (g_orig.cpu().numpy() @ A_pinv.cpu().numpy().T).astype(np.float32)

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

theta = torch.full((max(m_orig, m_lab),), 1e-5, dtype=torch.float32, device=device)
alpha = torch.full_like(theta, 1e-5)
beta  = torch.full((d_f,), 1e-5, dtype=torch.float32, device=device)

V_fixed_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
learnable_subspecies = [ "ammnit",
    "aCOH", "aCH", "COOH", "estCO", "ketCO",
    "COC", "C(O)(O)(C)H", "C(O)(O)(C)C"
]
V_init_cols = []
for subs in subspecies_names:
    if subs in V_fixed_df.columns:
        V_init_cols.append(torch.tensor(V_fixed_df[subs].values, dtype=torch.float32, device=device))
    else:
        V_init_cols.append(torch.full((D,), 1e-5, dtype=torch.float32, device=device))
V_init = torch.stack(V_init_cols, dim=1)

y_all = torch.cat([y_orig, y_lab], dim=0)

# Combine g_all with flexible species alignment
all_species = list(set(g_orig_df.columns.tolist() + g_lab_df.columns.tolist()))
species_to_idx = {s: i for i, s in enumerate(all_species)}
# Combine g matrices by putting lab species after ambient species
g_all = torch.full((N_orig + N_lab, m_orig + m_lab), float('nan'), device=device)

# Fill ambient data (first m_orig columns)
g_all[:N_orig, :m_orig] = g_orig

# Fill lab data (last m_lab columns)
g_all[N_orig:, m_orig:] = g_lab
sample_type = torch.cat([
    torch.zeros(N_orig, dtype=torch.float32, device=device),
    torch.ones(N_lab, dtype=torch.float32, device=device)
])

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

print("Training started...")
for step in range(num_steps):
    loss = svi.step(y_all, g_all, sample_type)

    if step % 1000 == 0:
        with torch.no_grad():
            y_norm = (y_all - y_mean) / y_std
            x_mu, _ = vae.x_encoder(y_norm, sample_type)
            f_mu, f_sigma = vae.f_encoder(y_norm, sample_type)
            f_star = torch.exp(f_mu + 0.5 * f_sigma ** 2)

            V_eval = vae.V_init.clone()
            V_eval[:, vae.learnable_mask] = pyro.param("V_learnable").detach()

            # Reconstruct y
            recon_y = torch.empty_like(y_all)
            for i in range(y_all.size(0)):
                mu_i = vae.mu_lab if sample_type[i] > 0.5 else vae.mu_orig
                W_i = vae.W_lab if sample_type[i] > 0.5 else vae.W_orig
                recon_y[i] = mu_i + (x_mu[i] @ W_i.T) + (f_star[i] @ V_eval.T)

            # Predict g
            g_pred = torch.zeros_like(g_all)
            for i in range(y_all.size(0)):
                A_i = vae.A_lab if sample_type[i] > 0.5 else vae.A_orig
                g_pred[i, :A_i.shape[0]] = f_star[i] @ A_i.T

            # Handle NaNs if present
            mse_y = ((recon_y - y_all) ** 2).mean().item()
            mse_g = ((g_pred - g_all) ** 2)[~torch.isnan(g_all)].mean().item()

            logp_y_avg, logp_g_avg = log_likelihood_terms(y_all, g_all, sample_type, vae.model, vae.guide)




            if step in [40000, 60000, 80000, 100000, 120000]:
                save_step_path = f"./svi_Anew/params_newA/svi6_learned_ammnit_{step//1000}k.pt"
                Path(save_step_path).parent.mkdir(exist_ok=True, parents=True)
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
                }, save_step_path)
                print(f"Model checkpoint saved at step {step} to {save_step_path}")

        print(f"[{step:6d}] loss = {loss:.4f}")
        print(f"         val MSE y = {mse_y:.7f},   g = {mse_g:.7f}")
        print(f"         log p(y) per element = {logp_y_avg:.7f}")
        print(f"         log p(g) per element = {logp_g_avg:.7f}")


Path(save_path).parent.mkdir(parents=True, exist_ok=True)
torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "theta": pyro.param("theta").detach().cpu(),
    "alpha": pyro.param("alpha").detach().cpu(),
    "nu0": pyro.param("nu0").detach().cpu(),
    "sigma0": pyro.param("sigma0").detach().cpu(),
    "beta": pyro.param("beta").detach().cpu(),
    "V": vae.V_init.clone().cpu().index_copy_(
        1, vae.learnable_mask.cpu().nonzero().squeeze(),
        pyro.param("V_learnable").detach().cpu()
    ),
    "y_mean": y_mean.cpu(),
    "y_std": y_std.cpu()
}, save_path)

print("Model saved to", save_path)


