import torch, pyro
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import numpy as np, pandas as pd
from scipy.stats    import lognorm
from pathlib        import Path

from MeanFieldA  import MeanField, Encoder
from torch.distributions import constraints
from pyro import poutine


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pyro.clear_param_store()
torch.serialization.add_safe_globals([constraints._Real,
                                      constraints._GreaterThan,
                                      constraints._Interval])
def log_likelihood_terms(y, g, model, guide):
    guide_trace = poutine.trace(guide).get_trace(y, g)
    model_trace = poutine.trace(poutine.replay(model, trace=guide_trace))\
                         .get_trace(y, g)
    model_trace.compute_log_prob()
    ly = model_trace.nodes["y"]["log_prob"].sum().item()
    lg = model_trace.nodes["g"]["log_prob"].sum().item()
    N, D = y.shape
    m    = g.shape[1]
    # average per element
    return ly/(N*D), lg/(N*m)

num_steps   = 200_000
lr          = 1e-5 
save_path = "./svi_Anew/params_newA/svi4_LearnedAmmnit_200k.pt"
Path(save_path).parent.mkdir(exist_ok=True, parents=True)

learnable_subspecies = ["ammnit",
    "aCOH", "aCH", "COOH", "estCO", "ketCO",
    "COC", "C(O)(O)(C)H", "C(O)(O)(C)C"
]





ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"],     dtype=torch.float32, device=device)
W      = torch.tensor(ppca["W"],      dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(),
                      dtype=torch.float32, device=device)
d_x    = W.shape[1]

# real y & g (with NaNs in g)
y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv",      index_col=0)
#drop NO3 column for unsupervised case
g_df = g_df.drop(columns="NO3") 
y_np = y_df.values.astype(np.float32)
g_np = g_df.values.astype(np.float32)


from sklearn.model_selection import train_test_split
y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(
    y_np, g_np, test_size=0.1, random_state=42
)

y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np,   dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np,   dtype=torch.float32, device=device)
N, D = y_train.shape

y = torch.tensor(y_np, dtype=torch.float32, device=device)
g = torch.tensor(g_np, dtype=torch.float32, device=device)
y_mean = y_train.mean(dim=0, keepdim=True)
y_std  = y_train.std(dim=0, keepdim=True).clamp(min=1e-6)


A_df = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).astype(np.float32)  # includes OC subspecies
#to train without NO3 (unsupervised case)
A_df = A_df.drop(index="NO3")  # Remove NO₃ row
g_columns = g_df.columns.tolist()
A_df = A_df.loc[g_columns]
A = torch.tensor(A_df.values, dtype=torch.float32, device=device)


chemical_names = list(A_df.index)
all_subspecies = A_df.columns.tolist()
subspecies_names = list(A_df.columns) 
m, d_f = A.shape

print("A rows (compounds):", A_df.index.tolist())
print("g columns:", g_df.columns.tolist())


# recompute nu0, sigma0 from your PPCA + g_train
A_pinv = torch.linalg.pinv(A)
f_est_np = (g_train.cpu().numpy() @ A_pinv.cpu().numpy().T).astype(np.float32)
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

nu0    = torch.tensor(nu0_list,   dtype=torch.float32, device=device)
sigma0 = torch.tensor(sigma0_list,dtype=torch.float32, device=device)
theta  = torch.full((m,), 1e-5,   dtype=torch.float32, device=device)
alpha  = torch.full((m,), 1e-5,   dtype=torch.float32, device=device)
beta   = torch.full((d_f,),1e-5,  dtype=torch.float32, device=device)

D = y_train.shape[1]  # number of spectral features
d_f = len(all_subspecies)


# Load fixed profiles from previous V_aligned
V_fixed_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
fixed_subspecies = V_fixed_df.columns.tolist()

V_init_cols = []
for subspecies in all_subspecies:
    if subspecies in V_fixed_df.columns:
        V_init_cols.append(torch.tensor(V_fixed_df[subspecies].values, dtype=torch.float32, device=device))
    elif subspecies in learnable_subspecies:
        V_init_cols.append(torch.full((D,), 1e-5, dtype=torch.float32, device=device))
    else:
        print(f"Warning: Subspecies {subspecies} not in fixed or learnable list")
        V_init_cols.append(torch.full((D,), 1e-5, dtype=torch.float32, device=device))

V_init = torch.stack(V_init_cols, dim=1)  # shape [D, d_f]
vae = MeanField(
    D, d_f, d_x, y_mean, y_std,
    V_init,
    A, subspecies_names, W, mu, sigma2,
    nu0, sigma0, theta, alpha, beta,
    learnable_subspecies
).to(device)



optimizer = Adam({"lr": lr})
svi       = SVI(vae.model, vae.guide, optimizer, loss=Trace_ELBO())


steps       = []
beta_hist   = []
val_mses_y  = []
val_mses_g  = []
val_logpy   = []
val_logpg   = []

print("Training Phase 3…")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)
    with torch.no_grad():
        V_param = vae.V_init.clone()
        V_param[:, vae.learnable_mask] = pyro.param("V_learnable").detach()
    if step % 1000 == 0:

        norm_loss = loss / (y_train.numel() + g_train.numel() * (D/m))
        beta = pyro.param("beta").detach()
        print(f"[{step:6d}] loss={norm_loss:.4f}  beta mean={beta.mean():.2e}")


        with torch.no_grad():
            # normalize y_val before encoding
            y_norm = (y_val - y_mean) / y_std
            x_mu, _    = vae.x_encoder(y_norm)
            f_mu, f_s  = vae.f_encoder(y_norm)
            f_star_val = torch.exp(f_mu + 0.5 * f_s**2)
            V_eval = vae.V_init.clone()
            V_eval[:, vae.learnable_mask] = pyro.param("V_learnable").detach()
            recon_y = vae.mu + x_mu @ vae.W.T + f_star_val @ V_eval.T

            recon_y = vae.mu + x_mu @ vae.W.T + f_star_val @ V_eval.T
            g_pred_val = f_star_val @ A.T

            # MSE
            val_mse_y = ((recon_y   - y_val)**2).mean().item()
            val_mse_g = ((g_pred_val - g_val)**2).mean().item()

            # log-likelihood per element
            logp_y_avg, logp_g_avg = log_likelihood_terms(y_val, g_val, vae.model, vae.guide)

        print(f"         val MSE y = {val_mse_y:.7f},   g = {val_mse_g:.7f}")
        print(f"         log p(y) per element = {logp_y_avg:.7f}")
        print(f"         log p(g) per element = {logp_g_avg:.7f}")

        # record
        steps.append(step)
        beta_hist.append(beta.cpu().clone().numpy())
        val_mses_y.append(val_mse_y)
        val_mses_g.append(val_mse_g)
        val_logpy.append(logp_y_avg)
        val_logpg.append(logp_g_avg)

        if step in [40000, 60000, 80000, 100000, 120000]:
            save_step_path = f"./svi_Anew/params_newA/svi4_learnedAmmnit_{step//1000}k.pt"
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




torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "theta":     pyro.param("theta").detach().cpu(),
    "alpha":     pyro.param("alpha").detach().cpu(),
    "nu0":       pyro.param("nu0").detach().cpu(),
    "sigma0":    pyro.param("sigma0").detach().cpu(),
    "beta":      pyro.param("beta").detach().cpu(),
    #"V":         pyro.param("V").detach().cpu(),
    "V":         vae.V_init.clone().cpu().index_copy_(
                1, vae.learnable_mask.cpu().nonzero().squeeze(),
                pyro.param("V_learnable").detach().cpu()
            ),
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu()
}, save_path)
print("Phase 3 checkpoint saved to", save_path)


import matplotlib.pyplot as plt
steps = np.array(steps)
beta_hist = np.stack(beta_hist)  # shape [len(steps), m]


steps = np.array(steps)
beta_hist = np.stack(beta_hist)  # shape [len(steps), m]

plt.figure(figsize=(8,4))
plt.plot(steps, val_mses_y, label="MSE_y")
plt.plot(steps, val_mses_g, label="MSE_g")
plt.xlabel("Step"); plt.ylabel("Validation MSE"); plt.legend(); plt.grid()
plt.show()

plt.figure(figsize=(8,4))
plt.plot(steps, val_logpy, label="log p(y)")
plt.plot(steps, val_logpg, label="log p(g)")
plt.xlabel("Step"); plt.ylabel("Avg log.likelihood"); plt.legend(); plt.grid()
plt.show()

plt.figure(figsize=(8,4))
# plot mean beta over time:
plt.plot(steps, beta_hist.mean(axis=1), label="mean beta")
plt.xlabel("Step"); plt.ylabel("beta mean"); plt.grid()
plt.show()