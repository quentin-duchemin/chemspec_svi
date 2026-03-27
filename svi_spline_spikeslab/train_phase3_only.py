import torch, pyro
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import numpy as np, pandas as pd
from scipy.stats    import lognorm
from pathlib        import Path

from MeanFieldSplineSlab import MeanFieldSplineSlab, Encoder
from torch.distributions import constraints
from pyro import poutine

from scipy.interpolate import BSpline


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

num_steps   = 1_500_000
lr          = 1e-6
phase3_ckpt = "./svi_spline_spikeslab/params/phase3_1M_1e6_addVDim.pt"
Path(phase3_ckpt).parent.mkdir(exist_ok=True, parents=True)


ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"],     dtype=torch.float32, device=device)
W      = torch.tensor(ppca["W"],      dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(),
                      dtype=torch.float32, device=device)
d_x    = W.shape[1]

# real y & g (with NaNs in g)
#y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
#g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv",      index_col=0)
y_np = y_df.values.astype(np.float32)
g_np = g_df.values.astype(np.float32)

# train/val split
from sklearn.model_selection import train_test_split
y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(
    y_np, g_np, test_size=0.1, random_state=42
)

y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np,   dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np,   dtype=torch.float32, device=device)
N, D = y_train.shape

y_mean = y_train.mean(dim=0, keepdim=True)
y_std  = y_train.std(dim=0, keepdim=True).clamp(min=1e-6)


chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
A_al = A_df.loc[chemical_names].values  # [m × d_f]
A    = torch.tensor(A_al, dtype=torch.float32, device=device)
m, d_f = A.shape
d_f_new = d_f +1

def generate_bspline_basis(wavelengths, num_knots=500, degree=3):
    wl_min, wl_max = wavelengths[0], wavelengths[-1]
    interior = np.linspace(wl_min, wl_max, num_knots)
    #if random:: 
    #n_dense = int(num_knots * 0.5)
    #n_sparse = num_knots - n_dense
    #
    #split_point = wl_min + 0.33 * (wl_max - wl_min)
    #dense_knots = np.random.uniform(wl_min, split_point, n_dense)
    #sparse_knots = np.random.uniform(split_point, wl_max, n_sparse)
    #interior = np.concatenate([dense_knots, sparse_knots])
    #knots = np.concatenate([
    #    np.repeat(wavelengths[0], degree),
    #    interior,
    #    np.repeat(wavelengths[-1], degree)
    #])
    knots = np.concatenate([
        np.repeat(wl_min, degree),
        interior,
        np.repeat(wl_max, degree)
    ])
    L = len(knots) - degree - 1
    U = np.zeros((len(wavelengths), L), dtype=np.float32)
    for i in range(L):
        coeffs = np.zeros(L); coeffs[i] = 1.0
        U[:, i] = BSpline(knots, coeffs, degree)(wavelengths)
    return U, knots
#V_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
#V    = torch.tensor(V_df.values, dtype=torch.float32, device=device)  # [D, d_f]
wavelengths = y_df.columns.astype(float).values

U_np, _ = generate_bspline_basis(wavelengths, num_knots=500)

U = torch.tensor(U_np, dtype=torch.float32, device=device)  # [D, L]
# normalize each basis function to unit L2 norm (so M scales are comparable)
U = U / U.norm(p=2, dim=0, keepdim=True)

D, L = U.shape
#M = torch.full((L, d_f), 1e-5, dtype=torch.float32, device=device)
V_aligned_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
V_aligned = torch.tensor(V_aligned_df.values, dtype=torch.float32, device=device)  # [D, d_f]

with torch.no_grad():
    reg = 1e-3
    UtU = U.T @ U + torch.eye(L, device=U.device) * reg
    UtV = U.T @ V_aligned
    M_init = torch.linalg.solve(UtU, UtV)  # [L, d_f]

    # l2 norm of v
    V_mean = V_aligned.mean(dim=1)
    target_norm = torch.norm(V_mean, p=2).item()

    #residual column 
    residual_col = torch.full((L,), 1e-4, device=device)  # or 0.01, 0.1, etc.
    V_residual = U @ residual_col
    actual_norm = torch.norm(V_residual, p=2)
    scaling = target_norm / (actual_norm + 1e-8)
    residual_col = residual_col * scaling  # scaled spline coeffs

    # combine original minit with residual
    M = torch.cat([M_init, residual_col.unsqueeze(1)], dim=1).clamp(min=0.0, max=5.0)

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
nu0    = torch.cat([nu0, torch.tensor([0.0], dtype=torch.float32, device=device)])
sigma0 = torch.cat([sigma0, torch.tensor([1.0], dtype=torch.float32, device=device)])
theta  = torch.full((m,), 1e-5,   dtype=torch.float32, device=device)
alpha  = torch.full((m,), 1e-5,   dtype=torch.float32, device=device)
beta   = torch.full((d_f_new,),1e-5,  dtype=torch.float32, device=device)
prior_logits_z = torch.full((d_f_new,), -2, dtype=torch.float32, device=device)
guide_logits_z = torch.full((d_f_new,), -2, dtype=torch.float32, device=device)
tau     = torch.tensor(1, device=device)
temperature     = torch.tensor(1, device=device)


vae = MeanFieldSplineSlab(D, d_f_new, d_x, y_mean, y_std,
                U, M, A, W, mu, sigma2,
                nu0, sigma0, theta, alpha, beta,
                prior_logits_z, temperature, guide_logits_z, tau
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
    if step % 1000 == 0:
        # normalized loss for printing
        norm_loss = loss / (y_train.numel() + g_train.numel() * (D/m))
        beta = pyro.param("beta").detach()

        # validation predictions
        with torch.no_grad():
            y_n = (y_val - y_mean) / y_std
            x_mu, _     = vae.x_encoder(y_n)
            f_mu, f_s   = vae.f_encoder(y_n)
            f_star_val  = torch.exp(f_mu + 0.5 * f_s**2)

            # reconstructions
            recon_y    = vae.mu + x_mu @ vae.W.T + f_star_val @ (U @ pyro.param("M")).T
            #g_pred_val = f_star_val @ A.T
            g_pred_val = f_star_val[:, :-1] @ A.T

            mse_y = ((recon_y   - y_val)**2).mean().item()
            mse_g = ((g_pred_val - g_val)**2).mean().item()

            logp_y_avg, logp_g_avg = log_likelihood_terms(
                y_val, g_val, vae.model, vae.guide
            )

        print(f"[{step:5d}] loss={norm_loss:.4f}  beta={beta.mean():.2e}")
        print(f"         val MSE y={mse_y:.5f}, g={mse_g:.5f}")
        print(f"         log p(y)/elem={logp_y_avg:.5f}, p(g)/elem={logp_g_avg:.5f}")

      
        steps.append(step)
        val_mses_y.append(mse_y)
        val_mses_g.append(mse_g)
        val_logpy.append(logp_y_avg)
        val_logpg.append(logp_g_avg)

import matplotlib.pyplot as plt

steps = np.array(steps)
#beta_hist = np.stack(beta_hist)  # shape [len(steps), m]

plt.figure(figsize=(8,4))
plt.plot(steps, val_mses_y, label="MSE_y")
plt.plot(steps, val_mses_g, label="MSE_g")
plt.xlabel("Step"); plt.ylabel("Validation MSE"); plt.legend(); plt.grid()
plt.show()

plt.figure(figsize=(8,4))
plt.plot(steps, val_logpy, label="log p(y)")
plt.plot(steps, val_logpg, label="log p(g)")
plt.xlabel("Step"); plt.ylabel("Avg log-likelihood"); plt.legend(); plt.grid()
plt.show()

#plt.figure(figsize=(8,4))
## plot mean beta over time:
#plt.plot(steps, beta_hist.mean(axis=1), label="mean beta")
#plt.xlabel("Step"); plt.ylabel("beta mean"); plt.grid()
#plt.show()



torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "prior_logits_z": pyro.param("prior_logits_z").detach().cpu(),
    "guide_logits_z": pyro.param("guide_logits_z").detach().cpu(),
    "temperature" : pyro.param("temperature").detach().cpu(),
    "tau": pyro.param("tau").detach().cpu(),
    "U" : U.cpu(),
    "M" : pyro.param("M").detach().cpu(),
    "theta":     pyro.param("theta").detach().cpu(),
    "alpha":     pyro.param("alpha").detach().cpu(),
    "nu0":       pyro.param("nu0").detach().cpu(),
    "sigma0":    pyro.param("sigma0").detach().cpu(),
    "beta":      pyro.param("beta").detach().cpu(),
    "y_mean":    y_mean.cpu(),
    "y_std":     y_std.cpu()
}, phase3_ckpt)
print("Phase 3 checkpoint saved to", phase3_ckpt)
