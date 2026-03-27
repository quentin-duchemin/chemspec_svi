import torch
import pyro
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
import numpy as np
import pandas as pd
from svi.MeanField import MeanFieldVAE, Encoder

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pyro.clear_param_store()
print("Using device:", device)


ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"], dtype=torch.float32, device=device)
W      = torch.tensor(ppca["W"],  dtype=torch.float32, device=device)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]


state_path = "./svi/params_synth_1/phase3_150k_1e5_fixV.pt"
state = torch.load(state_path, map_location=device)
y_mean, y_std = state["y_mean"].to(device), state["y_std"].to(device)
V       = state["V"].to(device)
theta   = state["theta"].to(device)
alpha   = state["alpha"].to(device)
nu0     = state["nu0"].to(device)
sigma0  = state["sigma0"].to(device)
beta    = state["beta"].to(device)

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
A = torch.tensor(A_df.loc[chemical_names].values, dtype=torch.float32, device=device)

y_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_y_train.npy")
f_star_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_fstar_train.npy")
g_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_g_train.npy")

y_train = torch.tensor(y_np, dtype=torch.float32, device=device)
f_star = torch.tensor(f_star_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_np, dtype=torch.float32, device=device)
N_train, D = y_train.shape

# project f_star back into A space
def redistribute_projection(f_star, A):
    AAT_inv = torch.linalg.pinv(A @ A.T)
    projector = A.T @ AAT_inv @ A
    return f_star @ projector.T

def redistribute_f_star(f_star_tensor, A_df_full, verbose=True):

    print("Starting redistribution of f_star based on A structure")
    f_star_corrected = f_star_tensor.clone()

    species_to_idx = {name: idx for idx, name in enumerate(A_df_full.columns)}
    compound_to_subs_indices = {
        compound: [species_to_idx[spec] for spec in A_df_full.columns if A_df_full.loc[compound, spec] > 0]
        for compound in A_df_full.index
    }

    for compound, subs_indices in compound_to_subs_indices.items():
        if len(subs_indices) == 1:
            idx = subs_indices[0]
            f_mean = f_star_tensor[:, idx].mean().item()
            if verbose:
                print(f"Skipping '{compound}' (only one subspecies: {A_df_full.columns[idx]}) → f* mean = {f_mean:.4f}")
            continue

        #mean of all "correct" fstar
        means = [f_star_tensor[:, idx].mean().item() for idx in subs_indices]
        best_idx = subs_indices[np.argmax(means)]
        best_col = A_df_full.columns[best_idx]
        ref_weight = A_df_full.loc[compound, best_col]

        if verbose:
            print(f"\nRedistributing for compound '{compound}':")
            print(f"  - Subspecies indices: {subs_indices}")
            print(f"  - Means: {[f'{m:.4f}' for m in means]}")
            print(f"  Reference: {best_col} (idx={best_idx}, mean={means[np.argmax(means)]:.4f})")

        for target_idx in subs_indices:
            if target_idx == best_idx:
                continue  # skip the reference

            target_col = A_df_full.columns[target_idx]
            target_weight = A_df_full.loc[compound, target_col]

            if target_weight == 0 or ref_weight == 0:
                continue

            scale = target_weight / ref_weight
            f_star_corrected[:, target_idx] = f_star_tensor[:, best_idx] * scale
            
    return f_star_corrected

#f_star_redist = redistribute_f_star(f_star, A_df)
f_star_redist = redistribute_projection(f_star, A)






# retrain fencoder to fit new redistributed fstar
f_encoder = Encoder(y_train.shape[1], A.shape[1]).to(device)
f_encoder.load_state_dict(state["f_encoder"])  # Warm start
f_encoder.train()
opt = torch.optim.Adam(f_encoder.parameters(), lr=1e-5)
loss_fn = torch.nn.MSELoss()

print("\nPhase 4: Re-training f_encoder on redistributed f*…")
for epoch in range(60_000):
    y_norm = (y_train - y_mean) / y_std
    mu_pred, _ = f_encoder(y_norm)
    loss = loss_fn(mu_pred, torch.log(f_star_redist + 1e-6))
    opt.zero_grad(); loss.backward(); opt.step()
    if epoch % 2000 == 0:
        print(f"  Epoch {epoch:5d} | MSE={loss.item():.6f}")
f_encoder.eval()


import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error

f_star_true_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_fstar_train.npy").astype(np.float32)

#normalize y_train again, predict redistributed f_star
y_train_norm = (y_train - y_mean) / y_std
with torch.no_grad():
    f_mu_new, f_std_new = f_encoder(y_train_norm)
    f_star_pred_np = torch.exp(f_mu_new + 0.5 * f_std_new**2).cpu().numpy()

d_f = f_star_true_np.shape[1]
latent_names = list(A_df.columns)
n_cols = 4
n_rows = (d_f + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
axs = axs.flatten()

for i in range(d_f):
    t = f_star_true_np[:, i]
    p = f_star_pred_np[:, i]
    mask = ~np.isnan(t) & ~np.isnan(p)
    t, p = t[mask], p[mask]
    r2   = r2_score(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))

    axs[i].scatter(t, p, alpha=0.5, s=5)
    mn, mx = min(t.min(), p.min()), max(t.max(), p.max())
    axs[i].plot([mn, mx], [mn, mx], "k--", lw=1)
    axs[i].set_title(f"{latent_names[i]}\nR²={r2:.2f}, RMSE={rmse:.2f}", fontsize=9)
    axs[i].set_xlabel("True f*")
    axs[i].set_ylabel("Pred f* (Redist-Trained)")
    axs[i].grid(True, ls=":")

for j in range(d_f, len(axs)):
    axs[j].axis("off")

plt.tight_layout()
plt.suptitle("Predicted $f^*$ after Redistribution Training vs True $f^*$", fontsize=14, y=1.03)
plt.show()





vae = MeanFieldVAE(D, d_f, d_x, y_mean, y_std, V, A, W, mu, sigma2,
                   nu0, sigma0, theta, alpha, beta).to(device)

vae.f_encoder.load_state_dict(f_encoder.state_dict())
vae.x_encoder.load_state_dict(state["x_encoder"])

optimizer = Adam({"lr": 1e-5})
svi = SVI(vae.model, vae.guide, optimizer, loss=Trace_ELBO())

print("\nFine-tuning full model using redistributed f*…")
for step in range(60_000):
    loss = svi.step(y_train, g_train)
    if step % 1000 == 0:
        print(f"[{step:5d}] ELBO loss = {loss / y_train.numel():.6f}")

torch.save({
    "f_encoder": vae.f_encoder.state_dict(),
    "x_encoder": vae.x_encoder.state_dict(),
    "V": V.cpu(),
    #"V": pyro.param("V").detach().cpu(),
    "theta": pyro.param("theta").detach().cpu(),
    "alpha": pyro.param("alpha").detach().cpu(),
    "nu0": pyro.param("nu0").detach().cpu(),
    "sigma0": pyro.param("sigma0").detach().cpu(),
    "beta": pyro.param("beta").detach().cpu(),
    "y_mean": y_mean.cpu(),
    "y_std": y_std.cpu()
}, "./svi/params_synth_1/phase4_redist_fixV_20k.pt")

print("Phase 4 model saved.")
