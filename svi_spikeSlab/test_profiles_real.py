import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from MeanField import Encoder
import pyro
from torch.distributions import constraints


torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
pyro.clear_param_store()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

state = torch.load("./svi_spikeSlab/params/phase3_70k_5e5.pt", map_location=device)
chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
m = len(chemical_names)

y_df   = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
y_np   = y_df.values.astype(np.float32)
y_test = torch.tensor(y_np, dtype=torch.float32, device=device)
N, D   = y_test.shape

ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"],      dtype=torch.float32, device=device)  # [D]
W      = torch.tensor(ppca["W"],       dtype=torch.float32, device=device)  # [D, d_x]
sigma2 = torch.tensor(ppca["var_hat"].item(),
                      dtype=torch.float32, device=device)
d_x    = W.shape[1]

A_df       = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
A_aligned  = A_df.loc[chemical_names]                        # [m, d_f]
A          = torch.tensor(A_aligned.values, device=device)  # [m, d_f]
_, d_f     = A.shape


V_aligned_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
V_aligned    = torch.tensor(V_aligned_df.values, dtype=torch.float32, device=device)  

V_learned     = state["V"].to(device)                                       # [D, d_f]


f_enc = Encoder(D, d_f).to(device)
x_enc = Encoder(D, d_x).to(device)
f_enc.load_state_dict(state["f_encoder"])
x_enc.load_state_dict(state["x_encoder"])
f_enc.eval(); x_enc.eval()

y_mean = state["y_mean"].to(device)  # [1, D]
y_std  = state["y_std"].to(device)   # [1, D]


with torch.no_grad():
    y_norm   = (y_test - y_mean) / y_std
    x_mu, _  = x_enc(y_norm)
    f_mu, f_sig = f_enc(y_norm)
    f_mean   = torch.exp(f_mu + 0.5 * f_sig**2)
    recon_y  = mu + x_mu @ W.T + f_mean @ V_learned.T


idxs = np.linspace(0, N-1, 5, dtype=int)
for idx in idxs:
    plt.figure(figsize=(8,3))
    plt.plot(y_np[idx],       label="True y",  lw=2)
    plt.plot(recon_y[idx].cpu(), "--", label="Recon y")
    plt.title(f"Sample #{idx} (y.-recon)")
    plt.xlabel("Wavelength index"); plt.ylabel("Absorbance")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.show()

rmse = np.sqrt(mean_squared_error(
    y_np.flatten(),
    recon_y.cpu().numpy().flatten()
))
print(f"y - reconstruction RMSE = {rmse:.4f}\n")

plt.figure(figsize=(6,5))
sns.heatmap(V_learned.cpu(), cmap="viridis", cbar_kws={"label":"V_learned value"})
plt.title("Phase-2 learned V"); plt.xlabel("latent idx"); plt.ylabel("wavelength idx")
plt.tight_layout(); plt.show()


profiles_df = pd.read_csv("./data/profiles.csv", index_col=0)
profiles     = torch.tensor(profiles_df.values, dtype=torch.float32).T  # [D, m]


V_satoshi = (V_aligned @ A.T).cpu().numpy()         # [D, m]
V_learned_A = (V_learned @ A.T).cpu().numpy()         # [D, m]
Pref = profiles[:, :m].cpu().numpy()   # [D, m]  (assumes profiles_df.columns match chemical_names)


n_cols = 3
n_rows = (m + n_cols - 1)//n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5*n_cols,3*n_rows))
axs = axs.flatten()
for i,name in enumerate(chemical_names):
    axs[i].plot(Pref[:,i], "k-",  label="profiles.csv",    lw=1)
    axs[i].plot(V_satoshi[:,i], "C1--", label="V satoshi",    lw=2)
    axs[i].plot(V_learned_A[:,i], "C2:",  label="V learned",    lw=2)
    axs[i].set_title(name)
    axs[i].grid(True)
    if i==0:
        axs[i].legend(fontsize="small", ncol=3)
for j in range(m, len(axs)):
    axs[j].axis("off")
plt.tight_layout(); plt.show()


print("Cosine similarities to profiles.csv:")
for i,name in enumerate(chemical_names):
    sim0 = cosine_similarity(Pref[:,i:i+1].T, V_satoshi[:,i:i+1].T)[0,0]
    sim2 = cosine_similarity(Pref[:,i:i+1].T, V_learned_A[:,i:i+1].T)[0,0]
    print(f"{name:>4s}:  V_satoshi={sim0:.3f},  V_learned={sim2:.3f}")
