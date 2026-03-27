import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

from MeanFieldSpline import Encoder
import pyro
from torch.distributions import constraints


state = torch.load("./svi_spline/params_real/phase3_50k_1e4.pt", map_location="cpu")

#y_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_test.npy").astype(np.float32)
#y_test = torch.tensor(y_test_np, dtype=torch.float32)
y_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)


y_test_np = y_df.values.astype(np.float32)
y_test = torch.tensor(y_test_np, dtype=torch.float32)

chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
m = len(chemical_names)

ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu = torch.tensor(ppca["mu"], dtype=torch.float32)
W = torch.tensor(ppca["W"], dtype=torch.float32)
d_x = W.shape[1]
D = y_test.shape[1]


#g_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_test.npy").astype(np.float32)
#
#g_df = pd.DataFrame(g_test_np, columns=chemical_names)
g_df = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0)
# Load new A (m x d_f)
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)

print("\nOriginal A.csv overview:")
print(f"- Shape: {A_df.shape}")
print(f"- Row index (compounds): {list(A_df.index)}")
print(f"- Column names (sources): {list(A_df.columns)}")

common_compounds = [col for col in g_df.columns if col in A_df.index]
A_df_aligned = A_df.loc[common_compounds]

print("\nAligned A matrix overview:")
print(f"- Shape: {A_df_aligned.shape}")
print(f"- Row index (compounds): {list(A_df_aligned.index)}")
print(f"- Column names (sources): {list(A_df_aligned.columns)}")

A = torch.tensor(A_df_aligned.values, dtype=torch.float32)
d_f = A.shape[1]
pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
#phase2_lr3e4_20k
#phase_3_20k_1e5
M = state["M"]
U = state["U"]
trained_V = U@M
y_mean = state["y_mean"]   # Tensor shape [1, D]
y_std  = state["y_std"]     # Tensor shape [1, D]

f_encoder = Encoder(D, d_f)
x_encoder = Encoder(D, d_x)
f_encoder.load_state_dict(state["f_encoder"])
x_encoder.load_state_dict(state["x_encoder"])
f_encoder.eval(); x_encoder.eval()





#f*, g, y reconstruction 
with torch.no_grad():
    y_test_norm = (y_test - y_mean) / y_std
    x_mu, _ = x_encoder(y_test_norm)
    f_mu, f_sigma = f_encoder(y_test_norm)
    f_mean = torch.exp(f_mu + 0.5 * f_sigma**2)  # [N, d_f]
    g_pred = f_mean @ A.T                        # [N, m]
    V_compound = trained_V @ A.T       # [D, m]
    recon_y = mu + x_mu @ W.T + g_pred @ V_compound.T
    #recon_y = mu + x_mu @ W.T + f_mean @ trained_V.T

# reconstructions
sample_idxs = np.linspace(0, y_test.shape[0]-1, 5, dtype=int)
for idx in sample_idxs:
    plt.figure(figsize=(10, 4))
    plt.plot(y_test_np[idx], label="True y", linewidth=2)
    plt.plot(recon_y[idx].numpy(), label="Recon y", linestyle="--")
    plt.title(f"Sample #{idx} Reconstruction")
    plt.xlabel("Wavelength Index"); plt.ylabel("Signal")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.show()

rmse_y = np.sqrt(mean_squared_error(y_test_np.flatten(), recon_y.numpy().flatten()))
print(f"Overall y reconstruction RMSE: {rmse_y:.4f}")

#heatmap
plt.figure(figsize=(10, 5))
sns.heatmap(trained_V.detach().numpy(), cmap="viridis")
plt.title("Learned V (Phase 2)")
plt.tight_layout(); plt.show()

#Per-compound spectra comparison: Original (aligned) vs Learned V
aligned_V_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
aligned_V = torch.tensor(aligned_V_df.values, dtype=torch.float32)  # [D, m]


# (projected) learned V to compound space using A
trained_V_projected = trained_V @ A.T  # [D, m]
aligned_V_projected = aligned_V @ A.T

trained_V_projected = trained_V_projected.detach().numpy()
aligned_V_projected = aligned_V_projected.detach().numpy()
print("aligned_V:", aligned_V.shape)
print("trained_V_projected:", trained_V_projected.shape)


cos_sim = cosine_similarity(aligned_V_projected.T, trained_V_projected.T)  # [m, m]
print("\nCosine similarity of compound profiles (columns of V):")
for i, val in enumerate(np.diag(cos_sim)):
    print(f"{chemical_names[i]:>4s}: {val:.4f}")

# Unified compound profile comparison (multi-subplot)
profiles_df = pd.read_csv("./data/profiles.csv", index_col=0)
profiles = torch.tensor(profiles_df.values, dtype=torch.float32).T  # [D, m]
profiles_np = profiles.numpy()

n_cols = 3
n_rows = (m + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3 * n_rows))
axs = axs.flatten()

for i, name in enumerate(chemical_names):
    axs[i].plot(profiles_np[:, i], label="Prior Profile (profiles.csv)", linestyle=":", linewidth=2)
    axs[i].plot(aligned_V_projected[:, i], label="Init V (aligned)", linestyle="--")
    axs[i].plot(trained_V_projected[:, i], label="Learned V", linewidth=2)
    axs[i].set_title(name)
    axs[i].grid(True)
    if i == 0:
        axs[i].legend(fontsize="small", ncol=3)

# Hide any unused axes
for j in range(m, len(axs)):
    axs[j].axis("off")

plt.tight_layout()
plt.show()

