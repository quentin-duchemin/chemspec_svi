import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from MeanFieldA import Encoder
import pyro
from torch.distributions import constraints


state = torch.load("./svi_Anew/params_newA/svi4_learnedAmmnit_100k.pt")

y_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
y_np = y_df.values.astype(np.float32)
y_test = torch.tensor(y_np, dtype=torch.float32)

chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
m = len(chemical_names)


ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu = torch.tensor(ppca["mu"], dtype=torch.float32)
W = torch.tensor(ppca["W"], dtype=torch.float32)
d_x = W.shape[1]
D = y_test.shape[1]


mg_df = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0)
A_df = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).astype(np.float32)
#A_df = pd.DataFrame(np.eye(len(chemical_names), dtype=np.float32),
#                    index=chemical_names, columns=chemical_names)
##Convert to torch tensor
A = torch.tensor(A_df.values, dtype=torch.float32)
print("\nOriginal A.csv overview:")
print(f"- Shape: {A_df.shape}")
print(f"- Row index (compounds): {list(A_df.index)}")
print(f"- Column names (sources): {list(A_df.columns)}")

common_compounds = [col for col in mg_df.columns if col in A_df.index]
A_df_aligned = A_df.loc[common_compounds]

print("\nAligned A matrix overview:")
print(f"- Shape: {A_df_aligned.shape}")
print(f"- Row index (compounds): {list(A_df_aligned.index)}")
print(f"- Column names (sources): {list(A_df_aligned.columns)}")

A = torch.tensor(A_df_aligned.values, dtype=torch.float32)
d_f = A.shape[1]

profiles_df = pd.read_csv("./data/profiles.csv", index_col=0)
profiles = torch.tensor(profiles_df.values, dtype=torch.float32).T  # [D, m]

# laod 
pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])

#phase_3_15k_1e5_betterNu
trained_V = state["V"]  #
f_encoder = Encoder(D, d_f)
x_encoder = Encoder(D, d_x)
f_encoder.load_state_dict(state["f_encoder"])
x_encoder.load_state_dict(state["x_encoder"])
f_encoder.eval(); x_encoder.eval()
y_mean = state["y_mean"]   # Tensor shape [1, D]
y_std  = state["y_std"]     # Tensor shape [1, D]

#reconstruction
with torch.no_grad():
    y_test_norm = (y_test - y_mean) / y_std
    x_mu, _ = x_encoder(y_test_norm)
    f_mu, f_sigma = f_encoder(y_test_norm)
    f_mean = torch.exp(f_mu + 0.5 * f_sigma**2)  # [N, d_f]
    recon_y = mu + x_mu @ W.T + f_mean @ trained_V.T

#plot for random indices (recon_y)
sample_idxs = np.linspace(0, y_test.shape[0]-1, 1, dtype=int)
for idx in sample_idxs:
    plt.figure(figsize=(10, 4))
    plt.plot(y_np[idx], label="True y", linewidth=2)
    plt.plot(recon_y[idx].numpy(), label="Recon y", linestyle="--")
    plt.title(f"Sample #{idx} Reconstruction")
    plt.xlabel("Wavelength Index"); plt.ylabel("Signal")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.show()

#for full spectra
rmse_y = np.sqrt(mean_squared_error(y_np.flatten(), recon_y.numpy().flatten()))
print(f"\n Overall y reconstruction RMSE: {rmse_y:.4f}")

# heatmap
plt.figure(figsize=(10, 5))
sns.heatmap(trained_V, cmap="viridis")
plt.title("Learned V (Phase 2)"); plt.tight_layout(); plt.show()

#compare to the initlization (no ground truth)
aligned_V_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
# Ensure aligned_V matches the trained_V column structure
aligned_subspecies = aligned_V_df.columns.tolist()
trained_subspecies = A_df_aligned.columns.tolist()  # subspecies order from training A

V_fixed_filled = torch.zeros((D, d_f), dtype=torch.float32)

for i, subspecies in enumerate(trained_subspecies):
    if subspecies in aligned_subspecies:
        V_fixed_filled[:, i] = torch.tensor(
            aligned_V_df[subspecies].values, dtype=torch.float32
        )
    else:
        # Fill with zeros or a small baseline
        V_fixed_filled[:, i] = 0.0  # or 1e-5

aligned_V = V_fixed_filled

trained_V_projected = trained_V @ A.T      # [D, m]
aligned_V_projected = aligned_V @ A.T

print("\n mg_df column names (compounds in g):")
print(list(mg_df.columns))

print("\n A_df_aligned row index (compounds in A):")
print(list(A_df_aligned.index))

print("\n V columns (compound profiles):")
print(chemical_names)





cos_sim = cosine_similarity(aligned_V_projected.T, trained_V_projected.T)  # [m, m]
print("\n Cosine similarity of compound profiles (projected V columns):")
for i, val in enumerate(np.diag(cos_sim)):
    print(f"{chemical_names[i]:>4s}: {val:.4f}")

# Unified compound profile comparison (multi-subplot)
trained_V_projected_np = trained_V_projected.numpy()
aligned_V_projected_np = aligned_V_projected.numpy()
profiles_np = profiles.numpy()

n_cols = 3
n_rows = (m + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3 * n_rows))
axs = axs.flatten()

for i, name in enumerate(chemical_names):
    axs[i].plot(profiles_np[:, i], label="Prior Profile (profiles.csv)", linestyle=":", linewidth=2)
    axs[i].plot(aligned_V_projected_np[:, i], label="Init V (aligned)", linestyle="--")
    axs[i].plot(trained_V_projected_np[:, i], label="Learned V", linewidth=2)
    axs[i].set_title(name)
    axs[i].grid(True)
    if i == 0:
        axs[i].legend(fontsize="small", ncol=3)

# Hide any unused axes
for j in range(m, len(axs)):
    axs[j].axis("off")

plt.tight_layout()
plt.show()



#subspecies Profile Comparison
subspecies_names = A_df_aligned.columns.tolist()  # or use saved list if cleaner

n_cols = 3
n_rows = (len(subspecies_names) + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3 * n_rows))
axs = axs.flatten()

for i, subspecies in enumerate(subspecies_names):
    axs[i].plot(aligned_V[:, i].numpy(), label="Init V", linestyle="--")
    axs[i].plot(trained_V[:, i].numpy(), label="Learned V", linewidth=2)
    axs[i].set_title(subspecies)
    axs[i].grid(True)
    if i == 0:
        axs[i].legend(fontsize="small", ncol=2)

for j in range(len(subspecies_names), len(axs)):
    axs[j].axis("off")

plt.suptitle("Subspecies Profile Comparison: Initialized vs Learned", fontsize=16)
plt.tight_layout()
plt.show()
