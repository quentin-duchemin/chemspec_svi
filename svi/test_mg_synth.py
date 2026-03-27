import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from MeanField   import Encoder
from torch.distributions import constraints
import pyro

pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


state = torch.load("./svi/params_sparse/phase2_50k_1e4.pt", map_location=device)
#state = torch.load("./svi_mixture/params_sparse/200k_vlearned_1r5.pt", map_location=device)


#y_train_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_y_test_stratified.npy").astype(np.float32)
#y_train_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
#y_train_np = y_train_df.values.astype(np.float32)

#y_train    = torch.tensor(y_train_np, dtype=torch.float32, device=device)

y_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_test.npy").astype(np.float32)
#y_test_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
#y_test_np = y_test_df.values.astype(np.float32)
g_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_test.npy").astype(np.float32)

y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device)  # [Ntest, D]
g_test = torch.tensor(g_test_np, dtype=torch.float32, device=device)  # [Ntest, m]

#mg_df = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0)
#mg     = mg_df.values.astype(np.float32)
#mg[mg < 0] = np.nan  # replace negatives with NaN
#g_test = torch.tensor(mg, dtype=torch.float32, device=device)  







y_mean = state["y_mean"]   # Tensor shape [1, D]
y_std  = state["y_std"]     # Tensor shape [1, D]
y_test_norm = (y_test - y_mean) / y_std  # [Ntest, D]

# 4) Load A and align
chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
subspecies = list(A_df.columns)  
common = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common].values, dtype=torch.float32, device=device)  # [m, d_f]

f_encoder = Encoder(y_test.shape[1], A.shape[1]).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    #just use y_test if not normalized in training
    f_mu, f_sigma = f_encoder(y_test_norm)  
    f_mean        = torch.exp(f_mu + 0.5 * f_sigma**2)  # E[f*]
    g_pred        = f_mean @ A.T                        # [Ntest, m]


g_pred_np = g_pred.cpu().numpy()
g_true_np = g_test.cpu().numpy()







def plot_scatter_and_metrics(y_true, y_pred, names):
    n = y_true.shape[1]
    n_cols = 3
    n_rows = (n + n_cols - 1) // n_cols
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axs = axs.flatten()

    for i, name in enumerate(names):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        true_vals = y_true[mask, i]
        pred_vals = y_pred[mask, i]

        r2   = r2_score(true_vals, pred_vals)
        rmse = np.sqrt(mean_squared_error(true_vals, pred_vals))

        axs[i].scatter(true_vals, pred_vals, alpha=0.5)
        axs[i].plot([true_vals.min(), true_vals.max()],
                    [true_vals.min(), true_vals.max()],
                    'k--')
        axs[i].set_title(f"{name}\nR²={r2:.2f}, RMSE={rmse:.2f}")
        axs[i].set_xlabel("True")
        axs[i].set_ylabel("Predicted")
        axs[i].grid(True)

    for j in range(i+1, len(axs)):
        axs[j].axis("off")

    plt.tight_layout()
    plt.show()

plot_scatter_and_metrics(g_true_np, g_pred_np, chemical_names)

print("Average R²:   ", np.mean([r2_score(g_true_np[:,i], g_pred_np[:,i]) for i in range(g_true_np.shape[1])]))
print("Average RMSE: ", np.mean([np.sqrt(mean_squared_error(g_true_np[:,i], g_pred_np[:,i])) for i in range(g_true_np.shape[1])]))

print("\nComponent-wise R² and RMSE:")
print("Compound |   R²   |  RMSE")
print("--------------------------------")
r2_list, rmse_list = [], []
for i, name in enumerate(chemical_names):
    mask = ~np.isnan(g_true_np[:, i]) & ~np.isnan(g_pred_np[:, i])
    r2   = r2_score(g_true_np[mask, i], g_pred_np[mask, i])
    rmse = np.sqrt(mean_squared_error(g_true_np[mask, i], g_pred_np[mask, i]))
    r2_list.append(r2)
    rmse_list.append(rmse)
    print(f"{name: <8s}| {r2:7.4f} | {rmse:7.4f}")
print("--------------------------------")
print(f"Average | {np.mean(r2_list):7.4f} | {np.mean(rmse_list):7.4f}")



f_star_true_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_fstar_test.npy").astype(np.float32)
f_star_pred_np = f_mean.detach().cpu().numpy()






import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error


d_f = f_star_true_np.shape[1]
latent_names = subspecies  # e.g., ["f1", "f2", ..., "f16"]

n_cols = 4
n_rows = (d_f + n_cols - 1) // n_cols

# Adjust figsize: wider plots (5), less tall per row (2.5)
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 2.5 * n_rows))
axs = axs.flatten()

for i in range(d_f):
    mask = ~np.isnan(f_star_true_np[:, i]) & ~np.isnan(f_star_pred_np[:, i])
    t = f_star_true_np[mask, i]
    p = f_star_pred_np[mask, i]
    r2 = r2_score(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))

    axs[i].scatter(t, p, alpha=0.5)
    mn, mx = t.min(), t.max()
    axs[i].plot([mn, mx], [mn, mx], "k--", linewidth=1)
    axs[i].set_title(f"{latent_names[i]}  R²={r2:.2f}, RMSE={rmse:.2f}", fontsize=10)
    axs[i].tick_params(labelsize=8)
    axs[i].grid(True)
    axs[i].set_xlabel("")
    axs[i].set_ylabel("")

# Turn off extra axes
for j in range(d_f, len(axs)):
    axs[j].axis("off")

plt.tight_layout()
plt.savefig("fstar_latents_scatter_all_wide.png", dpi=300, bbox_inches='tight')
plt.show()


import torch.nn.functional as F


import torch.nn.functional as F
V = state["V"]  #
V_np = V.cpu().numpy()
cos_01 = F.cosine_similarity(torch.tensor(V_np[:,0]), torch.tensor(V_np[:,1]), dim=0).item()
cos_02 = F.cosine_similarity(torch.tensor(V_np[:,0]), torch.tensor(V_np[:,2]), dim=0).item()
cos_12 = F.cosine_similarity(torch.tensor(V_np[:,1]), torch.tensor(V_np[:,2]), dim=0).item()

print(f"Cosine similarity between Dp0 and Dp1: {cos_01:.4f}")
print(f"Cosine similarity between Dp0 and Dp2: {cos_02:.4f}")
print(f"Cosine similarity between Dp1 and Dp2: {cos_12:.4f}")

import numpy as np
import matplotlib.pyplot as plt

# ---- Replace with your actual arrays ----
# V_np: numpy array of shape [D, 16]
# A:    torch tensor or numpy array of shape [9, 16]

# If A is a torch tensor, convert it:
if 'torch' in str(type(A)):
    A_np = A.cpu().numpy()
else:
    A_np = A

# Example names (adjust if yours differ)
species_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
subspecies_names = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2", "ammnit", "BB",
    "oleic-acid", "srfa", "succinic-acid", "sucrose",
    "dieselsoot", "quartz", "corundum", "iron(III)-oxide", "iron(II)-oxide",
    "quicklime", "rutile"
]

A_T = A_np.T  # shape [16, 9]

species_profiles = V_np @ A_T  # shape [D, 9]

n_species = A_T.shape[1]
ncols = 3
nrows = (n_species + ncols - 1) // ncols
fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows))
axs = axs.flatten()

for i in range(n_species):
    ax = axs[i]
    
    ax.plot(species_profiles[:, i], label=f"{species_names[i]} (species)", linewidth=2, color="black")

    # Overlay the subspecies that contribute to this species
    subspecies_idxs = np.where(A_T[:, i] > 0)[0]
    for idx in subspecies_idxs:
        ax.plot(V_np[:, idx], label=subspecies_names[idx], linestyle='--')

    ax.set_title(f"Species: {species_names[i]}")
    ax.set_xlabel("Spectral Index")
    ax.set_ylabel("Intensity")
    ax.legend(fontsize=10)
    ax.grid(True)

# Hide any unused subplots
for j in range(n_species, len(axs)):
    axs[j].axis('off')

plt.tight_layout()
plt.suptitle("Species Profiles with Subspecies Overlays", fontsize=16, y=1.02)
plt.show()




import numpy as np
import matplotlib.pyplot as plt
aligned_V_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
V_aligned = torch.tensor(aligned_V_df.values, dtype=torch.float32)  # [D, m]


# ---- Replace with your actual arrays ----
# V_aligned: numpy array [D, 16], your ground truth profiles
# A:         torch tensor or numpy array [9, 16]

# If A is a torch tensor, convert it
if 'torch' in str(type(A)):
    A_np = A.cpu().numpy()
else:
    A_np = A

# Names (adjust if needed)
species_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
subspecies_names = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2", "ammnit", "BB",
    "oleic-acid", "srfa", "succinic-acid", "sucrose",
    "dieselsoot", "quartz", "corundum", "iron(III)-oxide", "iron(II)-oxide",
    "quicklime", "rutile"
]

A_T = A_np.T  # [16, 9]

species_profiles_gt = V_aligned @ A_T  # [D, 9]

n_species = A_T.shape[1]
ncols = 3
nrows = (n_species + ncols - 1) // ncols
fig, axs = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows))
axs = axs.flatten()

for i in range(n_species):
    ax = axs[i]
    
    ax.plot(species_profiles_gt[:, i], label=f"{species_names[i]} (species)", linewidth=2, color="black")

    subspecies_idxs = np.where(A_T[:, i] > 0)[0]
    for idx in subspecies_idxs:
        ax.plot(V_aligned[:, idx], label=subspecies_names[idx], linestyle='--')

    ax.set_title(f"Species: {species_names[i]}")
    ax.set_xlabel("Spectral Index")
    ax.set_ylabel("Intensity")
    ax.legend(fontsize=7)
    ax.grid(True)

for j in range(n_species, len(axs)):
    axs[j].axis('off')

plt.tight_layout()
plt.suptitle("Ground Truth Species Profiles (V_aligned @ A.T)", fontsize=16, y=1.02)
plt.show()


V = state["V"]  # shape [D, d_f]
V_np = V.cpu().numpy()

V_aligned_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
V_aligned_np = V_aligned_df.values.astype(np.float32)  # shape [D, d_f]

from sklearn.metrics.pairwise import cosine_similarity

cosine_sim = cosine_similarity(V_np.T, V_aligned_np.T)  # [d_f, d_f]
import seaborn as sns
import matplotlib.pyplot as plt

subspecies_names = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2", "ammnit", "BB",
    "oleic-acid", "srfa", "succinic-acid", "sucrose",
    "dieselsoot", "quartz", "corundum", "iron(III)-oxide", "iron(II)-oxide",
    "quicklime", "rutile"
]


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
import scipy.optimize

# --- Load matrices (assumed done) ---
V_np = state["V"].cpu().numpy()                            # shape [D, 16]
V_aligned_np = pd.read_csv("./data/V_aligned.csv", index_col=0).values  # shape [D, 16]

subspecies_names = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2", "ammnit", "BB",
    "oleic-acid", "srfa", "succinic-acid", "sucrose",
    "dieselsoot", "quartz", "corundum", "iron(III)-oxide", "iron(II)-oxide",
    "quicklime", "rutile"
]

# --- Step 1: Cosine similarity and optimal assignment ---
cos_sim = cosine_similarity(V_np.T, V_aligned_np.T)
row_ind, col_ind = scipy.optimize.linear_sum_assignment(1 - cos_sim)  # maximize cosine similarity
matched_cosine_scores = cos_sim[row_ind, col_ind]

# --- Step 2: Plot spectra side-by-side ---
n = V_np.shape[1]
n_cols = 4
n_rows = (n + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.5 * n_rows))
axs = axs.flatten()

for i, (vi, vj) in enumerate(zip(row_ind, col_ind)):
    ax = axs[i]
    ax.plot(V_np[:, vi], label="Learned", linewidth=2)
    ax.plot(V_aligned_np[:, vj], label="Ground Truth", linestyle="--")
    ax.set_title(f"{subspecies_names[vj]}\nCosSim={matched_cosine_scores[i]:.2f}")
    ax.set_xlabel("Spectral Index")
    ax.set_ylabel("Intensity")
    ax.legend(fontsize=8)
    ax.grid(True)

for j in range(i+1, len(axs)):
    axs[j].axis("off")

plt.suptitle("Spectral Comparison: Learned V vs. V_aligned", fontsize=16, y=1.02)
plt.tight_layout()
plt.show()




# === Focused vertical plot for OC, SO4, Fe ===

import matplotlib.pyplot as plt
import numpy as np

# Use ground truth V_aligned and convert if needed
if isinstance(V_aligned, torch.Tensor):
    V_aligned_np = V_aligned.cpu().numpy()
else:
    V_aligned_np = V_aligned.numpy()

# Ensure A is a NumPy array
if isinstance(A, torch.Tensor):
    A_np = A.cpu().numpy()
else:
    A_np = A

A_T = A_np.T  # [16, 9]
species_profiles_gt = V_aligned_np @ A_T  # [D, 9]

# Select OC, SO4, Fe
species_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
subspecies_names = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2", "ammnit", "BB",
    "oleic-acid", "srfa", "succinic-acid", "sucrose",
    "dieselsoot", "quartz", "corundum", "iron(III)-oxide", "iron(II)-oxide",
    "quicklime", "rutile"
]

selected_species = ["OC", "SO4", "Fe"]
selected_indices = [species_names.index(name) for name in selected_species]

fig, axs = plt.subplots(len(selected_indices), 1, figsize=(13, 18), sharex=True)
if len(selected_indices) == 1:
    axs = [axs]  # Ensure iterable

for ax, i in zip(axs, selected_indices):
    # Plot species profile (ground truth) in black
    ax.plot(
        species_profiles_gt[:, i],
        label=f"{species_names[i]} (GT)",
        linewidth=3,
        color="black"
    )

    # Overlay relevant subspecies profiles
    subspecies_idxs = np.where(A_T[:, i] > 0)[0]
    for idx in subspecies_idxs:
        ax.plot(
            V_aligned_np[:, idx],
            label=subspecies_names[idx],
            linestyle='--',
            linewidth=3
        )

    ax.set_title(f"Species: {species_names[i]}", fontsize=18, pad=10)
    ax.set_ylabel("Intensity", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.grid(True)
    ax.legend(fontsize=15, handlelength=3, handletextpad=1.5, markerscale=1.5)

# Shared x-label
axs[-1].set_xlabel("Spectral Index", fontsize=16)

# Adjust layout and main title
plt.tight_layout()
plt.suptitle("Ground Truth Species Profiles: OC, SO4, Fe", fontsize=20, y=1.03)

# Save and display
plt.savefig("species_OC_SO4_Fe.png", dpi=300, bbox_inches='tight')
plt.show()
