import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from MeanField import Encoder
from torch.distributions import constraints
import pyro
from sklearn.metrics.pairwise import cosine_similarity

import scipy.optimize
# Clear pyro state and register constraints
pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
subspecies_names = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2", "ammnit", "BB", "oleic-acid", "srfa", "succinic-acid",
    "sucrose", "dieselsoot", "quartz", "corundum", "iron(III)-oxide", "iron(II)-oxide", "quicklime", "rutile"
]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# === Load saved model and test data ===
state = torch.load("./svi/params_sparse/phase2_50k_1e4.pt", map_location=device)
y_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_test.npy").astype(np.float32)
g_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_test.npy").astype(np.float32)

y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device)
g_test = torch.tensor(g_test_np, dtype=torch.float32, device=device)

# === Normalize using training mean/std ===
y_mean = state["y_mean"]
y_std = state["y_std"]
y_test_norm = (y_test - y_mean) / y_std

# === Load A matrix ===
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
chemical_names = A_df.index.tolist()
subspecies = A_df.columns.tolist()
A = torch.tensor(A_df.values, dtype=torch.float32, device=device)

# === Build species → subspecies color mapping ===
colors = plt.cm.tab10.colors
species_colors = {species: colors[i % len(colors)] for i, species in enumerate(chemical_names)}

sub_to_color = {}
for species in chemical_names:
    for sub in A_df.columns[A_df.loc[species] > 0]:
        sub_to_color[sub] = species_colors[species]

# === Encode f* ===
f_encoder = Encoder(y_test.shape[1], A.shape[1]).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_test_norm)
    f_mean = torch.exp(f_mu + 0.5 * f_sigma ** 2)
    g_pred = f_mean @ A.T

# === Convert tensors to numpy ===
g_pred_np = g_pred.cpu().numpy()
g_true_np = g_test.cpu().numpy()
f_star_pred_np = f_mean.cpu().numpy()
f_star_true_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_fstar_test.npy").astype(np.float32)

# === Plot 2-column × 8-row scatterplots with taller individual plots and no axis labels ===
n_subs = len(subspecies)
n_rows, n_cols = 8, 2

fig, axs = plt.subplots(n_rows, n_cols, figsize=(12, 19), constrained_layout=True)
axs = axs.flatten()

for i in range(n_subs):
    mask = ~np.isnan(f_star_true_np[:, i]) & ~np.isnan(f_star_pred_np[:, i])
    t, p = f_star_true_np[mask, i], f_star_pred_np[mask, i]
    r2 = r2_score(t, p)
    rmse = np.sqrt(mean_squared_error(t, p))

    color = sub_to_color.get(subspecies[i], "gray")
    ax = axs[i]
    ax.scatter(t, p, alpha=0.5, color=color, s=10)
    ax.plot([t.min(), t.max()], [t.min(), t.max()], 'k--', linewidth=1)

    # Add info directly inside plot (top left corner)
    label_str = f"{subspecies[i]}  R²={r2:.2f}, RMSE={rmse:.2f}"
    ax.text(0.05, 0.95, label_str,
            transform=ax.transAxes, fontsize=14,
            verticalalignment='top', horizontalalignment='left')

    ax.tick_params(labelsize=14)
    ax.grid(True)

    # Remove axis labels to save space
    ax.set_xticklabels([])
    ax.set_yticklabels([])

# Turn off unused axes
for j in range(n_subs, len(axs)):
    axs[j].axis("off")

# Save and show
#plt.savefig("colored_fstar_scatter_compact.png", dpi=300, bbox_inches="tight")
plt.show()


# Turn off unused axes
for j in range(n_subs, len(axs)):
    axs[j].axis("off")

fig.suptitle("Subspecies Prediction: True vs. Predicted", fontsize=14, y=1.01)
fig.subplots_adjust(hspace=0.4)  # Smaller inter-row spacing
#plt.savefig("./figure1.png", dpi=300, bbox_inches="tight")
plt.show()


V_aligned_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
V_aligned_np = V_aligned_df.values.astype(np.float32)
species_profiles_gt = V_aligned_np @ A.T.cpu().numpy()



# --- 3. Learned vs ground truth subspecies profiles ---
V_learned_np = state["V"].cpu().numpy()
cos_sim = cosine_similarity(V_learned_np.T, V_aligned_np.T)
row_ind, col_ind = scipy.optimize.linear_sum_assignment(1 - cos_sim)
matched_scores = cos_sim[row_ind, col_ind]

# === Build color mapping ===
colors = plt.cm.tab10.colors
species_colors = {species: colors[i % len(colors)] for i, species in enumerate(chemical_names)}

sub_to_color = {}
for species in chemical_names:
    for sub in A_df.columns[A_df.loc[species] > 0]:
        sub_to_color[sub] = species_colors[species]

# === Plot in 2×8 layout ===
fig, axs = plt.subplots(8, 2, figsize=(14, 22), constrained_layout=True)
axs = axs.flatten()

for i, (vi, vj) in enumerate(zip(row_ind, col_ind)):
    color = sub_to_color.get(subspecies_names[vj], "gray")
    ax = axs[i]

    # Plot learned and ground truth profiles
    ax.plot(V_learned_np[:, vi], label="Learned", linewidth=2, color=color)
    ax.plot(V_aligned_np[:, vj], label="Ground Truth", linestyle="--", color="black", linewidth=1.5)

    # Label inside the plot, top-left corner
    label_str = f"{subspecies_names[vj]} CS = {matched_scores[i]:.2f}"
    ax.text(0.5, 0.98, label_str, transform=ax.transAxes,
        fontsize=16, verticalalignment='top', horizontalalignment='center')


    ax.tick_params(labelsize=12)
    ax.grid(True)

# Turn off any extra axes
for j in range(len(row_ind), len(axs)):
    axs[j].axis("off")

# Optional: legend only on first subplot (if desired)
axs[0].legend(loc="upper right", fontsize=11)

# Save and show
plt.savefig("subspecies_profiles_comparison.png", dpi=300, bbox_inches="tight")
plt.show()
