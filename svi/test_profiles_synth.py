import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.metrics.pairwise import cosine_similarity
import scipy.optimize
from MeanField import Encoder
from torch.distributions import constraints
import pyro

# --- Setup ---
pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --- Load model state ---
state = torch.load("./svi/params_sparse/phase2_50k_1e4.pt", map_location=device)
y_mean, y_std = state["y_mean"], state["y_std"]

# --- Load A matrix and names ---
chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
subspecies_names = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2", "ammnit", "BB", "oleic-acid", "srfa", "succinic-acid",
    "sucrose", "dieselsoot", "quartz", "corundum", "iron(III)-oxide", "iron(II)-oxide", "quicklime", "rutile"
]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
A = torch.tensor(A_df.loc[chemical_names].values, dtype=torch.float32, device=device)

# --- Load test data ---
y_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_test.npy").astype(np.float32)
g_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_test.npy").astype(np.float32)
f_star_true_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_fstar_test.npy").astype(np.float32)

y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device)
g_test = torch.tensor(g_test_np, dtype=torch.float32, device=device)
y_test_norm = (y_test - y_mean) / y_std

# --- Load and use f_encoder ---
f_encoder = Encoder(y_test.shape[1], A.shape[1]).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_test_norm)
    f_mean = torch.exp(f_mu + 0.5 * f_sigma**2)
    g_pred = f_mean @ A.T

g_true_np = g_test.cpu().numpy()
g_pred_np = g_pred.cpu().numpy()

# --- 1. MG prediction vs ground truth ---
def plot_mg_scatter(y_true, y_pred, names):
    n_cols, n = 3, y_true.shape[1]
    n_rows = (n + n_cols - 1) // n_cols
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axs = axs.flatten()
    for i, name in enumerate(names):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        t, p = y_true[mask, i], y_pred[mask, i]
        r2, rmse = r2_score(t, p), np.sqrt(mean_squared_error(t, p))
        axs[i].scatter(t, p, alpha=0.5)
        axs[i].plot([t.min(), t.max()], [t.min(), t.max()], 'k--')
        axs[i].set_title(f"{name}\nR²={r2:.2f}, RMSE={rmse:.2f}")
        axs[i].set_xlabel("True")
        axs[i].set_ylabel("Predicted")
        axs[i].grid(True)
    for j in range(i+1, len(axs)): axs[j].axis("off")
    plt.tight_layout(); plt.suptitle("MG Prediction vs Ground Truth", fontsize=16, y=1.02)
    plt.show()

plot_mg_scatter(g_true_np, g_pred_np, chemical_names)

# --- 2. Ground truth subspecies → species profiles ---
V_aligned_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
V_aligned_np = V_aligned_df.values.astype(np.float32)
species_profiles_gt = V_aligned_np @ A.T.cpu().numpy()

def plot_species_profiles(V, A_T, title, color="black", linestyle="--"):
    n_species = A_T.shape[1]
    n_cols = 3
    n_rows = (n_species + n_cols - 1) // n_cols
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3 * n_rows))
    axs = axs.flatten()
    for i in range(n_species):
        axs[i].plot(V @ A_T[:, i], label="Species", color=color, linewidth=2)
        for idx in np.where(A_T[:, i] > 0)[0]:
            axs[i].plot(V[:, idx], label=subspecies_names[idx], linestyle=linestyle)
        axs[i].set_title(f"Species: {chemical_names[i]}")
        axs[i].set_xlabel("Spectral Index")
        axs[i].set_ylabel("Intensity")
        axs[i].legend(fontsize=7)
        axs[i].grid(True)
    for j in range(n_species, len(axs)): axs[j].axis("off")
    plt.tight_layout()
    plt.suptitle(title, fontsize=16, y=1.02)
    plt.show()

plot_species_profiles(V_aligned_np, A.T.cpu().numpy(), "Ground Truth Subspecies → Species")

# --- 3. Learned vs ground truth subspecies profiles ---
V_learned_np = state["V"].cpu().numpy()
cos_sim = cosine_similarity(V_learned_np.T, V_aligned_np.T)
row_ind, col_ind = scipy.optimize.linear_sum_assignment(1 - cos_sim)
matched_scores = cos_sim[row_ind, col_ind]

fig, axs = plt.subplots(4, 4, figsize=(20, 12))
axs = axs.flatten()
for i, (vi, vj) in enumerate(zip(row_ind, col_ind)):
    axs[i].plot(V_learned_np[:, vi], label="Learned", linewidth=2)
    axs[i].plot(V_aligned_np[:, vj], label="Ground Truth", linestyle="--")
    axs[i].set_title(f"{subspecies_names[vj]}\nCosSim={matched_scores[i]:.2f}")
    axs[i].legend(fontsize=8)
    axs[i].grid(True)
for j in range(len(row_ind), len(axs)): axs[j].axis("off")
plt.suptitle("Learned vs Ground Truth Subspecies Profiles", fontsize=16, y=1.02)
plt.tight_layout()
plt.show()
# --- 4. Learned species profiles vs ground truth species profiles ---
V_species_gt = V_aligned_np @ A.T.cpu().numpy()
V_species_learned = V_learned_np @ A.T.cpu().numpy()

n_species = V_species_gt.shape[1]
n_cols = 3
n_rows = (n_species + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3 * n_rows))
axs = axs.flatten()

for i in range(n_species):
    axs[i].plot(V_species_gt[:, i], label="Ground Truth", linestyle="--", linewidth=2)
    axs[i].plot(V_species_learned[:, i], label="Learned", linewidth=2)
    axs[i].set_title(f"{chemical_names[i]}")
    axs[i].set_xlabel("Spectral Index")
    axs[i].set_ylabel("Intensity")
    axs[i].legend(fontsize=8)
    axs[i].grid(True)

for j in range(n_species, len(axs)):
    axs[j].axis('off')

plt.tight_layout()
plt.suptitle("Species Profiles: Learned vs Ground Truth", fontsize=16, y=1.02)
plt.show()


from sklearn.metrics import r2_score, mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

# --- f* R² and RMSE ---
f_star_r2_rmse = []
for i, name in enumerate(subspecies_names):
    r2 = r2_score(f_star_true_np[:, i], f_mean[:, i].cpu().numpy())
    rmse = mean_squared_error(f_star_true_np[:, i], f_mean[:, i].cpu().numpy()) ** 0.5

    f_star_r2_rmse.append({"Subspecies": name, "R²": r2, "RMSE": rmse})
f_star_df = pd.DataFrame(f_star_r2_rmse)
print("\n=== f* R² and RMSE ===")
print(f_star_df)


def plot_fstar_scatter(f_true, f_pred, subspecies_names):
    import matplotlib.pyplot as plt
    from sklearn.metrics import r2_score, mean_squared_error

    n_cols = 4
    n_subs = len(subspecies_names)
    n_rows = (n_subs + n_cols - 1) // n_cols

    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows), constrained_layout=True)
    axs = axs.flatten()

    for i, name in enumerate(subspecies_names):
        t = f_true[:, i]
        p = f_pred[:, i]
        r2 = r2_score(t, p)
        rmse = np.sqrt(mean_squared_error(t, p))

        axs[i].scatter(t, p, alpha=0.5)
        axs[i].plot([t.min(), t.max()], [t.min(), t.max()], 'k--')
        axs[i].set_title(f"{name}\nR²={r2:.2f}, RMSE={rmse:.2f}", fontsize=10)
        axs[i].set_xlabel("True", fontsize=9, labelpad=5)
        axs[i].set_ylabel("Predicted", fontsize=9, labelpad=5)
        axs[i].tick_params(axis='both', labelsize=8)
        axs[i].grid(True)

    for j in range(len(subspecies_names), len(axs)):
        axs[j].axis("off")

    fig.suptitle("f* Prediction vs Ground Truth", fontsize=16, y=1.02)
    plt.show()

plot_fstar_scatter(f_star_true_np, f_mean.cpu().numpy(), subspecies_names)
# --- MG R² and RMSE ---
mg_r2_rmse = []
for i, name in enumerate(chemical_names):
    r2 = r2_score(g_test_np[:, i], g_pred_np[:, i])
    rmse = mean_squared_error(g_test_np[:, i], g_pred_np[:, i]) ** 0.5

    mg_r2_rmse.append({"Compound": name, "R²": r2, "RMSE": rmse})
mg_df = pd.DataFrame(mg_r2_rmse)
print("\n=== MG R² and RMSE ===")
print(mg_df)

# --- Cosine Similarity (Subspecies) ---
sub_cos = cosine_similarity(V_learned_np.T, V_aligned_np.T)
sub_cos_df = pd.DataFrame(sub_cos, index=subspecies_names, columns=subspecies_names)
print("\n=== Cosine Similarity: Subspecies ===")
print(sub_cos_df)
from sklearn.metrics.pairwise import cosine_similarity

# Compute cosine similarity only along diagonal
sub_cosines = []
for i in range(V_learned_np.shape[1]):
    sim = cosine_similarity(V_learned_np[:, i].reshape(1, -1),
                            V_aligned_np[:, i].reshape(1, -1))[0, 0]
    sub_cosines.append((subspecies_names[i], sim))

# Print as table
print("\nCosine Similarities — Subspecies (same index):")
print(f"{'Subspecies':<20} {'CosineSim':>10}")
print("-" * 32)
for name, score in sub_cosines:
    print(f"{name:<20} {score:10.4f}")
print("-" * 32)
print(f"{'Average':<20} {np.mean([s for _, s in sub_cosines]):10.4f}")



species_cosines = []
for i in range(V_species_gt.shape[1]):
    sim = cosine_similarity(V_species_gt[:, i].reshape(1, -1),
                            V_species_learned[:, i].reshape(1, -1))[0, 0]
    species_cosines.append((chemical_names[i], sim))

# Print as table
print("\nCosine Similarities — Species (same index):")
print(f"{'Species':<10} {'CosineSim':>10}")
print("-" * 24)
for name, score in species_cosines:
    print(f"{name:<10} {score:10.4f}")
print("-" * 24)
print(f"{'Average':<10} {np.mean([s for _, s in species_cosines]):10.4f}")
