import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from MeanFieldReal import Encoder
import pyro
from torch.distributions import constraints
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

y_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0)
y_np = y_df.values.astype(np.float32)
g_np = g_df.values.astype(np.float32)
g_np[g_np < 0] = np.nan

chemical_names = g_df.columns.tolist()
sample_cluster_names = y_df.index.tolist()
sample_cluster_names = [f"MTL_{i}" for i in y_df.index.tolist()]

m = g_np.shape[1]
y_test = torch.tensor(y_np, dtype=torch.float32)
y_test_np = y_np
A = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32).values
A = torch.tensor(A, dtype=torch.float32)
d_f = A.shape[1]

ppca = np.load("./ppca/saved_parameters_clustered/ppca_parameters_clustered.npz")
mu = torch.tensor(ppca["mu"], dtype=torch.float32)
clusters = ppca["clusters"].tolist()
W_dict = {c: torch.tensor(ppca[f"W_{c}"], dtype=torch.float32) for c in clusters}

# cconvert cluster names to ids
name_to_id = {name: i for i, name in enumerate(clusters)}
cluster_ids = torch.tensor([name_to_id[name] for name in sample_cluster_names], dtype=torch.long)
W_tensor = torch.stack([W_dict[c] for c in clusters])  # [K, D, d_x]
d_x = W_tensor.shape[2]
D = y_test.shape[1]


pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
state = torch.load("./svi_real/params_real/phase2_V_clustered.pt", map_location="cpu")

f_encoder = Encoder(D, d_f)
x_encoder = Encoder(D, d_x)
f_encoder.load_state_dict(state["f_encoder"])
x_encoder.load_state_dict(state["x_encoder"])
f_encoder.eval(); x_encoder.eval()

pyro.get_param_store().set_state(state["param_store"])
trained_V = pyro.param("V").detach()  # [D, d_f]


with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_test)
    f_exp = torch.exp(f_mu + 0.5 * f_sigma**2)
    g_pred = f_exp @ A.T
    x_mu, _ = x_encoder(y_test)

    W_chosen = W_tensor[cluster_ids]  # [N, D, d_x]
    #recon_x = torch.bmm(W_chosen.transpose(1, 2), x_mu.unsqueeze(2)).squeeze(2)  # [N, D]
    recon_x = torch.bmm(W_chosen, x_mu.unsqueeze(2)).squeeze(2)  # [N, D]

    recon_f = f_exp @ trained_V.T  # [N, D]
    recon_y = mu + recon_x + recon_f  # [N, D]

# True g and f* 
mg = g_np
mg_tensor = torch.tensor(np.nan_to_num(mg, nan=0.0), dtype=torch.float32)


def plot_scatter_and_metrics(y_true, y_pred, names):
    r2_list, rmse_list = [], []
    n = y_true.shape[1]
    n_cols = 3
    n_rows = (n + n_cols - 1) // n_cols
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axs = axs.flatten()

    for i in range(n):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        if np.sum(mask) == 0:
            axs[i].axis("off")
            r2_list.append(np.nan)
            rmse_list.append(np.nan)
            continue

        true_vals = y_true[mask, i]
        pred_vals = y_pred[mask, i]

        r2 = r2_score(true_vals, pred_vals)
        rmse = np.sqrt(mean_squared_error(true_vals, pred_vals))
        r2_list.append(r2)
        rmse_list.append(rmse)

        axs[i].scatter(true_vals, pred_vals, alpha=0.5)
        axs[i].plot([true_vals.min(), true_vals.max()], [true_vals.min(), true_vals.max()], 'k--')
        axs[i].set_title(f"{names[i]}\nR²={r2:.2f}, RMSE={rmse:.2f}")
        axs[i].set_xlabel("True")
        axs[i].set_ylabel("Predicted")
        axs[i].grid(True)

    for j in range(i + 1, len(axs)):
        axs[j].axis('off')

    plt.tight_layout()
    plt.show()

    print("\nComponent-wise R² and RMSE:")
    for name, r2, rmse in zip(names, r2_list, rmse_list):
        print(f"{name: <6} | R²: {r2:.4f} | RMSE: {rmse:.4f}")

    print("-" * 40)
    print(f"Average R²:   {np.nanmean(r2_list):.4f}")
    print(f"Average RMSE: {np.nanmean(rmse_list):.4f}")

plot_scatter_and_metrics(g_np, g_pred.numpy(), chemical_names)

plt.figure(figsize=(10, 5))
plt.hist(f_exp.numpy().flatten(), bins=100, alpha=0.5, label="Predicted f*", density=True)
plt.title("Distribution of Predicted f*")
plt.xlabel("f* Value")
plt.ylabel("Density")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# RMSE
rmse_y = np.sqrt(mean_squared_error(y_test_np.flatten(), recon_y.numpy().flatten()))
print(f"\nTotal y reconstruction RMSE: {rmse_y:.4f}")

sample_idxs = np.linspace(0, len(y_test_np) - 1, 5, dtype=int)
for idx in sample_idxs:
    plt.figure(figsize=(10, 4))
    plt.plot(y_test_np[idx], label="True y")
    plt.plot(recon_y[idx].numpy(), label="Recon y", linestyle="--")
    plt.title(f"Reconstruction for Sample #{idx}")
    plt.xlabel("Wavelength Index"); plt.ylabel("Signal")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.show()

# V projection comparison 
aligned_V_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
aligned_V = torch.tensor(aligned_V_df.values, dtype=torch.float32)
trained_V_proj = trained_V @ A.T
aligned_V_proj = aligned_V @ A.T
cos_sim = cosine_similarity(aligned_V_proj.T, trained_V_proj.T)

print("\nCosine similarity between original and learned compound profiles:")
for i, val in enumerate(np.diag(cos_sim)):
    print(f"{chemical_names[i]:>4}: {val:.4f}")

for i, name in enumerate(chemical_names):
    plt.figure(figsize=(8, 4))
    plt.plot(aligned_V_proj[:, i], label="Original V")
    plt.plot(trained_V_proj[:, i], linestyle="--", label="Learned V")
    plt.title(f"Compound Spectrum for {name}")
    plt.xlabel("Wavelength Index"); plt.ylabel("Value")
    plt.legend(); plt.grid(True); plt.tight_layout()
    plt.show()



#clusterwise breakdown:

import collections
from sklearn.metrics import mean_squared_error

cluster_rmse = collections.defaultdict(list)
for idx, name in enumerate(sample_cluster_names):
    rmse = mean_squared_error(y_test_np[idx], recon_y[idx].numpy())
    cluster_rmse[name].append(rmse)

for name in set(sample_cluster_names):
    vals = cluster_rmse[name]
    print(f"Cluster {name}: Avg RMSE = {np.mean(vals):.4f} over {len(vals)} samples")
