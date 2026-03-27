import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score
import torch
import pyro
from svi_Anew.MeanFieldUnsupervised import Encoder  # Make sure this is correctly imported
from torch.distributions import constraints

from pls.ppca import prob_pca

spc = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0).values  # (N, D)
mg = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0).values  # (N, K)
mg[mg < 0] = np.nan  # mask invalid

# PLS1
pls1_models = joblib.load("./pls/pls12/models/pls1_models_best.pkl")  # dict of per-chemical models
chemical_names = list(pls1_models.keys())
g_pred_pls1 = np.zeros_like(mg)
for i, chem in enumerate(chemical_names):
    g_pred_pls1[:, i] = pls1_models[chem].predict(spc).flatten()

# PLS2
pls2_model = joblib.load("./pls/pls12/models/pls2_model_best.pkl")
g_pred_pls2 = pls2_model.predict(spc)

# PPLS
W_g = np.load("./pls/probPLS/W_g_learned.npy")  
W_y = np.load("./pls/probPLS/W_y_learned.npy")  
B_z = np.load("./pls/probPLS/B_z_learned.npy")  
sigma2 = np.load("./pls/probPLS/sigma2_learned.npy")[0]
m = W_y.shape[1]

# blanks for inference
blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0).values.astype(np.float32)
mu_blank, *_ = prob_pca(blanks, ncomp=20)

# i trained ppls with centered data, need to do it here as  well for inference
spc_centered = spc - mu_blank  # shape: [N, D]

# infer latent variables x_f and x_z from centered spectra 
N = spc_centered.shape[0]
x_f = np.zeros((N, m))
x_z = np.zeros((N, m))
Sigma_f_inv = np.linalg.pinv((W_y.T @ W_y) / sigma2 + np.eye(m) * 1e-2)

Sigma_z_inv = np.linalg.pinv((B_z.T @ B_z) / sigma2 + np.eye(m) * 1e-2)

for i in range(N):
    y_i = spc_centered[i].reshape(-1, 1)  # [D, 1]
    x_f[i] = (Sigma_f_inv @ (W_y.T @ y_i / sigma2)).flatten()
    x_z[i] = (Sigma_z_inv @ (B_z.T @ y_i / sigma2)).flatten()
g_pred_ppls = x_f @ W_g.T  # [N, K]


# svi
pyro.clear_param_store()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load saved parameters
state = torch.load("./svi_Anew/params_newA/svi6_learned_ammnit_100k.pt", map_location=device)
y_mean = state["y_mean"].to(device)
y_std = state["y_std"].to(device)

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A = torch.tensor(A_df.loc[chemical_names].values, dtype=torch.float32, device=device)

A_df_new = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).astype(np.float32)
common = [c for c in chemical_names if c in A_df_new.index]
A_new = torch.tensor(A_df_new.loc[common].values, dtype=torch.float32, device=device)


D, d_f = spc.shape[1], A_new.shape[1]
f_encoder = Encoder(D, d_f, use_sample_type=True).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()


y_test_tensor = torch.tensor(spc, dtype=torch.float32, device=device)
y_test_norm = (y_test_tensor - y_mean) / y_std
sample_type_test = torch.zeros(y_test_tensor.size(0), dtype=torch.float32, device=device)  # real data

f_encoder = Encoder(D, d_f, use_sample_type=True).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_test_norm, sample_type_test)
    f_mean = torch.exp(f_mu + 0.5 * f_sigma**2)
    g_pred_svi = f_mean @ A_new.T

g_pred_svi_np = g_pred_svi.cpu().numpy()




def compute_metrics(y_true, y_pred, name):
    print(f"\n{name} Metrics:")
    r2_list, rmse_list = [], []
    for i in range(y_true.shape[1]):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        if mask.sum() > 0:
            r2 = r2_score(y_true[mask, i], y_pred[mask, i])
            rmse = np.sqrt(mean_squared_error(y_true[mask, i], y_pred[mask, i]))
        else:
            r2, rmse = np.nan, np.nan
        print(f"{chemical_names[i]:4s}: R²={r2:.3f}, RMSE={rmse:.3f}")
        r2_list.append(r2)
        rmse_list.append(rmse)
    print(f"Avg R² = {np.nanmean(r2_list):.3f}, Avg RMSE = {np.nanmean(rmse_list):.3f}")
    return np.array(r2_list), np.array(rmse_list)

metrics = {}
metrics["PLS1"] = compute_metrics(mg, g_pred_pls1, "PLS1")
metrics["PLS2"] = compute_metrics(mg, g_pred_pls2, "PLS2")
metrics["Probabilistic PLS"] = compute_metrics(mg, g_pred_ppls, "Probabilistic PLS")
metrics["SVI"] = compute_metrics(mg, g_pred_svi_np, "SVI")

def plot_model_grid(y_true, y_pred, model_name):
    fig, axs = plt.subplots(3, 3, figsize=(15, 12))
    axs = axs.flatten()
    for i, chem in enumerate(chemical_names):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        t, p = y_true[mask, i], y_pred[mask, i]

        if len(t) == 0:
            axs[i].set_title(f"{chem}\n(No valid data)")
            axs[i].axis("off")
            continue

        r2 = r2_score(t, p)
        rmse = np.sqrt(mean_squared_error(t, p))

        axs[i].scatter(t, p, alpha=0.5)
        axs[i].plot([t.min(), t.max()], [t.min(), t.max()], 'k--')
        axs[i].set_title(f"{chem}\nR²={r2:.2f}, RMSE={rmse:.2f}")
        axs[i].set_xlabel("True")
        axs[i].set_ylabel("Predicted")
        axs[i].grid(True)

    for j in range(len(chemical_names), 9):
        axs[j].axis("off")

    fig.suptitle(f"{model_name} Predictions", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    #plt.savefig(f"{model_name.replace(' ', '_').lower()}_scatter_grid.png", dpi=300)
    plt.show()


#plot_model_grid(mg, g_pred_pls1, "PLS1")
#plot_model_grid(mg, g_pred_pls2, "PLS2")
#plot_model_grid(mg, g_pred_ppls, "Probabilistic PLS")
#plot_model_grid(mg, g_pred_svi_np, "SVI")




import matplotlib.pyplot as plt
import numpy as np

# Filter out EC and get the indices
chemical_names_filtered = [chem for chem in chemical_names if chem != "EC"]
ec_index = chemical_names.index("EC")
species_indices = [i for i in range(len(chemical_names)) if i != ec_index]

# Distinct and readable color mapping
colors = {
    "PLS1": "#D55E00",             # reddish-orange
    "PLS2": "#009E73",             # green
    "Probabilistic PLS": "#0072B2", # blue
    "SVI": "#CC79A7"               # magenta
}

model_preds = {
    "PLS1": g_pred_pls1,
    "PLS2": g_pred_pls2,
    "Probabilistic PLS": g_pred_ppls,
    "SVI": g_pred_svi_np
}


# Create a 2x4 grid (rows=4, cols=2 for vertical layout)
fig, axs = plt.subplots(4, 2, figsize=(10, 14))
axs = axs.flatten()

for plot_idx, (i, chem) in enumerate(zip(species_indices, chemical_names_filtered)):
    t = mg[:, i]
    axs[plot_idx].plot(
        [np.nanmin(t), np.nanmax(t)],
        [np.nanmin(t), np.nanmax(t)],
        'k--', label="Ideal", linewidth=1
    )
    for model, pred in model_preds.items():
        p = pred[:, i]
        mask = ~np.isnan(t) & ~np.isnan(p)
        axs[plot_idx].scatter(
            t[mask], p[mask], alpha=0.5, s=12,
            label=model, color=colors[model]
        )

    axs[plot_idx].set_title(chem, fontsize=12)
    axs[plot_idx].grid(True)
    axs[plot_idx].tick_params(labelsize=10)

# Turn off extra axes if needed
for j in range(len(chemical_names_filtered), len(axs)):
    axs[j].axis("off")

# Get shared legend
handles, labels = axs[0].get_legend_handles_labels()

# Adjust layout
fig.tight_layout(rect=[0, 0.08, 1, 0.96])

# Title
fig.suptitle("Overlay of All Models (excluding EC)", fontsize=15, y=0.985)

# Legend closer & larger
fig.legend(
    handles, labels,
    loc='lower center',
    ncol=5,
    fontsize=14,
    frameon=False,
    bbox_to_anchor=(0.5, 0.01)
)

# Save
#plt.savefig("overlay_all_models_2x4_vertical.png", dpi=300, bbox_inches="tight")
plt.show()


import matplotlib.pyplot as plt

# Use distinct colors from matplotlib's tab10 colormap
color_map = plt.get_cmap("tab10")
colors = {
    "PLS1": color_map(0),
    "PLS2": color_map(1),
    "Probabilistic PLS": color_map(2),
    "SVI": color_map(3)
}

model_preds = {
    "PLS1": g_pred_pls1,
    "PLS2": g_pred_pls2,
    "Probabilistic PLS": g_pred_ppls,
    "SVI": g_pred_svi_np
}

# === Wider figure and more space ===
fig, axs = plt.subplots(3, 3, figsize=(22, 12))  # wider layout
axs = axs.flatten()

for i, chem in enumerate(chemical_names):
    t = mg[:, i]
    ax = axs[i]
    ax.plot([np.nanmin(t), np.nanmax(t)], [np.nanmin(t), np.nanmax(t)], 'k--', label="Ideal", linewidth=1)

    for model, pred in model_preds.items():
        p = pred[:, i]
        mask = ~np.isnan(t) & ~np.isnan(p)
        ax.scatter(t[mask], p[mask], alpha=0.5, s=18, label=model, color=colors[model])

    ax.set_title(chem, fontsize=15)
    ax.set_xlabel("True", fontsize=13)
    ax.set_ylabel("Predicted", fontsize=13)
    ax.tick_params(labelsize=12)
    ax.grid(True)

# Hide unused subplots
for j in range(len(chemical_names), len(axs)):
    axs[j].axis("off")

# Shared legend at the bottom
handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=len(model_preds) + 1, fontsize=14,
           bbox_to_anchor=(0.5, -0.02), frameon=False)

fig.suptitle("Overlay: All Models", fontsize=20)
plt.tight_layout(rect=[0, 0.06, 1, 0.95])
plt.savefig("overlay_all_models_wide_fonts.png", dpi=300, bbox_inches='tight')
plt.show()


# After you have computed mg (true) and the four predictions:
#   g_pred_pls1, g_pred_pls2, g_pred_ppls, g_pred_svi_np
# and defined:
#   chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# pack model predictions into a list of (name, array)
model_preds = [
    ("PLS1",               g_pred_pls1),
    ("PLS2",               g_pred_pls2),
    ("Probabilistic PLS",  g_pred_ppls),
    ("SVI",                g_pred_svi_np),
]

n_compounds = len(chemical_names)  # should be 9
chunk_size  = 3
n_models    = len(model_preds)

# split compounds into chunks of 3
chunks = [chemical_names[i:i+chunk_size] for i in range(0, n_compounds, chunk_size)]
# assume model_preds, mg, chemical_names, chunks, chunk_size, etc. are defined as before

for chunk_idx, comps in enumerate(chunks):
    fig, axes = plt.subplots(chunk_size, n_models, figsize=(4*n_models, 3*chunk_size))
    axes = np.atleast_2d(axes)

    for row, comp in enumerate(comps):
        comp_idx = chemical_names.index(comp)
        y_true = mg[:, comp_idx]

        for col, (model_name, y_pred) in enumerate(model_preds):
            ax = axes[row, col]
            y_p = y_pred[:, comp_idx]

            mask = ~np.isnan(y_true) & ~np.isnan(y_p)
            if mask.sum() == 0:
                ax.set_title(f"{model_name}\n(no data)", fontsize=10)
                ax.axis("off")
                continue

            t, p = y_true[mask], y_p[mask]

            ax.scatter(t, p, alpha=0.5, s=10)
            mn, mx = t.min(), t.max()
            ax.plot([mn, mx], [mn, mx], 'k--', linewidth=1)

            r2   = r2_score(t, p)
            rmse = np.sqrt(mean_squared_error(t, p))
            ax.set_title(f"{model_name}\nR²={r2:.2f}, RMSE={rmse:.2f}", fontsize=10)

            ax.grid(True, linestyle=':', linewidth=0.5)

            # label only edges
            if col == 0:
                ax.set_ylabel(comp, fontsize=9)
            if row == chunk_size - 1:
                ax.set_xlabel("True", fontsize=9)

    fig.suptitle(
        f"Models vs True: Compounds {chunk_idx*chunk_size+1}"
        f"–{chunk_idx*chunk_size+len(comps)}", fontsize=14
    )
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()




import numpy as np
import matplotlib.pyplot as plt

# Replace these with your actual metrics and names
model_names = ["PLS1", "PLS2", "Probabilistic PLS", "SVI"]
color_map = plt.get_cmap("tab10")
model_colors = {
    "PLS1": color_map(0),
    "PLS2": color_map(1),
    "Probabilistic PLS": color_map(2),
    "SVI": color_map(3)
}
# `metrics` is a dictionary returned from your compute_metrics() calls
# Format: metrics[model_name] = (r2_array, rmse_array)
r2_data = np.stack([metrics[m][0] for m in model_names])
rmse_data = np.stack([metrics[m][1] for m in model_names])
# Set negative R² values to 0 for visualization
r2_data = np.where(r2_data < 0, 0, r2_data)

x = np.arange(len(chemical_names))
width = 0.2

# R² bar plot
fig_r2, ax_r2 = plt.subplots(figsize=(14, 6))
for i, model in enumerate(model_names):
    ax_r2.bar(x + i * width, r2_data[i], width, label=model, color=model_colors[model])
ax_r2.set_ylabel("R²", fontsize=13)
ax_r2.set_xticks(x + width * 1.5)
ax_r2.set_xticklabels(chemical_names, fontsize=11)
ax_r2.set_title("R² Comparison Across Models", fontsize=15)
ax_r2.legend(fontsize=11)
ax_r2.grid(axis="y", linestyle="--", alpha=0.6)

# RMSE bar plot
fig_rmse, ax_rmse = plt.subplots(figsize=(14, 6))
for i, model in enumerate(model_names):
    ax_rmse.bar(x + i * width, rmse_data[i], width, label=model, color=model_colors[model])
ax_rmse.set_ylabel("RMSE", fontsize=13)
ax_rmse.set_xticks(x + width * 1.5)
ax_rmse.set_xticklabels(chemical_names, fontsize=11)
ax_rmse.set_title("RMSE Comparison Across Models", fontsize=15)
ax_rmse.legend(fontsize=11)
ax_rmse.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()
