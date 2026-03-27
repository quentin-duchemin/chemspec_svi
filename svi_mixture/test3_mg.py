import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from MeanFieldMixture3 import MixtureEncoder
import pyro
from torch.distributions import constraints

pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

state = torch.load("./svi_mixture/params_synth/mix_90k_k10_1e5_sparse3.pt", map_location=device)

#y_test_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_y_test_stratified.npy").astype(np.float32)
#g_test_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_g_test_stratified.npy").astype(np.float32)

y_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
g_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)

#y_test_np = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0).values.astype(np.float32)
#g_test_np = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv",     index_col=0).values.astype(np.float32)

f_star_true_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_fstar_train.npy").astype(np.float32)
#f_star_true_np = np.load("./data/synthetic_data_1ColumnEven/synthetic_fstar_test_stratified.npy").astype(np.float32)

y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device)
g_test = torch.tensor(g_test_np, dtype=torch.float32, device=device)

y_mean = state["y_mean"]
y_std = state["y_std"]
y_test_norm = (y_test - y_mean) / y_std

chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
subspecies = list(A_df.columns)
A = torch.tensor(A_df.loc[chemical_names].values, dtype=torch.float32, device=device)

D = y_test.shape[1]
d_f = A.shape[1]
K = state["pi_logits"].shape[0]
f_encoder = MixtureEncoder(D, d_f, K).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    f_logits, f_mu, f_sigma = f_encoder(y_test_norm)
    q_pi = torch.softmax(f_logits, dim=-1)  # [N, K]
    f_mean = torch.exp(f_mu + 0.5 * f_sigma**2)  # [N, d_f, K]
    f_expected = (f_mean * q_pi.unsqueeze(1)).sum(dim=-1)  # [N, d_f]
    g_pred = f_expected @ A.T

    f_star_pred_np = f_expected.cpu().numpy()
    g_pred_np = g_pred.cpu().numpy()
    g_true_np = g_test.cpu().numpy()

def plot_scatter_and_metrics(y_true, y_pred, names, title=""):
    n = y_true.shape[1]
    n_cols = 3
    n_rows = (n + n_cols - 1) // n_cols
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    axs = axs.flatten()
    plot_idx = 0

    for i, name in enumerate(names):
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        true_vals = y_true[mask, i]
        pred_vals = y_pred[mask, i]

        if len(true_vals) == 0:
            print(f"⚠️ Skipping {name}: no valid data")
            continue

        r2   = r2_score(true_vals, pred_vals)
        rmse = np.sqrt(mean_squared_error(true_vals, pred_vals))

        axs[plot_idx].scatter(true_vals, pred_vals, alpha=0.5)
        axs[plot_idx].plot([true_vals.min(), true_vals.max()],
                           [true_vals.min(), true_vals.max()],
                           'k--')
        axs[plot_idx].set_title(f"{name}\nR²={r2:.2f}, RMSE={rmse:.2f}")
        axs[plot_idx].set_xlabel("True")
        axs[plot_idx].set_ylabel("Predicted")
        axs[plot_idx].grid(True)
        plot_idx += 1

    for j in range(plot_idx, len(axs)):
        axs[j].axis("off")

    plt.tight_layout()
    if title:
        plt.suptitle(title, y=1.02, fontsize=14)
    plt.show()

plot_scatter_and_metrics(g_true_np, g_pred_np, chemical_names, title="G Predictions on Test Set")


import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error

results = []
for i, name in enumerate(chemical_names):
    mask = ~np.isnan(g_true_np[:, i]) & ~np.isnan(g_pred_np[:, i])
    if mask.sum() == 0:
        r2, rmse = float('nan'), float('nan')
    else:
        true = g_true_np[mask, i]
        pred = g_pred_np[mask, i]
        r2 = r2_score(true, pred)
        rmse = np.sqrt(mean_squared_error(true, pred))
    results.append({"Name": name, "R²": round(r2, 4), "RMSE": round(rmse, 4)})

df_metrics = pd.DataFrame(results)
print(df_metrics.to_string(index=False))
# === f* Evaluation Plot (Wider + Shorter Subplots) ===
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

d_f = f_star_true_np.shape[1]
latent_names = subspecies  # use your defined names
n_cols = 4
n_rows = (d_f + n_cols - 1) // n_cols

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

for j in range(d_f, len(axs)):
    axs[j].axis("off")

plt.tight_layout()
plt.suptitle("f* Recovery on Test Set", y=1.01, fontsize=14)
plt.savefig("fstar_test_recovery_wide.png", dpi=300, bbox_inches='tight')
plt.show()
