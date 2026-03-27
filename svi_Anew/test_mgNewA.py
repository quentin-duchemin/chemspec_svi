import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from MeanFieldA import Encoder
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

state = torch.load("./svi_Anew/params_newA/svi4_learnedAmmnit_100k.pt", map_location=device)
y_mean = state["y_mean"].to(device)
y_std  = state["y_std"].to(device)

y_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
y_test = torch.tensor(y_df.values.astype(np.float32), dtype=torch.float32, device=device)

mg_df = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0)
g_np = mg_df.values.astype(np.float32)
g_np[g_np < 0] = np.nan
g_test = torch.tensor(g_np, dtype=torch.float32, device=device)

y_test_norm = (y_test - y_mean) / y_std


chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).astype(np.float32)
common = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common].values, dtype=torch.float32, device=device)

#A_df = pd.DataFrame(np.eye(len(chemical_names), dtype=np.float32),
#                    index=chemical_names, columns=chemical_names)
##Convert to torch tensor
#A = torch.tensor(A_df.values, dtype=torch.float32, device=device)

D, d_f = y_test.shape[1], A.shape[1]
f_encoder = Encoder(D, d_f).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_test_norm)
    f_mean = torch.exp(f_mu + 0.5 * f_sigma**2)
    g_pred = f_mean @ A.T

g_pred_np = g_pred.cpu().numpy()
g_true_np = g_test.cpu().numpy()

def plot_scatter_and_metrics(y_true, y_pred, names):
    n = y_true.shape[1]
    n_cols = 3
    n_rows = (n + n_cols - 1) // n_cols
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    axs = axs.flatten()
    for i, name in enumerate(names):
        t = y_true[:, i]
        p = y_pred[:, i]
        mask = ~np.isnan(t) & ~np.isnan(p)
        if mask.sum() == 0:
            axs[i].axis("off")
            continue
        t_valid = t[mask]
        p_valid = p[mask]
        r2 = r2_score(t_valid, p_valid)
        rmse = np.sqrt(mean_squared_error(t_valid, p_valid))
        axs[i].scatter(t_valid, p_valid, alpha=0.5)
        mn, mx = t_valid.min(), t_valid.max()
        axs[i].plot([mn, mx], [mn, mx], 'k--')
        axs[i].set_title(f"{name}\nR²={r2:.2f}, RMSE={rmse:.2f}")
        axs[i].set_xlabel("True")
        axs[i].set_ylabel("Predicted")
        axs[i].grid(True)
    for j in range(len(names), len(axs)):
        axs[j].axis("off")
    plt.tight_layout()
    plt.show()

plot_scatter_and_metrics(g_true_np, g_pred_np, chemical_names)

valid = ~np.isnan(g_true_np) & ~np.isnan(g_pred_np)
r2_list, rmse_list = [], []
for i, name in enumerate(chemical_names):
    mask = valid[:, i]
    if mask.sum() > 0:
        r2_list.append(r2_score(g_true_np[mask, i], g_pred_np[mask, i]))
        rmse_list.append(np.sqrt(mean_squared_error(g_true_np[mask, i], g_pred_np[mask, i])))
    else:
        r2_list.append(np.nan)
        rmse_list.append(np.nan)

print(f"Average R²:   {np.nanmean(r2_list):.4f}")
print(f"Average RMSE: {np.nanmean(rmse_list):.4f}\n")
print("Component-wise:")
print("Name  |   R²   |  RMSE")
print("------------------------")
for name, r2, rmse in zip(chemical_names, r2_list, rmse_list):
    print(f"{name:4s}  | {r2:7.4f} | {rmse:7.4f}")
