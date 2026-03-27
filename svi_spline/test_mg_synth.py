import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from MeanFieldSpline import Encoder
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

state = torch.load("./svi_spline/params_synth/phase3_50k_1e4.pt", map_location=device)


y_train_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_test.npy").astype(np.float32)
#y_train_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
#y_train_np = y_train_df.values.astype(np.float32)

y_train    = torch.tensor(y_train_np, dtype=torch.float32, device=device)


# 2) Load test spectra & mg true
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

chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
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


