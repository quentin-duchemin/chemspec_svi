import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score
from MeanFieldReal import Encoder
import pyro
from torch.distributions import constraints

y_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0)
y_np = y_df.values.astype(np.float32)
g_np = g_df.values.astype(np.float32)
g_np[g_np < 0] = np.nan

chemical_names = g_df.columns.tolist()
y_test = torch.tensor(y_np, dtype=torch.float32)
m = g_np.shape[1]

A = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32).values
A = torch.tensor(A, dtype=torch.float32)
d_f = A.shape[1]

pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])

state = torch.load("./svi_real/params_real/phase1_fencoder_clustered.pt", map_location="cpu")
D = y_test.shape[1]
f_encoder = Encoder(D, d_f)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_test)
    f_exp = torch.exp(f_mu + 0.5 * f_sigma**2)  # E[LogNormal]
    g_pred = f_exp @ A.T

# true f* and g values 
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

# f* comparison (optional, if true f* available)
f_exp = torch.exp(f_mu + 0.5 * f_sigma**2)
latent_names = [f"f*_{i}" for i in range(f_exp.shape[1])]

plt.figure(figsize=(10, 5))
plt.hist(f_exp.numpy().flatten(), bins=100, alpha=0.5, label="Predicted f*", density=True)
plt.title("Distribution of Predicted f*")
plt.xlabel("f* Value")
plt.ylabel("Density")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# if wannting to save
# pd.DataFrame(g_pred.numpy(), columns=chemical_names, index=y_df.index).to_csv("./results/predicted_g.csv")
