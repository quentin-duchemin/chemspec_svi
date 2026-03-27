import pyro
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from svi.MeanField import Encoder
from torch.distributions import constraints


torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])

ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")

mu = torch.tensor(ppca["mu"], dtype=torch.float32)
mu_np = ppca["mu"].astype(np.float32)
W = torch.tensor(ppca["W"], dtype=torch.float32)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32)


filters_path = "./data/larger_dataset_2/improve_filters.csv"
mg_path = "./data/larger_dataset_2/improve_mg.csv"
A_path = "./data/A.csv"
vae_state_path = "./svi/params_real/phase2_20k_aligned.pt"
chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]

df_y = pd.read_csv(filters_path, index_col=0).reset_index(drop=True)
df_g = pd.read_csv(mg_path, index_col=0).reset_index(drop=True)
mask_valid = df_y.notna().all(axis=1) & df_g.notna().all(axis=1)
df_y, df_g = df_y[mask_valid], df_g[mask_valid]
y_np = df_y.to_numpy(dtype=np.float32)
g_np = df_g.to_numpy(dtype=np.float32)
y_tensor = torch.tensor(y_np)

# A
A_df = pd.read_csv(A_path, index_col=0).astype(np.float32)
A_df_aligned = A_df.loc[[c for c in df_g.columns if c in A_df.index]]
A = torch.tensor(A_df_aligned.values, dtype=torch.float32)
d_f = A.shape[1]
d_x = W.shape[1]
D = y_np.shape[1]
state = torch.load("./svi/params_real/phase3_40k_5e5_noRedist.pt", map_location="cpu")
pyro.get_param_store().set_state(state["param_store"])
trained_V = pyro.param("V").detach()  # [D, d_f]

f_encoder = Encoder(D, d_f)
x_encoder = Encoder(D, d_x)
f_encoder.load_state_dict(state["f_encoder"])
x_encoder.load_state_dict(state["x_encoder"])
f_encoder.eval(); x_encoder.eval()

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_tensor)
    f_star = torch.exp(f_mu + 0.5 * f_sigma ** 2)
    g_pred = f_star @ A.T
    g_pred_np = g_pred.numpy()


# V
V_df = pd.read_csv("./data/V_aligned.csv", index_col=0)
V = torch.tensor(V_df.values, dtype=torch.float32)
wavenumbers = V_df.index.astype(float).values  # x-axis for spectrum

# x_mu for residuals
with torch.no_grad():
    x_mu_all, _ = x_encoder(y_tensor)
    f_mu_all, f_sigma_all = f_encoder(y_tensor)
    f_star_all = torch.exp(f_mu_all + 0.5 * f_sigma_all ** 2)

def inspect_sample_with_fe(idx, compound="Fe"):
    compound_idx = chemical_names.index(compound)
    expected = V @ A.T[:, compound_idx]  # shape [D]
    residual = y_tensor[idx] - (mu + x_mu_all[idx] @ W.T)  # shape [D]
    expected /= expected.norm()
    residual /= residual.norm()
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    # y residual vs expected
    axs[0].plot(wavenumbers, residual.numpy(), label="y (Spectrum)", color='blue', alpha=0.8)
    axs[0].plot(wavenumbers, expected.numpy(), label=f"V@A of : {compound}", color='red', linestyle='--')
    axs[0].set_title(f"Residual vs Expected Signal for '{compound}' (Sample #{idx})")
    axs[0].set_xlabel("Wavenumber (cm⁻¹)")
    axs[0].set_ylabel("Signal Intensity")
    axs[0].legend()
    axs[0].grid(True)

    # g vs ĝ
    bar_width = 0.35
    x = np.arange(len(chemical_names))
    axs[1].bar(x - bar_width/2, g_np[idx], bar_width, label="Observed", alpha=0.7)
    axs[1].bar(x + bar_width/2, g_pred_np[idx], bar_width, label="Predicted", alpha=0.7)
    axs[1].set_title(f"g vs ĝ for Sample #{idx}")
    axs[1].set_ylabel("Mass")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(chemical_names, rotation=45)
    axs[1].legend()
    axs[1].grid(axis='y')

    plt.tight_layout()
    plt.show()

    print(f"\nTrue g:     {np.round(g_np[idx], 4)}")
    print(f"Predicted g:{np.round(g_pred_np[idx], 4)}")

inspect_sample_with_fe(1130, compound="Al")
