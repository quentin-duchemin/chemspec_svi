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


filters_path = "./data/larger_dataset_2/improve_filters.csv"
mg_path = "./data/larger_dataset_2/improve_mg.csv"
A_path = "./data/A.csv"
vae_state_path = "./svi/params_real/phase3_20k_aligned.pt"

chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]
top_k = 10

df_y = pd.read_csv(filters_path, index_col=0).reset_index(drop=True)
df_g = pd.read_csv(mg_path, index_col=0).reset_index(drop=True)
mask_valid = df_y.notna().all(axis=1) & df_g.notna().all(axis=1)
df_y, df_g = df_y[mask_valid], df_g[mask_valid]

y_np = df_y.to_numpy(dtype=np.float32)
g_np = df_g.to_numpy(dtype=np.float32)

y_tensor = torch.tensor(y_np)
g_tensor = torch.tensor(g_np)

# Load new A (m x d_f)
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)

print("\nOriginal A.csv overview:")
print(f"- Shape: {A_df.shape}")
print(f"- Row index (compounds): {list(A_df.index)}")
print(f"- Column names (sources): {list(A_df.columns)}")

common_compounds = [col for col in df_g.columns if col in A_df.index]
A_df_aligned = A_df.loc[common_compounds]

print("\nAligned A matrix overview:")
print(f"- Shape: {A_df_aligned.shape}")
print(f"- Row index (compounds): {list(A_df_aligned.index)}")
print(f"- Column names (sources): {list(A_df_aligned.columns)}")

A = torch.tensor(A_df_aligned.values, dtype=torch.float32)


f_encoder = Encoder(input_dim=y_np.shape[1], latent_dim=A.shape[1])
state = torch.load(vae_state_path, map_location="cpu")
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_tensor)
    f_star = torch.exp(f_mu + 0.5 * f_sigma ** 2)
    g_pred = f_star @ A.T

y_energy = torch.norm(y_tensor, dim=1).numpy()  # Total spectral energy per sample
g_pred_np = g_pred.numpy()

threshold_y = np.percentile(y_energy, 25)  # low spectrum energy
threshold_high = lambda arr: np.percentile(arr, 90)  # high values
threshold_low = lambda arr: np.percentile(arr, 10)   # low values

print("\n=== Per-Compound Semantic Mismatch Candidates ===")
for i, name in enumerate(chemical_names):
    g_true = g_np[:, i]
    g_hat = g_pred_np[:, i]

    # Define masks
    g_high_ghat_low = (g_true > threshold_high(g_true)) & (g_hat < threshold_low(g_hat))
    g_low_ghat_high = (g_true < threshold_low(g_true)) & (g_hat > threshold_high(g_hat))
    spectrum_low = y_energy < threshold_y

    mismatch_fp = np.where(g_high_ghat_low & spectrum_low)[0]
    mismatch_fn = np.where(g_low_ghat_high & spectrum_low)[0]

    print(f"\nCompound: {name}")
    print(f"  - Annotated but not predicted (possible FP): {len(mismatch_fp)} samples")
    print(f"  - Predicted but not annotated (possible FN): {len(mismatch_fn)} samples")

    # Optionally print top 5 of each
    for idx in mismatch_fp[:5]:
        print(f"    FP idx {idx:5d} | g={g_true[idx]:.6f}, ĝ={g_hat[idx]:.6f}, y_E={y_energy[idx]:.2f}")
    for idx in mismatch_fn[:5]:
        print(f"    FN idx {idx:5d} | g={g_true[idx]:.6f}, ĝ={g_hat[idx]:.6f}, y_E={y_energy[idx]:.2f}")



'''

residuals = torch.abs(g_pred - g_tensor).numpy()

suspect_indices = set()
print("\nTop mismatches per compound:")
for i, name in enumerate(chemical_names):
    diffs = residuals[:, i]
    top_idxs = np.argsort(diffs)[-top_k:][::-1]
    suspect_indices.update(top_idxs)
    print(f"\n{name} – Top {top_k} mismatches:")
    for rank, idx in enumerate(top_idxs):
        print(f"  [{rank+1}] Sample {idx:5d} | g = {g_np[idx, i]:.4f} | ĝ = {g_pred[idx, i]:.4f} | Δ = {diffs[idx]:.4f}")

def plot_sample(y_np, g_np, g_pred_np, idx, chemical_names=None):
    if chemical_names is None:
        chemical_names = [f"Source {i}" for i in range(g_np.shape[1])]

    fig, axs = plt.subplots(1, 2, figsize=(14, 5))

    # Spectrum
    axs[0].plot(y_np[idx], marker='o', linestyle='-', color='blue', alpha=0.7)
    axs[0].set_title(f"Spectrum of Sample #{idx}")
    axs[0].set_xlabel("Wavelength Channel Index")
    axs[0].set_ylabel("Signal Intensity")
    axs[0].grid(True)

    # Mass Contributions
    bar_width = 0.35
    x = np.arange(len(chemical_names))
    axs[1].bar(x - bar_width/2, g_np[idx], bar_width, label="Observed", alpha=0.6)
    axs[1].bar(x + bar_width/2, g_pred_np[idx], bar_width, label="Predicted", alpha=0.6)
    axs[1].set_title(f"g vs ĝ for Sample #{idx}")
    axs[1].set_ylabel("Mass")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(chemical_names, rotation=45)
    axs[1].legend()
    axs[1].grid(axis='y')

    plt.tight_layout()
    plt.show()
    
# Example: plot the top EC disagreement
example_idx = np.argsort(residuals[:, chemical_names.index("EC")])[-1]
plot_sample(y_np, g_np, g_pred.numpy(), idx=example_idx, chemical_names=chemical_names)




'''
