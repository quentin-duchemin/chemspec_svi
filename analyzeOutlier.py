import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from svi.MeanField import Encoder
from torch.distributions import constraints
import pyro

pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

top_k = 5
threshold = 0.1
chemical_names = ["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]



state = torch.load("./svi_spline_spikeslab/params/phase3_70k_5e5.pt", map_location=device)



def load_tensor_csv(path, dtype=torch.float32, device=None):
    df = pd.read_csv(path, index_col=0)
    arr = df.values.astype(np.float32)
    return torch.tensor(arr, dtype=dtype, device=device)

y_mean, y_std = state["y_mean"].to(device), state["y_std"].to(device)
y_test = load_tensor_csv("./data/larger_dataset_2/spartan_filters.csv", device=device)
y_test_norm = (y_test - y_mean) / y_std
g_test = load_tensor_csv("./data/larger_dataset_2/spartan_mg.csv", device=device)
g_test[g_test < 0] = float('nan')

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
A_subset = A_df.loc[chemical_names].values  # Select relevant rows first
A = torch.tensor(A_subset, dtype=torch.float32, device=device)


D, d_f = y_test.shape[1], A.shape[1]
encoder = Encoder(D, d_f).to(device)
encoder.load_state_dict(state["f_encoder"])
encoder.eval()

with torch.no_grad():
    mu, sigma = encoder(y_test_norm)
    f_mean = torch.exp(mu + 0.5 * sigma**2)
    g_pred = f_mean @ A.T



g_true_np, g_pred_np = g_test.cpu().numpy(), g_pred.cpu().numpy()
spectra_np = y_test.cpu().numpy()
outliers = []

for i, name in enumerate(chemical_names):
    true_i, pred_i = g_test[:, i], g_pred[:, i]
    mask = ~torch.isnan(true_i) & ~torch.isnan(pred_i)
    if mask.sum() < top_k: continue

    residuals = torch.abs(pred_i - true_i)
    residuals[~mask] = float('-inf')
    topk_indices = torch.topk(residuals, k=top_k).indices

    for idx in topk_indices:
        idx = idx.item()
        outliers.append({
            "compound": name, "compound_index": i, "sample_index": idx,
            "predicted_mg": g_pred_np[idx, i], "true_mg": g_true_np[idx, i],
            "residual": abs(g_pred_np[idx, i] - g_true_np[idx, i])
        })

outlier_df = pd.DataFrame(outliers)
print("\nTop-k outliers per compound:")
print(outlier_df)


#summary table for outlier
summary_data = []
unique_indices = sorted(set(outlier_df["sample_index"]))

for idx in unique_indices:
    g_true, g_pred = g_true_np[idx], g_pred_np[idx]
    mask = np.isfinite(g_true) & np.isfinite(g_pred)
    residual = g_true - g_pred
    summary_data.append({
        "index": idx,
        "residual_norm": np.linalg.norm(residual[mask]),
        "false_positives": int(((g_pred > threshold) & (g_true < threshold)).sum()),
        "false_negatives": int(((g_true > threshold) & (g_pred < threshold)).sum())
    })

summary_df = pd.DataFrame(summary_data).sort_values("residual_norm", ascending=False)
print("\n=== Outlier Summary Table ===")
print(summary_df)
summary_df.to_csv("outlier_summary_table.csv", index=False)


profiles_df = pd.read_csv("./data/profiles.csv", index_col=0)

def plot_outlier(outlier_entry, y_tensor=y_test, profile_df=profiles_df):
    idx = outlier_entry["sample_index"]
    name = outlier_entry["compound"]
    pred, true = outlier_entry["predicted_mg"], outlier_entry["true_mg"]
    spectrum = y_tensor[idx].cpu().numpy()

    profile = profile_df.loc[name].values if name in profile_df.index else None
    profile_scaled = profile * (np.max(spectrum) / np.max(profile)) * 0.8 if profile is not None else None

    plt.figure(figsize=(12, 4))
    plt.plot(spectrum, label="Spectrum", color="gray", alpha=0.6)
    if profile_scaled is not None:
        plt.plot(profile_scaled, label=f"{name} Profile (scaled)", linestyle='--', color='blue')

    plt.axhline(0, color="black", linewidth=0.5, linestyle="--")
    plt.title(f"Outlier Spectrum — Sample {idx} — Compound: {name}")
    plt.suptitle(f"Predicted mg = {pred:.2f}, True mg = {true:.2f}", y=1.05, fontsize=12)
    plt.xlabel("Spectral index")
    plt.ylabel("Intensity")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

#true vs predicted scatterplot
def plot_mg_scatter_with_outliers():
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("True vs. Predicted mg with Top-5 Outliers", fontsize=16)

    for i, name in enumerate(chemical_names):
        ax = axes[i // 3, i % 3]
        true_vals, pred_vals = g_true_np[:, i], g_pred_np[:, i]
        mask = np.isfinite(true_vals) & np.isfinite(pred_vals)
        ax.scatter(true_vals[mask], pred_vals[mask], s=10, alpha=0.5)

        top_outliers = outlier_df[outlier_df["compound"] == name]
        print(f"\nTop-5 outliers for {name}:\n", top_outliers[["sample_index", "true_mg", "predicted_mg", "residual"]])
        for _, row in top_outliers.iterrows():
            idx = row["sample_index"]
            ax.scatter(g_true_np[idx, i], g_pred_np[idx, i], color='red', edgecolor='black', s=50)

        min_v, max_v = min(true_vals.min(), pred_vals.min()), max(true_vals.max(), pred_vals.max())
        ax.plot([min_v, max_v], [min_v, max_v], 'k--', lw=1, alpha=0.7)
        ax.set_title(name)
        ax.set_xlabel("True mg")
        ax.set_ylabel("Predicted mg")
        ax.grid(True)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()



plot_mg_scatter_with_outliers()




al_outlier = {
    "sample_index": 1000,
    "compound": "EC",
    "compound_index": chemical_names.index("EC"),
    "predicted_mg": 11.751473,
    "true_mg": 4.110470,
    "residual": 7.641003
}

plot_outlier(al_outlier)