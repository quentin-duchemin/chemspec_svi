import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from svi.MeanField import Encoder as MFEncoder
from svi_mixture.MeanFieldSynth import Encoder as SynthEncoder
from svi_mixture.MeanFieldMixture3 import MixtureEncoder
from torch.distributions import constraints
import pyro

# === Setup ===
pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
subspecies_toPlot = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2",
    "BB", "oleic-acid", "srfa", "succinic-acid",
    "sucrose", "iron(III)-oxide", "iron(II)-oxide"
]
# === Load Data ===
y_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_test.npy").astype(np.float32)
g_test_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_test.npy").astype(np.float32)
f_star_true_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_fstar_test.npy").astype(np.float32)
y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device)
g_test = torch.tensor(g_test_np, dtype=torch.float32, device=device)

# === Load A matrix ===
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
chemical_names = A_df.index.tolist()
subspecies = A_df.columns.tolist()
A = torch.tensor(A_df.values, dtype=torch.float32, device=device)

# Filter: Only subspecies connected to multiple species
A_bin = (A_df > 0).astype(int)
connected_species_counts = A_bin.sum(axis=0)
multi_species_subs = connected_species_counts[connected_species_counts > 1].index.tolist()

# === Normalize with original model's stats ===
state_original = torch.load("./svi/params_sparse/200k_vlearned_1r5.pt", map_location=device)
y_mean = state_original["y_mean"]
y_std = state_original["y_std"]
y_test_norm = (y_test - y_mean) / y_std

# === Inference: Original ===
encoder_orig = MFEncoder(y_test.shape[1], A.shape[1]).to(device)
encoder_orig.load_state_dict(state_original["f_encoder"])
encoder_orig.eval()
with torch.no_grad():
    f_mu, f_sigma = encoder_orig(y_test_norm)
    f_star_orig = torch.exp(f_mu + 0.5 * f_sigma ** 2).cpu().numpy()

# === Inference: Labeled ===
state_labeled = torch.load("./svi_mixture/params_synth/30k_onlyAmbiguous_sample100_weight50.pt", map_location=device)
encoder_labeled = SynthEncoder(y_test.shape[1], A.shape[1]).to(device)
encoder_labeled.load_state_dict(state_labeled["f_encoder"])
encoder_labeled.eval()
with torch.no_grad():
    f_mu, f_sigma = encoder_labeled(y_test_norm)
    f_star_labeled = torch.exp(f_mu + 0.5 * f_sigma ** 2).cpu().numpy()

# === Inference: Mixture ===
state_mix = torch.load("./svi_mixture/params_synth/mix_90k_k10_1e5_sparse3.pt", map_location=device)
K = state_mix["pi_logits"].shape[0]
encoder_mix = MixtureEncoder(y_test.shape[1], A.shape[1], K).to(device)
encoder_mix.load_state_dict(state_mix["f_encoder"])
encoder_mix.eval()
with torch.no_grad():
    f_logits, f_mu, f_sigma = encoder_mix(y_test_norm)
    q_pi = torch.softmax(f_logits, dim=-1)
    f_mean = torch.exp(f_mu + 0.5 * f_sigma ** 2)
    f_star_mix = (f_mean * q_pi.unsqueeze(1)).sum(dim=-1).cpu().numpy()

# === Plotting: Only selected subspecies ===
import matplotlib.patches as mpatches

# === Plotting: Only selected subspecies ===
def plot_f_star_comparison(f_true, f_preds, subspecies_names, model_labels, selected_subs, title):
    import matplotlib.patches as mpatches
    from sklearn.metrics import r2_score
    import numpy as np
    import matplotlib.pyplot as plt

    idxs = [i for i, name in enumerate(subspecies_names) if name in selected_subs]
    n = len(idxs)
    n_rows, n_cols = 5, 2
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(13, 17))
    axs = axs.flatten()

    # Fixed model colors
    model_colors = {
        "Original": "#D55E00",
        "Labeled": "#009E73",
        "Mixture": "#0072B2"
    }

    for plot_idx, i in enumerate(idxs):
        t = f_true[:, i]
        ax = axs[plot_idx]
        ax.plot([t.min(), t.max()], [t.min(), t.max()], 'k--', linewidth=0.8)

        # Plot predictions
        for pred, label in zip(f_preds, model_labels):
            p = pred[:, i]
            mask = ~np.isnan(t) & ~np.isnan(p)
            if mask.sum() == 0:
                continue
            ax.scatter(t[mask], p[mask], alpha=0.4, s=12, color=model_colors[label])

        # R² values + title in one line
        r2s = [
            r2_score(t[~np.isnan(t) & ~np.isnan(pred[:, i])], pred[:, i][~np.isnan(t) & ~np.isnan(pred[:, i])])
            for pred in f_preds
        ]
        ax.set_title(
            f"{subspecies_names[i]}   R²: O={r2s[0]:.2f}, L={r2s[1]:.2f}, M={r2s[2]:.2f}",
            fontsize=14
        )
        ax.tick_params(labelsize=12)
        ax.grid(True)

    # Hide unused axes
    for j in range(len(idxs), len(axs)):
        axs[j].axis("off")

    # Legend
    legend_elements = [
        mpatches.Patch(color='k', label='Ideal', linewidth=1),
        *[mpatches.Patch(color=clr, label=lbl) for lbl, clr in model_colors.items()]
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=13, frameon=False)

    # Adjust spacing
    fig.subplots_adjust(bottom=0.07, top=0.95, hspace=0.3)

    plt.savefig("./image.png", dpi=300, bbox_inches='tight')
    plt.show()


# === Call the plot function with your chosen subset ===
plot_f_star_comparison(
    f_star_true_np,
    [f_star_orig, f_star_labeled, f_star_mix],
    subspecies,
    ["Original", "Labeled", "Mixture"],
    selected_subs=subspecies_toPlot,
    title="f* Inference Comparison (Selected Subspecies)"
)


import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error

# === Load saved predictions and ground truth ===
f_star_true_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_fstar_test.npy").astype(np.float32)

# Replace with your already inferred arrays:
# f_star_orig, f_star_labeled, f_star_mix
# If not defined, make sure you run their inference first

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
subspecies_names = A_df.columns.tolist()

def compute_metrics(f_true, f_preds, model_names, subspecies):
    records = []
    for model_name, f_pred in zip(model_names, f_preds):
        for i, name in enumerate(subspecies):
            t = f_true[:, i]
            p = f_pred[:, i]
            mask = ~np.isnan(t) & ~np.isnan(p)
            if mask.sum() == 0:
                r2, rmse = float('nan'), float('nan')
            else:
                t_valid, p_valid = t[mask], p[mask]
                r2 = r2_score(t_valid, p_valid)
                rmse = np.sqrt(mean_squared_error(t_valid, p_valid))
            records.append({
                "Model": model_name,
                "Subspecies": name,
                "R²": round(r2, 4),
                "RMSE": round(rmse, 4)
            })
    return pd.DataFrame(records)

# Replace with actual f_star predictions
model_labels = ["Original", "Labeled", "Mixture"]
f_star_preds = [f_star_orig, f_star_labeled, f_star_mix]  # Ensure these are defined in your session

# Compute and save/display
metrics_df = compute_metrics(f_star_true_np, f_star_preds, model_labels, subspecies_names)

print(metrics_df.to_string(index=False))
#metrics_df.to_csv("fstar_metrics_all_subspecies.csv", index=False)

