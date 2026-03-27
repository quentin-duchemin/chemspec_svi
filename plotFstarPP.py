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
#subspecies_toPlot = [
#    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2",
#    "BB", "oleic-acid", "srfa", "succinic-acid",
#    "sucrose", "iron(III)-oxide", "iron(II)-oxide"
#]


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
subspecies_toPlot = list(A_df.columns)  # all 16 subspecies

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



# Load A_df as shown (if not already loaded)
A_df = pd.read_csv("./data/A.csv", index_col=0)

# For each subspecies (column), find the species (row) with the highest weight
sub_to_species = A_df.idxmax(axis=0).to_dict()

# Also create a species → color mapping (e.g., with seaborn)
import seaborn as sns

unique_species = sorted(set(sub_to_species.values()))
palette = sns.color_palette("tab10", len(unique_species))
species_to_color = {sp: palette[i] for i, sp in enumerate(unique_species)}

# Optional: get subspecies to color directly
sub_to_color = {sub: species_to_color[sp] for sub, sp in sub_to_species.items()}




# === Plotting: Only selected subspecies ===
import matplotlib.patches as mpatches




def plot_presentation_f_star(f_true, f_preds, subspecies_names, model_labels, selected_subs):
    idxs = [i for i, name in enumerate(subspecies_names) if name in selected_subs]
    n = len(idxs)
    n_rows, n_cols = 4, 4  # 4x4 grid
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(18, 12))
    axs = axs.flatten()

    model_colors = {
        "Original": "#D55E00",
        "Labeled": "#009E73",
        "Mixture": "#0072B2"
    }

    for plot_idx, i in enumerate(idxs):
        ax = axs[plot_idx]
        t = f_true[:, i]
        subspecies_name = subspecies_names[i]
        species = sub_to_species.get(subspecies_name, "Other")
        color = species_to_color.get(species, "gray")

        ax.plot([t.min(), t.max()], [t.min(), t.max()], 'k--', linewidth=0.8)

        for pred, label in zip(f_preds, model_labels):
            p = pred[:, i]
            mask = ~np.isnan(t) & ~np.isnan(p)
            t_valid, p_valid = t[mask], p[mask]
            ax.scatter(t_valid, p_valid, s=10, alpha=0.4, color=model_colors[label], label=label)

        r2s = [
            r2_score(t[~np.isnan(t) & ~np.isnan(pred[:, i])], pred[:, i][~np.isnan(t) & ~np.isnan(pred[:, i])])
            for pred in f_preds
        ]
        ax.set_title(f"{subspecies_name}\nR²: O={r2s[0]:.2f}, L={r2s[1]:.2f}, M={r2s[2]:.2f}",
                     fontsize=9, color=color)
        ax.tick_params(labelsize=8)
        ax.grid(True)

    for j in range(len(idxs), len(axs)):
        axs[j].axis("off")

    # Shared legend
    handles = [mpatches.Patch(color=color, label=model) for model, color in model_colors.items()]
    fig.legend(handles=handles, loc='lower center', ncol=len(model_colors), fontsize=10, frameon=False)

    fig.suptitle("Scatterplots of f* predictions (color = species)", fontsize=16)
    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    plt.savefig("fstar_presentation_layout.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_model_r2_bars(f_true, f_preds, model_labels, subspecies_names, selected_subs):
    idxs = [i for i, name in enumerate(subspecies_names) if name in selected_subs]
    subs = [subspecies_names[i] for i in idxs]

    fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax, preds, label in zip(axs, f_preds, model_labels):
        r2_vals = []
        for i in idxs:
            t, p = f_true[:, i], preds[:, i]
            mask = ~np.isnan(t) & ~np.isnan(p)
            r2_vals.append(r2_score(t[mask], p[mask]))
        colors = [species_to_color[sub_to_species.get(name, "Other")] for name in subs]
        ax.bar(subs, r2_vals, color=colors)
        ax.set_title(f"{label} R²", fontsize=12)
        ax.set_xticklabels(subs, rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(True)

    plt.tight_layout()
    plt.savefig("r2_per_model_barplot.png", dpi=300, bbox_inches='tight')
    plt.show()

def plot_model_rmse_bars(f_true, f_preds, model_labels, subspecies_names, selected_subs):
    idxs = [i for i, name in enumerate(subspecies_names) if name in selected_subs]
    subs = [subspecies_names[i] for i in idxs]

    fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    for ax, preds, label in zip(axs, f_preds, model_labels):
        rmse_vals = []
        for i in idxs:
            t, p = f_true[:, i], preds[:, i]
            mask = ~np.isnan(t) & ~np.isnan(p)
            rmse_vals.append(np.sqrt(mean_squared_error(t[mask], p[mask])))
        colors = [species_to_color[sub_to_species.get(name, "Other")] for name in subs]
        ax.bar(subs, rmse_vals, color=colors)
        ax.set_title(f"{label} RMSE", fontsize=12)
        ax.set_xticklabels(subs, rotation=45, ha='right', fontsize=8)
        ax.grid(True)

    plt.tight_layout()
    plt.savefig("rmse_per_model_barplot.png", dpi=300, bbox_inches='tight')
    plt.show()

plot_presentation_f_star(
    f_star_true_np,
    [f_star_orig, f_star_labeled, f_star_mix],
    subspecies,
    ["Original", "Labeled", "Mixture"],
    selected_subs=subspecies_toPlot
)




def plot_scatter_f_star_per_model(f_true, f_preds, subspecies_names, model_labels, selected_subs):
    idxs = [i for i, name in enumerate(subspecies_names) if name in selected_subs]

    model_colors = {
        "Original": "#D55E00",
        "Labeled": "#009E73",
        "Mixture": "#0072B2"
    }

    for model_idx, label in enumerate(model_labels):
        fig, axs = plt.subplots(4, 4, figsize=(18, 12))
        axs = axs.flatten()

        for plot_idx, i in enumerate(idxs):
            ax = axs[plot_idx]
            t = f_true[:, i]
            p = f_preds[model_idx][:, i]
            mask = ~np.isnan(t) & ~np.isnan(p)

            species = sub_to_species.get(subspecies_names[i], "Other")
            color = species_to_color.get(species, "gray")

            ax.plot([t.min(), t.max()], [t.min(), t.max()], 'k--', linewidth=0.8)
            ax.scatter(t[mask], p[mask], s=10, alpha=0.4, color=model_colors[label])
            r2 = r2_score(t[mask], p[mask])
            rmse = np.sqrt(mean_squared_error(t[mask], p[mask]))
            ax.set_title(f"{subspecies_names[i]}\nR²={r2:.2f}, RMSE={rmse:.2f}", fontsize=9, color=color)
            ax.tick_params(labelsize=8)
            ax.grid(True)

        for j in range(len(idxs), len(axs)):
            axs[j].axis("off")

        fig.suptitle(f"f* Predictions ({label})", fontsize=16)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        filename = f"fstar_scatter_{label.lower()}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.show()



# Plot per model separately
plot_scatter_f_star_per_model(
    f_star_true_np,
    [f_star_orig, f_star_labeled, f_star_mix],
    subspecies,
    ["Original", "Labeled", "Mixture"],
    selected_subs=subspecies_toPlot  # now includes all 16
)

# Bar plots
plot_model_r2_bars(
    f_star_true_np,
    [f_star_orig, f_star_labeled, f_star_mix],
    ["Original", "Labeled", "Mixture"],
    subspecies,
    selected_subs=subspecies_toPlot
)

plot_model_rmse_bars(
    f_star_true_np,
    [f_star_orig, f_star_labeled, f_star_mix],
    ["Original", "Labeled", "Mixture"],
    subspecies,
    selected_subs=subspecies_toPlot
)
