import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from MeanFieldUnsupervised import Encoder
import pyro
from torch.distributions import constraints

# === Setup ===
pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real, constraints._GreaterThan, constraints._Interval
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Load saved model ===
state = torch.load("./svi_Anew/params_newA/svi6_learned_ammnit_100k.pt", map_location="cpu")
trained_V = state["V"]
y_mean = state["y_mean"]
y_std = state["y_std"]

# === Load test data (SPARTAN) ===
y_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0).drop(columns=["NO3"])
y_np = y_df.values.astype(np.float32)
g_np = g_df.values.astype(np.float32)
y_test = torch.tensor(y_np, dtype=torch.float32)

# === Load PPCA components ===
ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu = torch.tensor(ppca["mu"], dtype=torch.float32)
W  = torch.tensor(ppca["W"],  dtype=torch.float32)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32)
d_x = W.shape[1]
D = y_test.shape[1]

# === Normalize spectra ===
y_test_norm = (y_test - y_mean) / y_std
sample_type = torch.zeros(len(y_test))  # All ambient

# === Load Encoders ===
f_encoder = Encoder(D, trained_V.shape[1], use_sample_type=True)
x_encoder = Encoder(D, d_x, use_sample_type=True)
f_encoder.load_state_dict(state["f_encoder"])
x_encoder.load_state_dict(state["x_encoder"])
f_encoder.eval(); x_encoder.eval()

# === Reconstruction ===
with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_test_norm, sample_type)
    x_mu, _ = x_encoder(y_test_norm, sample_type)
    f_star = torch.exp(f_mu + 0.5 * f_sigma**2)
    recon_y = mu + x_mu @ W.T + f_star @ trained_V.T

mse = mean_squared_error(y_np.flatten(), recon_y.numpy().flatten())
rmse = np.sqrt(mse)

print(f"\nReconstruction RMSE (SPARTAN test): {rmse:.4f}")

# === Plot 1 sample spectrum ===
plt.plot(y_np[0], label="True", linewidth=2)
plt.plot(recon_y[0].numpy(), label="Recon", linestyle="--")
plt.title("Sample Spectrum (SPARTAN)"); plt.xlabel("Wavelength"); plt.legend(); plt.grid(); plt.tight_layout(); plt.show()

# === Load A_new and V_aligned ===
A_df = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).drop(index="NO3")
A_df = A_df.loc[g_df.columns]
A = torch.tensor(A_df.values, dtype=torch.float32)
subspecies = A_df.columns.tolist()

V_aligned_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
aligned_subs = V_aligned_df.columns.tolist()
D = trained_V.shape[0]

# === Define learnable OC subspecies ===
learnable_subspecies = [
    "aCOH", "aCH", "COOH", "estCO", "ketCO",
    "COC", "C(O)(O)(C)H", "C(O)(O)(C)C"
]

# === Reconstruct aligned_V with fallback constants ===
V_fixed_filled = torch.zeros((D, len(subspecies)))
for i, s in enumerate(subspecies):
    if s in aligned_subs:
        V_fixed_filled[:, i] = torch.tensor(V_aligned_df[s].values)
    elif s in learnable_subspecies:
        V_fixed_filled[:, i] = torch.full((D,), 1e-5)
    else:
        print(f"⚠️ Missing subspecies in V_aligned and not learnable: {s}")
        V_fixed_filled[:, i] = torch.full((D,), 1e-5)

# === Project into g-space ===
trained_proj = trained_V @ A.T
aligned_proj = V_fixed_filled @ A.T

# === Compare cosine similarities ===
cos_sim_subs = cosine_similarity(V_fixed_filled.T, trained_V.T)

# Now this will be (d_f, d_f), which is what you want
for i, subs in enumerate(subspecies):
    print(f"{subs:20s}: {cos_sim_subs[i,i]:.4f}")

# === Plotting: subspecies profiles directly ===
n_subs = trained_V.shape[1]  # should match len(subspecies)
n_cols = 4
n_rows = (n_subs + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 2.5 * n_rows))
axs = axs.flatten()

for i in range(n_subs):
    axs[i].plot(V_fixed_filled[:, i], label="Init", linestyle="--")
    axs[i].plot(trained_V[:, i], label="Learned", linewidth=2)
    axs[i].set_title(subspecies[i], fontsize=10)
    axs[i].grid(True)
    if i == 0:
        axs[i].legend(fontsize="small")

# Turn off unused axes
for j in range(n_subs, len(axs)):
    axs[j].axis("off")

plt.suptitle("Subspecies Profiles: Init vs Learned", fontsize=16)
plt.tight_layout()
plt.show()
