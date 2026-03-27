import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu_blank = ppca["mu"]  # shape: [D,]

y_df = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0)
y_np = y_df.values.astype(np.float32)  # Shape: [N_test, D]
N, D = y_np.shape

W_y = np.load("./pls/probPLS/W_y_learned.npy")      # Shape: [D, m]
B_z = np.load("./pls/probPLS/B_z_learned.npy")      # Shape: [D, m]
sigma2 = np.load("./pls/probPLS/sigma2_learned.npy")[0]  # scalar noise variance

#Infer x_f and x_z for new spectra (E-step inference)
# Solve using least squares closed-form: see PPLS E-step derivation
# y = x_f W_y^T + x_z B_z^T + noise
# Let’s infer x_f and x_z jointly
# Design matrix: [W_y.T | B_z.T]  → shape: [D, 2m]
W_y_T = W_y.T  # shape: [m, D]
B_z_T = B_z.T  # shape: [m, D]
Phi = np.concatenate([W_y_T, B_z_T], axis=0).T  # [D, 2m]

# x_full @ Phi.T ≈ y → x_full = y @ inv(Phi @ Phi.T) @ Phi.T
Phi_T = Phi.T
Phi_cov_inv = np.linalg.inv(Phi_T @ Phi + sigma2 * np.eye(Phi_T.shape[0]))
# Subtract the blank mean first
y_np_centered = y_np - mu_blank  # mu_blank should be shape (D,)

# y_np_centered for inference of x_f and x_z
x_full = y_np_centered @ Phi @ Phi_cov_inv

m = W_y.shape[1]
x_f = x_full[:, :m]
x_z = x_full[:, m:]


recon_y = x_f @ W_y.T + x_z @ B_z.T + mu_blank

rmse_y = np.sqrt(mean_squared_error(y_np.ravel(), recon_y.ravel()))
print(f"\nPPLS Spartan y Reconstruction RMSE: {rmse_y:.4f}")

sample_idxs = np.linspace(0, N - 1, 5, dtype=int)
for idx in sample_idxs:
    plt.figure(figsize=(10, 4))
    plt.plot(y_np[idx], label="True y", linewidth=2)
    plt.plot(recon_y[idx], label="Recon y (PPLS)", linestyle="--")
    plt.title(f"PPLS Reconstruction - Spartan Sample #{idx}")
    plt.xlabel("Wavelength Index")
    plt.ylabel("Signal")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(10, 5))
sns.heatmap(W_y, cmap="viridis", cbar_kws={"label": "Absorbance Strength"})
plt.title("Learned Profiles Heatmap (W_y ≈ V)")
plt.xlabel("Source Index")
plt.ylabel("Wavelength Index")
plt.tight_layout()
plt.show()

n_profiles = W_y.shape[1]
x_axis = np.arange(D)

n_cols = 3
n_rows = (n_profiles + n_cols - 1) // n_cols
fig, axs = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3 * n_rows))
axs = axs.flatten()

for i in range(n_profiles):
    axs[i].plot(x_axis, W_y[:, i], linewidth=2)
    axs[i].set_title(f"Profile {i}")
    axs[i].set_xlabel("Wavelength Index")
    axs[i].set_ylabel("Absorbance")
    axs[i].grid(True)

# Hide unused axes
for j in range(n_profiles, len(axs)):
    axs[j].axis("off")

plt.tight_layout()
plt.show()
