import torch
import numpy as np
import pandas as pd
from pathlib import Path

torch.manual_seed(42)
np.random.seed(42)

output_dir = Path("./data/synthetic_combined")
output_dir.mkdir(exist_ok=True)

# === Settings ===
N_train = 15660
N_test = 2647
d_f = 16
m = 9
D = 2722

# === Load matrices ===
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
g_np = g_df.values.astype(np.float32)

V = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32).values
V = torch.tensor(V, dtype=torch.float32)

A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
A_df = A_df.loc[g_df.columns]  # Align compounds
A = torch.tensor(A_df.values, dtype=torch.float32)

# === PPCA ===
ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
W_np = ppca["W"]
if W_np.shape[0] < W_np.shape[1]:  # Ensure W is [D, d_x]
    W_np = W_np.T
W = torch.tensor(W_np, dtype=torch.float32)
mu = torch.tensor(ppca["mu"], dtype=torch.float32)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32)
d_x = W.shape[1]

# === Priors ===
theta = torch.full((m,), 1e-5, dtype=torch.float32)
alpha = torch.full((m,), 1e-5, dtype=torch.float32)
beta = torch.full((d_f,), 1e-5, dtype=torch.float32)

# === Species assignment ===
sub_to_species = A.argmax(dim=0).numpy()
species_eye = np.eye(m)

def get_species_onehot(f_star):
    max_idx = f_star.argmax(dim=1).numpy()
    species_idx = sub_to_species[max_idx]
    return torch.tensor(species_eye[species_idx], dtype=torch.float32)

# === f* generator ===
def generate_sparse_f_star(N, d_f, k_active=3):
    f_mu = torch.zeros(N, d_f)
    f_sigma = torch.ones(N, d_f)
    f_dense = torch.distributions.LogNormal(f_mu, f_sigma).sample()
    mask = torch.zeros(N, d_f)
    for i in range(N):
        active_idx = np.random.choice(d_f, size=k_active, replace=False)
        mask[i, active_idx] = 1.0
    return f_dense * mask

# === Data generator ===
def generate_data(N):
    x = torch.randn(N, d_x)
    f_star = generate_sparse_f_star(N, d_f, k_active=3)
    species_onehot = get_species_onehot(f_star)

    Af = f_star @ A.T
    g_var = theta + alpha * Af**2
    g = torch.normal(mean=Af, std=g_var.sqrt())

    mean_y = mu + x @ W.T + f_star @ V.T
    fV = f_star.unsqueeze(2) * V.T.unsqueeze(0)
    weighted_fV_squared = fV.pow(2) * beta.view(1, -1, 1)
    y_var = sigma2 + weighted_fV_squared.sum(dim=1)
    y = torch.normal(mean=mean_y, std=y_var.sqrt())

    return y, g, f_star, species_onehot

# === Save train/test sets ===
for split, N in [("train", N_train), ("test", N_test)]:
    y, g, f_star, species = generate_data(N)
    np.save(output_dir / f"synthetic_y_{split}.npy", y.numpy())
    np.save(output_dir / f"synthetic_g_{split}.npy", g.numpy())
    np.save(output_dir / f"synthetic_fstar_{split}.npy", f_star.numpy())
    np.save(output_dir / f"synthetic_species_{split}.npy", species.numpy())
    print(f"✅ Saved {split.upper()} data: y={y.shape}, g={g.shape}, f*={f_star.shape}, species={species.shape}")
