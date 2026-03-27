import torch
import numpy as np
import pandas as pd
from pathlib import Path

torch.manual_seed(42)
np.random.seed(42)

output_dir = Path("./data/synthetic_data_1ColumnEven")
output_dir.mkdir(exist_ok=True)

N_train = 15660
N_test = 2647
d_f = 16   # latent f* dimension (from new V)
m = 9      # target compound dimension (g)
D = 2722   # spectral dimension


g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)

#info before converting
print("\nimprove_mg.csv overview:")
print(f"- Shape: {g_df.shape}")
print(f"- Column names (compounds): {list(g_df.columns)}")

g_np = g_df.values.astype(np.float32)

V = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32).values
V = torch.tensor(V, dtype=torch.float32)


g_np = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0).values.astype(np.float32)
# A (m x d_f)
# Load new A (m x d_f)
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)

print("\nOriginal A.csv overview:")
print(f"- Shape: {A_df.shape}")
print(f"- Row index (compounds): {list(A_df.index)}")
print(f"- Column names (sources): {list(A_df.columns)}")

# Align A_df rows to match mg_df columns
common_compounds = [col for col in g_df.columns if col in A_df.index]
A_df_aligned = A_df.loc[common_compounds]

print("\nAligned A matrix overview:")
print(f"- Shape: {A_df_aligned.shape}")
print(f"- Row index (compounds): {list(A_df_aligned.index)}")
print(f"- Column names (sources): {list(A_df_aligned.columns)}")

A = torch.tensor(A_df_aligned.values, dtype=torch.float32)


ppca = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu = torch.tensor(ppca["mu"], dtype=torch.float32)
W = torch.tensor(ppca["W"], dtype=torch.float32)
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32)
d_x = W.shape[1]

theta_list = []
for i in range(g_np.shape[1]):
    data = g_np[:, i]
    data = data[np.isfinite(data) & (data > 0)]
    var = np.var(data)
    theta_list.append(var)
theta_array = np.array(theta_list)
min_theta = theta_array.min()
theta = torch.full((m,), min_theta, dtype=torch.float32)

print(f"Using constant theta from real compound with variance: {min_theta:.6f}")

# if wanting to estimate alpha using synthetic f*
temp_f_mu = torch.zeros(N_train, d_f)
temp_f_sigma = torch.ones(N_train, d_f)
temp_f_star = torch.distributions.LogNormal(temp_f_mu, temp_f_sigma).sample()
f2_mean = temp_f_star.pow(2).mean(dim=0)

alpha = torch.full((m,), 0.002)
beta = torch.full((d_f,), 0.002)
print(f"Alpha (fixed): {alpha}")
print(f"Beta  (fixed): {beta}")

# Generate sparse f* samples where only k_active species are non-zero per sample.
def generate_stratified_f_star(N_per_subspecies, d_f):
    """
    Generate f* where each subspecies is active alone in N_per_subspecies samples.
    Total samples: N = N_per_subspecies * d_f
    """
    N_total = N_per_subspecies * d_f
    f_star = torch.zeros(N_total, d_f)

    for i in range(d_f):
        # Activate only subspecies i in its block of samples
        values = torch.distributions.LogNormal(0.0, 1.0).sample((N_per_subspecies,))
        f_star[i * N_per_subspecies : (i + 1) * N_per_subspecies, i] = values

    return f_star


#sample it
def generate_data_from_fstar(f_star):
    N = f_star.shape[0]
    x = torch.randn(N, d_x)

    # g = A @ f* + noise
    Af_star = f_star @ A.T
    g_var = theta + alpha * Af_star**2
    g = torch.normal(mean=Af_star, std=g_var.sqrt())

    # y = mu + xW^T + f*V^T + noise
    mean_y = mu + x @ W.T + f_star @ V.T
    fV = f_star.unsqueeze(2) * V.T.unsqueeze(0)
    weighted_fV_squared = fV.pow(2) * beta.view(1, -1, 1)
    sum_fV = weighted_fV_squared.sum(dim=1)
    y_var = sigma2 + sum_fV

    y = torch.normal(mean=mean_y, std=y_var.sqrt())
    return y, g
def generate_data(N):
    x = torch.randn(N, d_x)
    f_mu = torch.zeros(N, d_f)
    f_sigma = torch.ones(N, d_f)
    #f_star = torch.distributions.LogNormal(f_mu, f_sigma).sample()
    f_star = generate_sparse_f_star(N, d_f, k_active=3)

    # g_i = A @ f*_i + η_i, η_i ~ N(0, diag(theta + alpha * (A f*)^2))
    Af_star = f_star @ A.T                        # shape [N, m]
    g_var = theta + alpha * Af_star**2            # shape [N, m]
    # After computing g_var

    g = torch.normal(mean=Af_star, std=g_var.sqrt())

    # y = mu + x @ W.T + f* @ V.T + ε, ε ~ N(0, diag(σ² + β * (f*V)^2))
    mean_y = mu + x @ W.T + f_star @ V.T          # [N, D]
    if torch.isnan(f_star).any() or torch.isinf(f_star).any():
        print("f_star contains invalid values!")
        print(f"  → max f_star: {f_star.max().item():.4e}")
        raise ValueError("f_star contains NaNs or Infs")
    fV = f_star.unsqueeze(2) * V.T.unsqueeze(0)   # [N, d_f, D]
    weighted_fV_squared = fV.pow(2) * beta.view(1, -1, 1)  # [N, d_f, D]
    sum_fV = weighted_fV_squared.sum(dim=1)       # [N, D]
    y_var = sigma2 + sum_fV


    y = torch.normal(mean=mean_y, std=y_var.sqrt())

    return y, g, f_star

def generate_sparse_f_star(N, d_f, k_active=3):

    f_mu = torch.zeros(N, d_f)
    f_sigma = torch.ones(N, d_f)
    f_dense = torch.distributions.LogNormal(f_mu, f_sigma).sample()

    mask = torch.zeros(N, d_f)
    for i in range(N):
        active_idx = np.random.choice(d_f, size=k_active, replace=False)
        mask[i, active_idx] = 1.0

    f_sparse = f_dense * mask
    return f_sparse

#training data (straticfied)
N_per_subspecies = N_train // d_f  # → 15660 // 16 ≈ 978
f_star_train = generate_stratified_f_star(N_per_subspecies, d_f)
y_train, g_train = generate_data_from_fstar(f_star_train)

np.save(output_dir / "synthetic_y_train.npy", y_train.numpy())
np.save(output_dir / "synthetic_g_train.npy", g_train.numpy())
np.save(output_dir / "synthetic_fstar_train.npy", f_star_train.numpy())
print(f"Saved STRATIFIED TRAIN data: y={y_train.shape}, g={g_train.shape}, f*={f_star_train.shape}")

#test set (stratified)
f_star_test_strat = generate_stratified_f_star(N_per_subspecies=100, d_f=d_f)  # e.g. 100×16 = 1600 samples
y_test_strat, g_test_strat = generate_data_from_fstar(f_star_test_strat)

np.save(output_dir / "synthetic_y_test_stratified.npy", y_test_strat.numpy())
np.save(output_dir / "synthetic_g_test_stratified.npy", g_test_strat.numpy())
np.save(output_dir / "synthetic_fstar_test_stratified.npy", f_star_test_strat.numpy())
print(f"Saved STRATIFIED TEST data: y={y_test_strat.shape}, g={g_test_strat.shape}, f*={f_star_test_strat.shape}")

# random test set 
f_star_test_rand = generate_sparse_f_star(N_test, d_f, k_active=3)
y_test_rand, g_test_rand = generate_data_from_fstar(f_star_test_rand)

np.save(output_dir / "synthetic_y_test_random.npy", y_test_rand.numpy())
np.save(output_dir / "synthetic_g_test_random.npy", g_test_rand.numpy())
np.save(output_dir / "synthetic_fstar_test_random.npy", f_star_test_rand.numpy())
print(f"Saved RANDOM TEST data: y={y_test_rand.shape}, g={g_test_rand.shape}, f*={f_star_test_rand.shape}")



