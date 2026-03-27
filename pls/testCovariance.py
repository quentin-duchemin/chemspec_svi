import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_npy(file_path):
    try:
        return np.load(file_path)
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None

W_g = load_npy("./pls/probPLS_unfixed/W_g_learned.npy")  # (K, m)
W_y = load_npy("./pls/probPLS_unfixed/W_y_learned.npy")  # (D, m)
B_z = load_npy("./pls/probPLS_unfixed/B_z_learned.npy")  # (D, m)
sigma2 = load_npy("./pls/probPLS_unfixed/sigma2_learned.npy")

if W_g is None or W_y is None or B_z is None or sigma2 is None:
    raise ValueError("One or more learned parameters could not be loaded.")

# scalar value from sigma2
sigma2 = float(sigma2[0])  # Ensure it's a scalar
theta2 = 1.0  # Assumed, unless saved separately

K, m = W_g.shape  # (K, m) -> g (chemical species)
D, _ = W_y.shape  # (D, m) -> y (spectral measurements)

# Identity matrices for noise terms
I_K = np.eye(K)  # (K, K)
I_D = np.eye(D)  # (D, D)

try:
    g = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0, low_memory=False).values  # (N, K)
    y = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False).values  # (N, D)
except Exception as e:
    raise ValueError(f"Error loading observed data: {e}")

if g is None or y is None or g.size == 0 or y.size == 0:
    raise ValueError("Observed data (g, y) could not be loaded or is empty.")
#empirical covariance
Sigma_yy_empirical = np.cov(y, rowvar=False)

#theoretical covariance terms
Sigma_gg = W_g @ W_g.T + theta2 * I_K  # Covariance of g
Sigma_yy = W_y @ W_y.T + B_z @ B_z.T + sigma2 * I_D  # Covariance of y
Sigma_gy = W_g @ W_y.T  # Cross-covariance

#full joint covariance matrix
Sigma_joint = np.block([
    [Sigma_gg, Sigma_gy], 
    [Sigma_gy.T, Sigma_yy]
])

scaler = StandardScaler()
data_matrix_scaled = scaler.fit_transform(np.hstack([g, y]))
nonSclaled = np.hstack([g, y])
Sigma_empirical = np.cov(nonSclaled, rowvar=False)

Sigma_difference = Sigma_joint - Sigma_empirical

print("\n--- Theoretical Covariance Matrix of (g, y) ---")
print(Sigma_joint)

print("\n--- Empirical Covariance Matrix (After Scaling) ---")
print(Sigma_empirical)

print("\n--- Difference Between Theoretical and Empirical Covariance ---")
print(Sigma_difference)
