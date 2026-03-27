import numpy as np
import scipy
import matplotlib.pyplot as plt
import pandas as pd
from ppca import prob_pca
blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
X = blanks.values.astype(np.float32)

print(f"Dataset shape: {X.shape}")
print(f"Min: {np.min(X)}, Max: {np.max(X)}")
print(f"Mean: {np.mean(X)}, Std Dev: {np.std(X)}")

rank_X = np.linalg.matrix_rank(X)
print(f"Matrix Rank: {rank_X}")

ncomp = min(rank_X - 1, 5)  # Ensure ncomp is smaller than rank

mu, W, var_hat, d, V = prob_pca(X, ncomp=ncomp)

_, d, _ = scipy.linalg.svd(X / np.sqrt(X.shape[0]))
removed_variance = np.sum(d[ncomp:])

print(f"Estimated noise variance (var_hat): {var_hat}")
print(f"Sum of removed eigenvalues: {removed_variance}")

assert not np.any(np.isnan(W)), "ERROR: W contains NaN values!"

assert var_hat > 0, f"ERROR: var_hat is negative! (var_hat = {var_hat})"

assert removed_variance > 1e-6, "ERROR: Removed variance is too small! Try reducing ncomp."

print("All good")
