import numpy as np
import scipy.linalg

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
def prob_pca_clustered(X, cluster_ids, ncomp=10, epsilon=1e-8):
    """
    Clustered Probabilistic PCA with shared mean and per-cluster W_k and sigma2_k.
    If we have more blank filters and the mean over all blanks has a weird bias, this can be used, but needs much more data
    
    Parameters:
        X (np.ndarray): [N, D] data matrix of all blank filters.
        cluster_ids (List or np.ndarray): [N] cluster label for each row in X.
        ncomp (int): Number of principal components to keep per cluster.
        epsilon (float): Small value to avoid division by zero or negative variance.

    Returns:
        dict with keys:
            - 'mu': shared mean vector (D,)
            - 'W': dict mapping cluster -> W_k (D, ncomp)
            - 'sigma2': dict mapping cluster -> scalar variance
            - 'clusters': list of cluster names
    """
    X = np.asarray(X)
    cluster_ids = np.asarray(cluster_ids)
    assert X.shape[0] == cluster_ids.shape[0], "Mismatch in number of samples"

    # Shared mean across all clusters
    mu_global = np.mean(X, axis=0)
    clusters = np.unique(cluster_ids)

    W_dict = {}
    sigma2_dict = {}

    for cluster in clusters:
        idx = np.where(cluster_ids == cluster)[0]
        X_k = X[idx]
        X_centered = X_k - mu_global
        A = X_centered / np.sqrt(X_centered.shape[0])

        # SVD
        _, d, Vt = scipy.linalg.svd(A, full_matrices=False)
        d = d**2  # Eigenvalues

        # Estimate noise variance
        removed_variance = np.sum(d[ncomp:])
        var_hat = max(removed_variance / max(X.shape[1] - ncomp, epsilon), epsilon)

        # Compute W_k
        d = d[:ncomp]
        V = Vt[:ncomp].T  # [D x ncomp]
        W_k = V * np.sqrt(d - var_hat) #V_n: corresponding eigenvectors, Lambda_n (d): digaonal matrix of top eigenvalues

        W_dict[cluster] = W_k
        sigma2_dict[cluster] = var_hat

    return {
        "mu": mu_global,
        "W": W_dict,
        "sigma2": sigma2_dict,
        "clusters": list(clusters)
    }



spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)
blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
wn = np.array(spc.columns, dtype=float)

X = blanks.values.astype(np.float32)
cluster_ids = blanks.index.values  # assumes index holds filter type (e.g. "MTL_234")

ppca_result = prob_pca_clustered(X, cluster_ids, ncomp=9)

mu_shared = ppca_result["mu"]
W_dict = ppca_result["W"]
sigma2_dict = ppca_result["sigma2"]
clusters = ppca_result["clusters"]

plt.figure()
plt.plot(wn, mu_shared, label='Shared Mean Spectrum')
plt.xlabel("Wavenumber")
plt.ylabel("Absorbance")
plt.title("Shared Mean Spectrum (Clustered PPCA)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


save_dir = Path("./ppca/saved_parameters_clustered")
save_dir.mkdir(parents=True, exist_ok=True)

np.savez(
    save_dir / "ppca_parameters_clustered.npz",
    mu=mu_shared,
    clusters=np.array(clusters),
    **{f"W_{c}": W_dict[c] for c in clusters},
    **{f"sigma2_{c}": np.array(sigma2_dict[c]) for c in clusters}
)
