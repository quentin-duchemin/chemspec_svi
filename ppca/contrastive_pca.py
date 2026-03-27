import numpy as np
from scipy.linalg import eigh
import pandas as pd
import matplotlib.pyplot as plt

import numpy as np
from sklearn.decomposition import PCA
#Abid et al. (NeurIPS 2018)
def contrastive_pca(X_target, X_background, alpha=1.0, n_components=10):
    
    mu_target = np.mean(X_target, axis=0)
    X_target_centered = X_target - mu_target
    X_bg_centered = X_background - np.mean(X_background, axis=0)

    # Compute covariance matrices
    cov_target = np.cov(X_target_centered, rowvar=False)
    cov_background = np.cov(X_bg_centered, rowvar=False)

    # Contrastive covariance
    cov_cPCA = cov_target - alpha * cov_background

    # Eigen-decomposition
    eigvals, eigvecs = np.linalg.eigh(cov_cPCA)
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx][:n_components]
    eigvecs = eigvecs[:, idx][:, :n_components]

    #components = eigvecs[:, :n_components]
    #return components, eigvals[:n_components]

    # Construct W (like in PPCA)
    var_hat = max(np.mean(eigvals[n_components:]) if n_components < len(eigvals) else 1e-8, 1e-8)
    W = eigvecs * np.sqrt(np.maximum(eigvals - var_hat, 0))

    return mu_target, W, var_hat



spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)
blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
wn = np.array(spc.columns, dtype=float)

lot_id = "MTL_234"
blanks_one_lot = blanks.loc[blanks.index == lot_id]
print(f"Filtered to lot: {lot_id}, total samples: {blanks_one_lot.shape[0]}")


X = blanks_one_lot.values.astype(np.float32)
mu_c, W_c, var_hat_c = contrastive_pca(X_target=real_filters, X_background=blanks, alpha=1.0, n_components=9)

# Plot the learned mean spectrum
plt.figure()
plt.plot(wn, mu_learned, label='Learned Mean Spectrum')
plt.xlabel("Wavenumber")
plt.ylabel("Absorbance")
plt.title("Learned Mean Spectrum (Simplified PPCA)")
plt.legend()
plt.show()


np.savez("./ppca/saved_parameters/ppca_parameters_MTL234.npz", mu=mu_learned, W=W_learned, var_hat=var_hat)

