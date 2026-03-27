import numpy as np
import pandas as pd
import joblib
from ppca import prob_pca
y = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False).values  # (N, D)
g = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0, low_memory=False).values  # (N, K)
profiles_df = pd.read_csv("./data/profiles.csv")

V_np = profiles_df.iloc[:, 1:].astype(np.float32).values.T  # (D, m)

N, D = y.shape 
K = g.shape[1]  
m = V_np.shape[1]

sigma2 = 1.0  
W_g = np.random.randn(K, m) * 0.1  # (K, m) - Chemical mapping
W_y = np.random.randn(D, m) * 0.1  # (D, m) - Spectral transformation
B_z = np.random.randn(D, m) * 0.1  # (D, m) - Background structure

x_f = np.random.randn(N, m)  #shared latent structure
x_z = np.random.randn(N, m)  #background structure

blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
#blank_mean = np.mean(blanks.values, axis = 0, keepdims=True) #or ppca mean?
X = blanks.values.astype(np.float32)
blank_mean, W_learned, var_hat, _, _ = prob_pca(X, ncomp=20)


def e_step(y, g, W_y, W_g, B_z, sigma2):

    m = W_y.shape[1]
    n_samples = y.shape[0]
    x_f_new = np.zeros((n_samples, m))
    x_z_new = np.zeros((n_samples, m))

    #posterior covariance for x_f
    Sigma_f_inv = np.linalg.pinv((W_g.T @ W_g) / sigma2 + (W_y.T @ W_y) / sigma2 + np.eye(m) * 1e-3)

    #posterior covariance for x_z
    Sigma_z_inv = np.linalg.pinv((B_z.T @ B_z) / sigma2 + np.eye(m) * 1e-3)

    for i in range(n_samples):
        y_i = y[i].reshape(-1, 1)  #ensure shape (D, 1)
        g_i = g[i].reshape(-1, 1)  #ensure shape (K, 1)

        #mean of x_f
        mu_x_f = Sigma_f_inv @ ((W_g.T @ g_i) / sigma2 + (W_y.T @ y_i) / sigma2)

        #compute mean of x_z
        mu_x_z = Sigma_z_inv @ ((B_z.T @ y_i) / sigma2)

        #ensure non-negativity for stability -> dont want negative numbers
        x_f_new[i] = np.maximum(mu_x_f.flatten(), 1e-6)
        x_z_new[i] = np.maximum(mu_x_z.flatten(), 1e-6)

    return x_f_new, x_z_new

def m_step(y, g, x_f, x_z):
    
    # least squares
    W_g_new = np.linalg.pinv(x_f.T @ x_f + np.eye(m) * 1e-6) @ (x_f.T @ g)  # (m, K)
    W_y_new = np.linalg.pinv(x_f.T @ x_f + np.eye(m) * 1e-6) @ (x_f.T @ y)  # (m, D)
    #B_z_new = np.linalg.pinv(x_z.T @ x_z + np.eye(m) * 1e-6) @ (x_z.T @ y)  # (m, D)
    B_z_new = np.linalg.pinv(x_z.T @ x_z + np.eye(m) * 1e-6) @ (x_z.T @ (y - blank_mean))
    #ensure correct shapes
    W_g_new = W_g_new.T  # (K, m)
    W_y_new = W_y_new.T  # (D, m)
    B_z_new = B_z_new.T  # (D, m)

    #noise variance
    sigma2_new = np.mean((y - x_f @ W_y_new.T - x_z @ B_z_new.T) ** 2)

    return W_g_new, W_y_new, B_z_new, sigma2_new



num_iterations = 20
for iter in range(num_iterations):
    print(f"Iteration {iter+1}/{num_iterations}")

    # get latent factors
    x_f, x_z = e_step(y, g, W_y, W_g, B_z, sigma2)

    # update transformation matrices and noise variance
    W_g, W_y, B_z, sigma2 = m_step(y, g, x_f, x_z)

print("yuhuu")


np.save("./pls/probPLS_unfixed/W_g_learned.npy", W_g)
np.save("./pls/probPLS_unfixed/W_y_learned.npy", W_y)
np.save("./pls/probPLS_unfixed/B_z_learned.npy", B_z)
np.save("./pls/probPLS_unfixed/sigma2_learned.npy", np.array([sigma2]))
np.save("./pls/probPLS_unfixed/x_f_learned.npy", x_f)
np.save("./pls/probPLS_unfixed/x_z_learned.npy", x_z)