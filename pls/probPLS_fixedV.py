import numpy as np
import pandas as pd
import joblib

from ppca import prob_pca


spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False).values  # (N, D)
mg = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0, low_memory=False).values  # (N, K)
profiles_df = pd.read_csv("./data/profiles.csv")

blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
#blank_mean = np.mean(blanks.values, axis = 0, keepdims=True) #or ppca mean?
X = blanks.values.astype(np.float32)
blank_mean, W_learned, var_hat, _, _ = prob_pca(X, ncomp=10)

V_np = profiles_df.iloc[:, 1:].astype(np.float32).values.T  # (D, m)

N, D = spc.shape  # N = samples, D = wavelengths
K = mg.shape[1]  # K = chemicals
m = V_np.shape[1]  # Number of latent sources


sigma2 = 1.0  #noise variance
W_f = np.random.randn(m, m) * 0.1  # (m, m) - transformation from x_f to f_s
B_z = np.random.randn(D, m) * 0.1  # (D, m) - background filter structure
B_x = np.random.randn(D, m) * 0.1  # (D, m) - input-specific structure

# Compute W_y and W_g based on fixed's approach
W_y = V_np @ W_f  # (D, m) @ (m, m) = (D, m)

#try with random one
#A = np.random.randn(K, m) * 0.1  # (K, m) - mapping from f_s to g

A = np.eye(K, m)  # Identity matrix

W_g = A @ W_f  # (K, m) - mapping from x_f to g

# latent variables
x_f = np.random.randn(N, m)  # independent Gaussian latent variable
x_z = np.random.randn(N, m)  # independent Gaussian latent variable

#estimate x_f and x_z**
def e_step(y, g, W_y, W_g, B_z, B_x, sigma2):
    m = W_y.shape[1]  # Number of sources
    n_samples = y.shape[0]
    x_f_new = np.zeros((n_samples, m))
    x_z_new = np.zeros((n_samples, m))

    # posterior covariance for x_f
    Sigma_f_inv = np.linalg.pinv((W_g.T @ W_g) / sigma2 + (W_y.T @ W_y) / sigma2 + np.eye(m) * 1e-3)

    # posterior covariance for x_z
    Sigma_z_inv = np.linalg.pinv((B_z.T @ B_z) / sigma2 + np.eye(m) * 1e-3)

    for i in range(n_samples):
        y_i = y[i].reshape(-1, 1)  # Ensure shape (D, 1)
        g_i = g[i].reshape(-1, 1)  # Ensure shape (K, 1)

        #mean of x_f
        mu_x_f = Sigma_f_inv @ ((W_g.T @ g_i) / sigma2 + (W_y.T @ y_i) / sigma2)

        #mean of x_z
        mu_x_z = Sigma_z_inv @ ((B_z.T @ y_i) / sigma2)


        #trying to prevent negatives -> get only over zero
        x_f_new[i] = mu_x_f.flatten()  # Convert (m,1) to (m,)
        #x_f_new[i] = np.maximum(mu_x_f.flatten(), 1e-6)
        x_z_new[i] = mu_x_z.flatten()  # Convert (m,1) to (m,)
        #x_z_new[i] = np.maximum(mu_x_z.flatten(), 1e-6) 

    return x_f_new, x_z_new
def m_step(y, g, x_f, x_z, V_np, A):
    
    # Compute W_f using least squares (W_f = (Xt_f Xf)^-1 Xt_f g)
    #W_f_new = np.linalg.pinv(x_f.T @ x_f + np.eye(m) * 1e-6) @ (x_f.T @ y)  # (m, m)
    W_f_new = np.linalg.pinv(x_f.T @ x_f + np.eye(m) * 1e-6) @ (x_f.T @ g)  # (m, m) - Correct


    #W_y and W_g based on the new W_f
    W_y_new = V_np @ W_f_new  # (D, m) @ (m, m) = (D, m)
    W_g_new = A @ W_f_new  # (K, m) @ (m, m) = (K, m)
    #W_g_new = np.maximum(A @ W_f_new, 0)  # (K, m) @ (m, m) = (K, m) ??

    # least squares for computation
    #B_z_new = np.linalg.pinv(x_z.T @ x_z + np.eye(m) * 1e-6) @ (x_z.T @ y)  # (m, D)
    B_z_new = np.linalg.pinv(x_z.T @ x_z + np.eye(m) * 1e-6) @ (x_z.T @ (y - blank_mean))  # (m, D)
    B_x_new = np.linalg.pinv(x_f.T @ x_f + np.eye(m) * 1e-6) @ (x_f.T @ y)  # (m, D)

    # corect shapes?
    W_f_new = W_f_new.T  # (m, m)
    B_z_new = B_z_new.T  # (D, m)
    B_x_new = B_x_new.T  # (D, m)
    print(f"Shapes: y={y.shape}, x_f={x_f.shape}, W_y={W_y_new.shape}, x_z={x_z.shape}, B_z={B_z_new.shape}")

    # fix shape issue: no need to transpose W_y or B_z
    sigma2_new = np.mean((y - x_f @ W_y_new.T - x_z @ B_z_new.T) ** 2)


    return W_f_new, W_y_new, W_g_new, B_z_new, B_x_new, sigma2_new


#em algo
num_iterations = 20
for iter in range(num_iterations):
    print(f"Iteration {iter+1}/{num_iterations}")

    x_f, x_z = e_step(spc, mg, W_y, W_g, B_z, B_x, sigma2)

    #update transformation matrices and noise variance
    W_f, W_y, W_g, B_z, B_x, sigma2 = m_step(spc, mg, x_f, x_z, V_np, A)


print("at least running yay")
# Save learned transformation matrices and parameters
np.save("./pls/probPLS_fixed/W_f_learned.npy", W_f)
np.save("./pls/probPLS_fixed/W_y_learned.npy", W_y)
np.save("./pls/probPLS_fixed/W_g_learned.npy", W_g)
np.save("./pls/probPLS_fixed/B_z_learned.npy", B_z)
np.save("./pls/probPLS_fixed/B_x_learned.npy", B_x)
np.save("./pls/probPLS_fixed/sigma2_learned.npy", np.array([sigma2]))
np.save("./pls/probPLS_fixed/x_f_learned.npy", x_f)
np.save("./pls/probPLS_fixed/x_z_learned.npy", x_z)
