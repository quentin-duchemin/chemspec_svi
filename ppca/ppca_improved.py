import numpy as np
import pandas as pd
import scipy
import matplotlib.pyplot as plt

def prob_pca(X,ncomp=10):
    X = np.array(X)
    mu = np.mean(X,axis=0)
    
    A = (X - mu)/np.sqrt(X.shape[0])
    #could truncate for too big X (D² runtime)

    _,d,V = scipy.linalg.svd(A)
    d = d**2 #to eigenvalues
    
    # estimate of the variance of the noise.
    # we use only the last components to make sure the data used to estimate of
    # this variance and the one of the matrix W are independent (due to Cochran's theorem)


    #var_hat = np.sum(d[ncomp:])/(X.shape[1]-ncomp) #BECOMES ZERO if np.sum is too small
    #if ncomp too large, removing too many components results in var_hat being zero
    removed_variance = np.sum(d[ncomp:]) #sum of discarded deigenvalues
    epsilon = 1e-8  
    var_hat = max(removed_variance / max(X.shape[1] - ncomp, epsilon), epsilon)



    d = d[:ncomp]
    V = V[:ncomp,:].T
    W = V*np.sqrt(d-var_hat)
#V and d contain the eigenvalues and vectors of the empirical covariance matrix
# Sigma = var_hat*np.ones(X.shape[1]) + W @ W.T
    return mu,W,var_hat,d,V


def prob_pca_scan(X,Xte,max_ncomp=40):
#Efficient procedure for scanning the log-density of samples in Xte
#based on the ppca covariance model over a number of components.    
    X = np.array(X)
    Xte = np.array(Xte)
      
    # Center data by subtracting the mean
    mu = np.mean(X,axis=0)
    X = X -mu
    Xte = Xte - mu
    te_norm = np.sum(Xte**2,axis=1)
    log_dens = np.zeros([Xte.shape[0],max_ncomp])
    log_dens[:] = -0.5*X.shape[1]*np.log(2*np.pi)

    # Compute SVD of the training data
    A = X/np.sqrt(X.shape[0])
    _,d,V = scipy.linalg.svd(A)
    V = V[:max_ncomp,:].T
    d = d**2

    # Project test data onto principal components
    Zte = Xte @ V
    
    dtot = np.sum(d)
    logd = 0
    
    # Compute log-densities
    for q in range(max_ncomp):
        dtot = dtot - d[q]
        var_hat = dtot/(X.shape[1]-q-1)
        logd = logd + np.log(d[q])
        dd = (d -var_hat)[:(q+1)]
        dd = dd/d[:(q+1)]

        log_det = (X.shape[1]-q-1)*np.log(var_hat) + logd
        log_dens[:,q] = log_dens[:,q] - 0.5*log_det - (0.5/var_hat)*(te_norm - np.sum((Zte[:,:(q+1)]*dd)*Zte[:,:(q+1)],axis=1))

    return log_dens


# Load dataset
#spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)
#blanks = pd.read_csv("./data/larger_dataset_2/blank_filters.csv", index_col=0, low_memory=False)
spc = pd.read_csv("./data/lab_samples/organics_spc_interpolated.csv", index_col=0, low_memory=False)
blanks = pd.read_csv("./data/lab_samples/lab_blanks_interpolated.csv", index_col=0, low_memory=False)
wn = np.array(spc.columns, dtype=float)


# Apply PPCA to blank filters
X = blanks.values.astype(np.float32)
mu_learned, W_learned, var_hat, _, _ = prob_pca(X, ncomp=9)

# Plot the learned mean spectrum
plt.figure()
plt.plot(wn, mu_learned, label='Learned Mean Spectrum')
plt.xlabel("Wavenumber")
plt.ylabel("Absorbance")
plt.title("Learned Mean Spectrum (Simplified PPCA)")
plt.legend()
plt.show()


# Save learned parameters
np.savez("./ppca/saved_parameters/ppca_parameters_lab.npz", mu=mu_learned, W=W_learned, var_hat=var_hat)
