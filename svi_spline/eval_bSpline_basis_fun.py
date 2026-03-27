import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import BSpline
from sklearn.metrics import mean_squared_error, r2_score

def generate_weighted_random_knots(wl_min=500, wl_max=4000, num_knots=80, seed=None):
    if seed is not None:
        np.random.seed(seed)

    # Region definitions: (start, end, weight)
    #regions = [
    #    (500, 750, 0.02),   
    #    (750, 2000, 0.62),   
    #    (2000, 2800, 0.02),  
    #    (2800, 3700, 0.32),  h
    #    (3700, 4000, 0.02),  
    #]
    regions = [
        (500, 2100, 0.55),    
        (2000, 2800, 0.05),  
        (2800, 4000, 0.40),   
    ]

    knots = []
    for start, end, weight in regions:
        n = int(round(weight * num_knots))
        if n <= 1:
            continue
        region_knots = np.random.uniform(start, end, size=n)
        knots.extend(region_knots)

    # Sort and remove duplicates, otherwise we may get floating point error thiingy
    knots = np.unique(knots)
    return knots

def generate_bspline_basis(wavelengths, num_knots=50, degree=3, method="log"):
    wl_min, wl_max = wavelengths[0], wavelengths[-1]
    if method == "lin":
        interior = np.linspace(wl_min, wl_max, num_knots)
    elif method == "log":
        # Log-spacing for denser low-wavelength placement
        interior = np.logspace(np.log10(wl_min + 1e-6), np.log10(wl_max), num_knots)
        interior = np.round(interior, decimals=6)
        interior = np.unique(np.sort(interior))  # Remove duplicates and ensure order
    elif method == "random":
        n_dense = int(num_knots * 0.5)
        n_sparse = num_knots - n_dense
        
        split_point = wl_min + 0.33 * (wl_max - wl_min)

        dense_knots = np.random.uniform(wl_min, split_point, n_dense)
        sparse_knots = np.random.uniform(split_point, wl_max, n_sparse)

        interior = np.concatenate([dense_knots, sparse_knots])
    elif method == "smarterRandom":
        interior = generate_weighted_random_knots(
            wl_min=wavelengths[0], 
            wl_max=wavelengths[-1], 
            num_knots=80,
            seed=42  # Optional for reproducibility
        )

        knots = np.concatenate([
            np.repeat(wavelengths[0], degree),
            interior,
            np.repeat(wavelengths[-1], degree)
        ])
    else: 
        raise ValueError("Unknown method: choose 'log', or 'random'")
    
    interior = np.unique(interior)  #just in case
    knots = np.concatenate([
        np.repeat(wl_min, degree),
        interior,
        np.repeat(wl_max, degree)
    ])

    
    L = len(knots) - degree - 1
    U = np.zeros((len(wavelengths), L))
    for i in range(L):
        coeffs = np.zeros(L)
        coeffs[i] = 1.0
        U[:, i] = BSpline(knots, coeffs, degree)(wavelengths)
    return U, knots

def project_and_plot(wavelengths, y, U, title=""):
    coeffs, *_ = np.linalg.lstsq(U, y, rcond=None)
    y_rec     = U @ coeffs
    resid     = y - y_rec

    plt.figure(figsize=(8, 4))
    plt.plot(wavelengths, y,    label="Original")
    plt.plot(wavelengths, y_rec, "--", label="Reconstructed")
    plt.plot(wavelengths, resid, ":", label="Residual")
    plt.title(title)
    plt.xlabel("Wavenumber")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

y_df       = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
wavelengths= y_df.columns.astype(float).values  # real wavenumbers
y_real     = y_df.values.astype(np.float32)     # shape [N, D]

U, knots   = generate_bspline_basis(wavelengths,
                                    num_knots=250,
                                    degree=3, method="lin")

project_and_plot(wavelengths,
                 y_real[10],
                 U,
                 title="Sample Spectrum #10")

V_df    = pd.read_csv("./data/V_aligned.csv", index_col=0)
V_ref   = V_df.values.astype(np.float32)       # shape [D, s]
D, s    = V_ref.shape

mses, r2s = [], []
for j in range(s):
    vj = V_ref[:, j]
    coeffs, *_ = np.linalg.lstsq(U, vj, rcond=None)
    vj_rec     = U @ coeffs
    mses.append(mean_squared_error(vj, vj_rec))
    r2s.append(r2_score(vj, vj_rec))

    if j < 16:
        project_and_plot(wavelengths,
                         vj,
                         U,
                         title=f"V_ref Component {j+1} (R²={r2s[j]:.3f})")



print("Component |    MSE    |   R²")
print("--------------------------------")
for j in range(s):
    print(f"{j+1:>9d} | {mses[j]:8.3e} | {r2s[j]:7.3f}")
print("--------------------------------")
print(f"Average  | {np.mean(mses):8.3e} | {np.mean(r2s):7.3f}")




def normalize_basis(U, method="l2"):
    if method == "l2":
        norms = np.linalg.norm(U, axis=0, keepdims=True)
        return U / norms
    elif method == "max":
        max_vals = np.max(np.abs(U), axis=0, keepdims=True)
        return U / max_vals
    elif method == "zscore":
        mean = np.mean(U, axis=0, keepdims=True)
        std = np.std(U, axis=0, keepdims=True)
        return (U - mean) / std
    else:
        raise ValueError("Unknown normalization method")

U_norm = normalize_basis(U, method="l2")

plt.figure(figsize=(10, 4))
for i in range(U.shape[1]):
    plt.plot(wavelengths, U[:, i], alpha=0.6)
plt.title("Original B-Spline Basis Functions (U)")
plt.xlabel("Wavenumber")
plt.ylabel("Basis Value")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 4))
for i in range(U_norm.shape[1]):
    plt.plot(wavelengths, U_norm[:, i], alpha=0.6)
plt.title("Normalized B-Spline Basis Functions (L2 norm)")
plt.xlabel("Wavenumber")
plt.ylabel("Normalized Basis Value")
plt.grid(True)
plt.tight_layout()
plt.show()

