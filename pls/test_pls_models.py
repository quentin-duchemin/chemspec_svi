import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score


spc = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0, low_memory=False).values  # (N, D)
mg = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0, low_memory=False).values  # (N, K)

mg[mg < 0] = np.nan

#pls1_models = joblib.load("./pls/orig/models/pls1_models.pkl")  # Dict of models for each chemical
#pls2_model = joblib.load("./pls/orig/models/pls2_model.pkl")  # Single model for all chemicals

#pls1_models = joblib.load("pls1_models_manual.pkl")  # Dict of models for each chemical
#pls2_model = joblib.load("pls2_model_manual.pkl")  # Single model for all chemicals

pls1_models = joblib.load("./pls/pls12/models/pls1_models_best.pkl")  # Dict of models for each chemical
pls2_model = joblib.load("./pls/pls12/models/pls2_model_best.pkl")  # Single model for all chemicals



W_g = np.load("./pls/probPLS/W_g_learned.npy")  
W_y = np.load("./pls/probPLS/W_y_learned.npy")  
B_z = np.load("./pls/probPLS/B_z_learned.npy")  
sigma2 = np.load("./pls/probPLS/sigma2_learned.npy")[0]


def infer_pls(y_test, W_y, B_z, sigma2):
    N, D = y_test.shape
    m = W_y.shape[1]
    x_f = np.zeros((N, m))
    x_z = np.zeros((N, m))

    Sigma_f_inv = np.linalg.pinv((W_y.T @ W_y) / sigma2 + np.eye(m) * 1e-2)
    Sigma_z_inv = np.linalg.pinv((B_z.T @ B_z) / sigma2 + np.eye(m) * 1e-2)

    for i in range(N):
        y_i = y_test[i].reshape(-1, 1)
        x_f[i] = (Sigma_f_inv @ (W_y.T @ y_i / sigma2)).flatten()
        x_z[i] = (Sigma_z_inv @ (B_z.T @ y_i / sigma2)).flatten()

    return x_f, x_z



# Infer latent variables for fixed and unfixed Probabilistic PLS
#x_f_spartan_fixed, x_z_spartan_fixed = infer_pls(spc, mg, W_y_sup, W_g_sup, B_z_sup, sigma2_sup)
#g_pred_spartan_fixed = x_f_spartan_fixed @ W_g_sup.T  # (N, K)

x_f, x_z = infer_pls(spc, W_y, B_z, sigma2)
g_pred_ppls = x_f @ W_g.T

# PLS1 Predictions
g_pred_spartan_pls1 = np.zeros_like(mg)
chemical_names = list(pls1_models.keys()) 

for i, chem in enumerate(chemical_names):
    g_pred_spartan_pls1[:, i] = pls1_models[chem].predict(spc).flatten()

# PLS2 Predictions
g_pred_spartan_pls2 = pls2_model.predict(spc)

# Compute RMSE & R² while ignoring NaNs for PLS1 & PLS2
def compute_metrics(y_true, y_pred, model_name):

    rmse_per_component = []
    r2_per_component = []

    print(f"\nComponent-wise Metrics for {model_name}:")
    print("------------------------------------------------")
    
    for i in range(y_true.shape[1]):  # Iterate over components
        mask = ~np.isnan(y_true[:, i]) & ~np.isnan(y_pred[:, i])
        
        if np.sum(mask) == 0:
            rmse = np.nan
            r2 = np.nan
        else:
            rmse = np.sqrt(mean_squared_error(y_true[mask, i], y_pred[mask, i]))
            r2 = r2_score(y_true[mask, i], y_pred[mask, i])
        
        print(f"Component {i+1}: RMSE = {rmse:.4f}, R² = {r2:.4f}")
        rmse_per_component.append(rmse)
        r2_per_component.append(r2)

    # Compute overall RMSE and R² (ignoring NaNs)
    overall_rmse = np.nanmean(rmse_per_component)
    overall_r2 = np.nanmean(r2_per_component)

    print("\nOverall Metrics:")
    print(f"Overall RMSE = {overall_rmse:.4f}")
    print(f"Overall R² = {overall_r2:.4f}")
    print("------------------------------------------------")

    return overall_rmse, overall_r2

print("Statistics of mg (original):")
print("Min:", np.nanmin(mg), "Max:", np.nanmax(mg), "Mean:", np.nanmean(mg))

print("Statistics of mg (after NaN replacement):")
mg_filled = np.nan_to_num(mg, nan=0)  # This is how NaNs were replaced in the old script
print("Min:", np.min(mg_filled), "Max:", np.max(mg_filled), "Mean:", np.mean(mg_filled))

# Compute Metrics
# Compute Metrics for all models
#rmse_spartan_pls_fixed, r2_spartan_pls_fixed = compute_metrics(mg, g_pred_spartan_fixed, "Probabilistic PLS Fixed")
rmse_spartan_pls_unfixed, r2_spartan_pls_unfixed = compute_metrics(mg, g_pred_ppls, "Probabilistic PLS Unfixed")
rmse_spartan_pls1, r2_spartan_pls1 = compute_metrics(mg, g_pred_spartan_pls1, "PLS1")
rmse_spartan_pls2, r2_spartan_pls2 = compute_metrics(mg, g_pred_spartan_pls2, "PLS2")

# Print final summary for comparison
print("\nFinal Model Comparison (Overall Averages):")
#print(f"Probabilistic PLS Fixed:    RMSE = {rmse_spartan_pls_fixed:.4f}, R² = {r2_spartan_pls_fixed:.4f}")
print(f"Probabilistic PLS Unfixed:  RMSE = {rmse_spartan_pls_unfixed:.4f}, R² = {r2_spartan_pls_unfixed:.4f}")
print(f"PLS1:                       RMSE = {rmse_spartan_pls1:.4f}, R² = {r2_spartan_pls1:.4f}")
print(f"PLS2:                       RMSE = {rmse_spartan_pls2:.4f}, R² = {r2_spartan_pls2:.4f}")

# Scatter plot function for predictions
def plot_scatter(y_true, y_pred, model_name, filename):
    """
    Create scatter plot comparing actual vs. predicted values.
    """
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)

    if np.sum(mask) == 0:
        print(f"Warning: No valid data points available for {model_name}. Skipping plot.")
        return

    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_true[mask], y=y_pred[mask], alpha=0.5, s=5)
    plt.xlabel("Actual Chemical Proportions")
    plt.ylabel("Predicted Chemical Proportions")
    plt.title(f"{model_name} Predictions\nRMSE: {np.nanmean(y_true - y_pred):.4f}")
    plt.grid(True)
    plt.savefig(filename, dpi=300)
    plt.show()

# Generate scatter plots
#plot_scatter(mg, g_pred_spartan_fixed, "Probabilistic PLS Fixed", "scatter_fixed_pls_spartan.png")
plot_scatter(mg, g_pred_ppls, "Probabilistic PLS Unfixed", "scatter_unfixed_pls_spartan.png")
plot_scatter(mg, g_pred_spartan_pls1, "PLS1", "scatter_pls1_spartan.png")
plot_scatter(mg, g_pred_spartan_pls2, "PLS2", "scatter_pls2_spartan.png")

print("Scatter plots saved for all models.")


import matplotlib.pyplot as plt
import seaborn as sns


# Loop through each chemical component and generate individual scatter plots
#for i, chem_name in range(mg.shape[1]):  # Iterate over each chemical
for i, chem_name in enumerate(chemical_names):
    plt.figure(figsize=(6, 6))

    #sns.scatterplot(x=mg[:, i], y=g_pred_spartan_fixed[:, i], label="Fixed PLS", color="purple", alpha=0.5)
    sns.scatterplot(x=mg[:, i], y=g_pred_spartan_unfixed[:, i], label="Unfixed PLS", color="blue", alpha=0.5)
    sns.scatterplot(x=mg[:, i], y=g_pred_spartan_pls1[:, i], label="PLS1", color="red", alpha=0.5)
    sns.scatterplot(x=mg[:, i], y=g_pred_spartan_pls2[:, i], label="PLS2", color="green", alpha=0.5)

    plt.xlabel(f"Actual {chem_name} Proportions")
    plt.ylabel(f"Predicted {chem_name} Proportions")
    plt.title(f"Comparison of Predictions for {chem_name} on Spartan Dataset")
    plt.legend()
    plt.grid(True)
    
    # Save the scatter plot
    plt.savefig(f"scatter_chemical_{i+1}.png", dpi=300)
    plt.close()  # Close the figure to save memory

print("Scatter plots saved for all chemical components.")



