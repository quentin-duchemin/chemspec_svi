import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score

# Load datasets
spc = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0, low_memory=False)  
mg = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0, low_memory=False)  
#spc.fillna(0, inplace=True)  #if filling with zero
#mg.fillna(0, inplace=True)


X = spc.values 
Y = mg.values   # No scaling applied
chemicals = mg.columns 
lot_ids = spc.index 
group_num = len(np.unique(lot_ids))

print("Number of unique filters: ", group_num)

# Load trained models
pls1_models = joblib.load("./models/pls1_models.pkl")  
pls2 = joblib.load("./models/pls2_model.pkl")  
optimal_n_components = joblib.load("./models/optimal_n_components.pkl")  

# Split data into train and validation sets grouped by filter lot
X_val = X[lot_ids.isin(lot_ids.unique()[-1:])]
Y_val = Y[lot_ids.isin(lot_ids.unique()[-1:])]

# Make predictions
y_preds_pls1 = {chem: pls1_models[chem].predict(X_val).flatten() for chem in chemicals}
y_preds_pls2 = pls2.predict(X_val)

# Evaluate performance
#r2_scores_pls1 = r2_score(Y_val, np.column_stack([y_preds_pls1[chem] for chem in chemicals]), multioutput='raw_values')
#r2_scores_pls2 = r2_score(Y_val, y_preds_pls2, multioutput='raw_values')

#rmse_scores_pls1 = np.sqrt(mean_squared_error(Y_val, np.column_stack([y_preds_pls1[chem] for chem in chemicals]), multioutput='raw_values'))
#rmse_scores_pls2 = np.sqrt(mean_squared_error(Y_val, y_preds_pls2, multioutput='raw_values'))#
#
#results_df = pd.DataFrame({#
#    "Chemical": chemicals,#
#    "PLS1_R²": r2_scores_pls1,#
#    "PLS1_RMSE": rmse_scores_pls1,#
#    "PLS2_R²": r2_scores_pls2,#
#    "PLS2_RMSE": rmse_scores_pls2#
#})#
#
#print("\nPLS Model Performance Comparison:")
#print(results_df)

# Plot predicted vs actual

def plot_pred_vs_actual(y_actual, y_pred, model_name):
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.ravel()

    for i, chem in enumerate(chemicals):
        ax = axes[i]
        sns.scatterplot(x=y_actual[:, i], y=y_pred[:, i], ax=ax)
        ax.set_title(f"{chem} - {model_name}")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.axline((0, 0), slope=1, color="red", linestyle="--")

    plt.tight_layout()
    plt.show()

plot_pred_vs_actual(Y_val, np.column_stack([y_preds_pls1[chem] for chem in chemicals]), "PLS1")
plot_pred_vs_actual(Y_val, y_preds_pls2, "PLS2")

# Plot residuals
def plot_residuals(y_actual, y_pred, model_name):
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.ravel()

    for i, chem in enumerate(chemicals):
        ax = axes[i]
        residuals = y_actual[:, i] - y_pred[:, i]
        sns.histplot(residuals, bins=30, kde=True, ax=ax)
        ax.set_title(f"{chem} - Residuals ({model_name})")
        ax.set_xlabel("Residuals (Actual - Predicted)")
    
    plt.tight_layout()
    plt.show()

plot_residuals(Y_val, np.column_stack([y_preds_pls1[chem] for chem in chemicals]), "PLS1")
plot_residuals(Y_val, y_preds_pls2, "PLS2")

# Plot RMSE comparison
def plot_rmse_comparison():
    results_df.set_index("Chemical")[["PLS1_RMSE", "PLS2_RMSE"]].plot(kind="bar", figsize=(12, 6), title="PLS1 vs. PLS2 RMSE")
    plt.ylabel("RMSE")
    plt.show()

plot_rmse_comparison()
