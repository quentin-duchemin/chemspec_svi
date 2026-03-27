import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score


pls1_models = joblib.load("./pls/orig/models/pls1_models.pkl")
pls2 = joblib.load("./pls/orig/models/pls2_model.pkl")
#scaler_y = joblib.load("./models/scaler_y.pkl")
optimal_n_components = joblib.load("./pls/orig/models/optimal_n_components.pkl")


spc = pd.read_csv("./data/larger_dataset_2/spartan_filters.csv", index_col=0, low_memory=False)
mg = pd.read_csv("./data/larger_dataset_2/spartan_mg.csv", index_col=0, low_memory=False)
spc.fillna(0, inplace=True)  #if filling with zero
mg.fillna(0, inplace=True)


#mean, leaving out needed? 

X_test = spc.values  
Y_test = mg.values 





#transform all back as they ahve been scaled
#Y_test_scaled = scaler_y.transform(Y_test)

# prediction pl1 each sperate
y_preds_scaled_pls1_test = np.column_stack([pls1_models[chem].predict(X_test).flatten() for chem in mg.columns])

#predict pls2
y_preds_scaled_pls2_test = pls2.predict(X_test)

# back to original unit size/scale
Y_test_original = Y_test #scaler_y.inverse_transform(Y_test_scaled)
y_preds_original_pls1_test = y_preds_scaled_pls1_test #scaler_y.inverse_transform(y_preds_scaled_pls1_test)
y_preds_original_pls2_test = y_preds_scaled_pls2_test # scaler_y.inverse_transform(y_preds_scaled_pls2_test)




## Evaluate Performance (RMSE and R²)
r2_scores_pls1_test = r2_score(Y_test_original, y_preds_original_pls1_test, multioutput='raw_values')
r2_scores_pls2_test = r2_score(Y_test_original, y_preds_original_pls2_test, multioutput='raw_values')
rmse_scores_pls1_test = np.sqrt(mean_squared_error(Y_test_original, y_preds_original_pls1_test, multioutput='raw_values'))
rmse_scores_pls2_test = np.sqrt(mean_squared_error(Y_test_original, y_preds_original_pls2_test, multioutput='raw_values'))

# Store and Print Test Results
test_results_df = pd.DataFrame({
    "Chemical": mg.columns,
    "PLS1_R² (Test)": r2_scores_pls1_test,
    "PLS1_RMSE (Test)": rmse_scores_pls1_test,
    "PLS2_R² (Test)": r2_scores_pls2_test,
    "PLS2_RMSE (Test)": rmse_scores_pls2_test
})
print("\nPLS Model Test Performance on Spartan Dataset:")
print(test_results_df)

# Save results
test_results_df.to_csv("pls_test_results.csv", index=False)
print("\nTest results saved to 'pls_test_results.csv'")

### PLOTS ###

# predited vs actual
def plot_pred_vs_actual(y_actual, y_pred, model_name):
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.ravel()

    for i, chem in enumerate(mg.columns):
        ax = axes[i]
        sns.scatterplot(x=y_actual[:, i], y=y_pred[:, i], ax=ax)
        ax.set_title(f"{chem} - {model_name} (Test Data)")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.axline((0, 0), slope=1, color="red", linestyle="--")

    plt.tight_layout()
    plt.show()

plot_pred_vs_actual(Y_test_original, y_preds_original_pls1_test, "PLS1")
plot_pred_vs_actual(Y_test_original, y_preds_original_pls2_test, "PLS2")

# residual distribution
def plot_residuals(y_actual, y_pred, model_name):
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    axes = axes.ravel()

    for i, chem in enumerate(mg.columns):
        ax = axes[i]
        residuals = y_actual[:, i] - y_pred[:, i]
        sns.histplot(residuals, bins=30, kde=True, ax=ax)
        ax.set_title(f"{chem} - Residuals ({model_name}, Test Data)")
        ax.set_xlabel("Residuals (Actual - Predicted)")
    
    plt.tight_layout()
    plt.show()

plot_residuals(Y_test_original, y_preds_original_pls1_test, "PLS1")
plot_residuals(Y_test_original, y_preds_original_pls2_test, "PLS2")

# if available 
def plot_rmse_comparison():
    test_results_df.set_index("Chemical")[["PLS1_RMSE (Test)", "PLS2_RMSE (Test)"]].plot(kind="bar", figsize=(12, 6), title="PLS1 vs. PLS2 RMSE (Test Data)")
    plt.ylabel("RMSE")
    plt.show()

plot_rmse_comparison()


