import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, r2_score


spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)  
mg = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0, low_memory=False)  

X = spc.values 
Y = mg.values   
wavenumbers = np.array(spc.columns, dtype=float) 
chemicals = mg.columns 
lot_ids = spc.index 
group_num = len(np.unique(lot_ids))

print("Number of unique filters: ", group_num)

# standardize Y (targets)
scaler_y = StandardScaler()
Y_scaled = scaler_y.fit_transform(Y)  # Standardized chemical species

#split dat into train and val data grouped by filter lot (4)
group_kfold = GroupKFold(n_splits=group_num)
train_idx, val_idx = next(group_kfold.split(X, Y_scaled, groups=lot_ids))

X_train, X_val = X[train_idx], X[val_idx]
Y_train, Y_val = Y_scaled[train_idx], Y_scaled[val_idx]

#take best number of components (PLS1)
optimal_n_components = {}
for i, chem in enumerate(chemicals):
    best_n = 1
    best_rmse = 9999
#https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
    for n in range(1, 100):
        group_kfold_inner = GroupKFold(n_splits=3)
        rmse_scores = []

        for train_idx_cv, val_idx_cv in group_kfold_inner.split(X_train, Y_train[:, i], groups=lot_ids[train_idx]):
            #https://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.PLSRegression.html
            pls = PLSRegression(n_components=n)
            pls.fit(X_train[train_idx_cv], Y_train[train_idx_cv, i]) #select only one echemical column "i"
            y_pred = pls.predict(X_train[val_idx_cv])
            rmse = np.sqrt(mean_squared_error(Y_train[val_idx_cv, i], y_pred))
            rmse_scores.append(rmse)

        avg_rmse = np.mean(rmse_scores)
        if avg_rmse < best_rmse:
            best_rmse = avg_rmse
            best_n = n

    optimal_n_components[chem] = best_n
    print(f"PLS1: Best `n_components` for {chem}: {best_n}, RMSE: {best_rmse:.3f}")

# train final pls1 with best component number
pls1_models = {}
y_preds_scaled_pls1 = {}

for i, chem in enumerate(chemicals):
    best_n = optimal_n_components[chem]
    pls1 = PLSRegression(n_components=best_n)
    pls1.fit(X_train, Y_train[:, i])
    
    pls1_models[chem] = pls1
    y_preds_scaled_pls1[chem] = pls1.predict(X_val).flatten()


## do the same now for pls2, first optimize component number
best_n_pls2 = 1
best_rmse_pls2 = 9999

for n in range(1, 100):
    group_kfold_inner = GroupKFold(n_splits=3)
    rmse_scores = []

    for train_idx_cv, val_idx_cv in group_kfold_inner.split(X_train, Y_train, groups=lot_ids[train_idx]):
        pls2 = PLSRegression(n_components=n)
        pls2.fit(X_train[train_idx_cv], Y_train[train_idx_cv])
        y_pred = pls2.predict(X_train[val_idx_cv])
        rmse = np.sqrt(mean_squared_error(Y_train[val_idx_cv], y_pred))
        rmse_scores.append(rmse)

    avg_rmse = np.mean(rmse_scores)
    if avg_rmse < best_rmse_pls2:
        best_rmse_pls2 = avg_rmse
        best_n_pls2 = n

print(f"PLS2: Best `n_components`: {best_n_pls2}, RMSE: {best_rmse_pls2:.3f}")

#train final pls2 with best component number
pls2 = PLSRegression(n_components=best_n_pls2)
pls2.fit(X_train, Y_train)
y_preds_scaled_pls2 = pls2.predict(X_val)


##for evaluation with validation (test for spartan seperate)

#invert predicted units back to the original unit as they have been standardized before
Y_val_original = scaler_y.inverse_transform(Y_val)
y_preds_original_pls1 = scaler_y.inverse_transform(np.column_stack([y_preds_scaled_pls1[chem] for chem in chemicals]))
y_preds_original_pls2 = scaler_y.inverse_transform(y_preds_scaled_pls2)

#eval performance
r2_scores_pls1 = r2_score(Y_val_original, y_preds_original_pls1, multioutput='raw_values')
r2_scores_pls2 = r2_score(Y_val_original, y_preds_original_pls2, multioutput='raw_values')

rmse_scores_pls1 = np.sqrt(mean_squared_error(Y_val_original, y_preds_original_pls1, multioutput='raw_values'))
rmse_scores_pls2 = np.sqrt(mean_squared_error(Y_val_original, y_preds_original_pls2, multioutput='raw_values'))

results_df = pd.DataFrame({
    "Chemical": chemicals,
    "PLS1_R²": r2_scores_pls1,
    "PLS1_RMSE": rmse_scores_pls1,
    "PLS2_R²": r2_scores_pls2,
    "PLS2_RMSE": rmse_scores_pls2
})

print("\nPLS Model Performance Comparison:")
print(results_df)

results_df.to_csv("pls_comparison_results.csv", index=False)

### Plot Functions ###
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

plot_pred_vs_actual(Y_val_original, y_preds_original_pls1, "PLS1")
plot_pred_vs_actual(Y_val_original, y_preds_original_pls2, "PLS2")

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

plot_residuals(Y_val_original, y_preds_original_pls1, "PLS1")
plot_residuals(Y_val_original, y_preds_original_pls2, "PLS2")

def plot_rmse_comparison():
    results_df.set_index("Chemical")[["PLS1_RMSE", "PLS2_RMSE"]].plot(kind="bar", figsize=(12, 6), title="PLS1 vs. PLS2 RMSE")
    plt.ylabel("RMSE")
    plt.show()

plot_rmse_comparison()

# Save trained models and scalers
joblib.dump(pls1_models, "pls1_models.pkl")  
joblib.dump(pls2, "pls2_model.pkl")  
joblib.dump(scaler_y, "scaler_y.pkl")  
joblib.dump(optimal_n_components, "optimal_n_components.pkl") 

print("models are saved")