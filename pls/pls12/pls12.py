import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)  
mg = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0, low_memory=False)  

X = spc.values
Y = mg.values  # No scaling applied
wavenumbers = np.array(spc.columns, dtype=float)
chemicals = mg.columns
lot_ids = spc.index
group_num = len(np.unique(lot_ids))

print("Number of unique filters: ", group_num)

# split data into train and validation sets grouped by filter/lot
group_kfold = GroupKFold(n_splits=group_num)
train_idx, val_idx = next(group_kfold.split(X, Y, groups=lot_ids))

X_train, X_val = X[train_idx], X[val_idx]
Y_train, Y_val = Y[train_idx], Y[val_idx]


#second derivative method, as confirmation of one standard error rule
def find_elbow_point(rmse_values):
    rmse_diff = np.diff(rmse_values)
    rmse_diff2 = np.diff(rmse_diff)

    elbow_index = np.argmin(rmse_diff2) + 1  # +1 because diff reduces length by 1
    return elbow_index

#we use this to get best number of comp without overfitting
def one_standard_error_rule(rmse_values):
    best_rmse = min(rmse_values)
    std_rmse = np.std(rmse_values)

    for i, rmse in enumerate(rmse_values):
        if rmse < best_rmse + std_rmse:
            return i + 1  # Components start from 1

# optimize num components for pls1
optimal_n_components = {}
rmse_values_pls1 = {}

for i, chem in enumerate(chemicals):
    rmse_values = []

    for n in range(1, 100):
        group_kfold_inner = GroupKFold(n_splits=3)
        rmse_scores = []

        for train_idx_cv, val_idx_cv in group_kfold_inner.split(X_train, Y_train[:, i], groups=lot_ids[train_idx]):
            pls = PLSRegression(n_components=n)
            pls.fit(X_train[train_idx_cv], Y_train[train_idx_cv, i])
            y_pred = pls.predict(X_train[val_idx_cv])
            rmse = np.sqrt(mean_squared_error(Y_train[val_idx_cv, i], y_pred))
            rmse_scores.append(rmse)

        avg_rmse = np.mean(rmse_scores)
        rmse_values.append(avg_rmse)

    rmse_values_pls1[chem] = rmse_values
    #selection methods
    best_n_elbow = find_elbow_point(rmse_values)
    best_n_one_se = one_standard_error_rule(rmse_values)

    # save based on one standard error rule
    optimal_n_components[chem] = best_n_one_se  

    print(f"PLS1 - {chem}: Elbow Method = {best_n_elbow}, One Std Error Rule = {best_n_one_se}")

# train final pls1 models using one standard error rule
pls1_models = {}
y_preds_pls1 = {}

for i, chem in enumerate(chemicals):
    best_n = optimal_n_components[chem]
    pls1 = PLSRegression(n_components=best_n)
    pls1.fit(X_train, Y_train[:, i])
    
    pls1_models[chem] = pls1
    y_preds_pls1[chem] = pls1.predict(X_val).flatten()

#optimize number of components for pls2
rmse_values_pls2 = []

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
    rmse_values_pls2.append(avg_rmse)

best_n_pls2_elbow = find_elbow_point(rmse_values_pls2)
best_n_pls2_one_se = one_standard_error_rule(rmse_values_pls2)


print(f"PLS2 optimal components based on Elbow Method: {best_n_pls2_elbow}")
print(f"PLS2 optimal components based on One Standard Error Rule: {best_n_pls2_one_se}")

# again one standard error rule for pls2
final_n_components_pls2 = best_n_pls2_one_se  

#train pls2
pls2 = PLSRegression(n_components=final_n_components_pls2)
pls2.fit(X_train, Y_train)
y_preds_pls2 = pls2.predict(X_val)

joblib.dump(pls1_models, "pls1_models.pkl")  
joblib.dump(pls2, "pls2_model_selected.pkl")  
joblib.dump(optimal_n_components, "optimal_n_components.pkl") 

print(f"Final chosen number of components for PLS2: {final_n_components_pls2}")

plt.figure(figsize=(12, 6))
plt.plot(range(1, len(rmse_values_pls2) + 1), rmse_values_pls2, label='PLS2 RMSE', marker='o')
plt.axvline(best_n_pls2_elbow, color='red', linestyle="--", label="Elbow Point")
plt.axvline(best_n_pls2_one_se, color='green', linestyle="--", label="1 Std Error Rule")

plt.xlabel("Number of Components")
plt.ylabel("RMSE")
plt.title("PLS2: RMSE vs. Number of Components")
plt.legend()
plt.show()

# Plot RMSE for PLS1
plt.figure(figsize=(12, 6))
for chem in chemicals:
    plt.plot(range(1, 100), rmse_values_pls1[chem], label=f'PLS1 {chem}', linestyle='dashed')

plt.xlabel("Number of Components")
plt.ylabel("RMSE")
plt.title("PLS1: RMSE vs. Number of Components")
plt.legend()
plt.show()
