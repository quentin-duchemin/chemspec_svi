from sklearn.cross_decomposition import PLSRegression
import joblib
import numpy as np
import pandas as pd

manual_n_pls1 = 10  # Fixed number of components for PLS1
manual_n_pls2 = 20  # Fixed number of components for PLS2

spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False).values  # (N, D)
mg = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0, low_memory=False).values  # (N, K)

# train PLS1 with 10 components for each chemical separately
pls1_models_manual = {}
for i, chem in enumerate(["Al", "Ca", "EC", "OC", "Fe", "NO3", "Si", "SO4", "Ti"]):  # Use your actual chemical names
    pls1 = PLSRegression(n_components=manual_n_pls1)
    pls1.fit(spc, mg[:, i])  # Train on each chemical
    pls1_models_manual[chem] = pls1

joblib.dump(pls1_models_manual, "pls1_models_manual.pkl")
print(f"New PLS1 model trained with {manual_n_pls1} components for all chemicals.")

pls2_model_manual = PLSRegression(n_components=manual_n_pls2)
pls2_model_manual.fit(spc, mg)

joblib.dump(pls2_model_manual, "pls2_model_manual.pkl")
print(f"New PLS2 model trained with {manual_n_pls2} components.")
