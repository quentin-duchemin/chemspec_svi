import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import numpy as np

spc = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0, low_memory=False)



spc_np = spc.values.astype(np.float32)



pca = PCA(n_components=100).fit(spc_np)

#compute cumulative explained variance
explained_variance = np.cumsum(pca.explained_variance_ratio_)

# cumulative explained variance
plt.figure(figsize=(10,5))
plt.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o', linestyle='-')
plt.axhline(y=0.95, color='r', linestyle='--', label="95% Variance Threshold")
plt.axhline(y=0.90, color='g', linestyle='--', label="90% Variance Threshold")
plt.xlabel("Number of Principal Components (q)")
plt.ylabel("Cumulative Explained Variance")
plt.title("Choosing Optimal q Using PCA")
plt.legend()
plt.grid(True)
plt.show()


optimal_q = np.argmax(explained_variance >= 0.95) + 1
print(f"Optimal q (explaining 95% variance): {optimal_q}")
