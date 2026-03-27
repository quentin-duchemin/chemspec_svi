import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
from svi.MeanField import Encoder as MFEncoder
from svi_mixture.MeanFieldSynth import Encoder as SynthEncoder
from svi_mixture.MeanFieldMixture3 import MixtureEncoder
from torch.distributions import constraints
import pyro

# === Setup ===
pyro.clear_param_store()
torch.serialization.add_safe_globals([
    constraints._Real,
    constraints._GreaterThan,
    constraints._Interval
])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
subspecies_toPlot = [
    "ammsulf_Dp0", "ammsulf_Dp1", "ammsulf_Dp2",
    "BB", "oleic-acid", "srfa", "succinic-acid",
    "sucrose", "iron(III)-oxide", "iron(II)-oxide"
]
# === Load Data ===
import pandas as pd
import numpy as np
import torch

# Load CSVs into DataFrames
y_test_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_test_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)

# Convert to NumPy arrays (float32)
y_test_np = y_test_df.values.astype(np.float32)
g_test_np = g_test_df.values.astype(np.float32)

# Convert to PyTorch tensors on correct device
y_test = torch.tensor(y_test_np, dtype=torch.float32, device=device)
g_test = torch.tensor(g_test_np, dtype=torch.float32, device=device)

# === Load A matrix ===
A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
chemical_names = A_df.index.tolist()
subspecies = A_df.columns.tolist()
A = torch.tensor(A_df.values, dtype=torch.float32, device=device)


# Index of the instance you want to visualize
i = 0

# Get spectrum and convert to CPU numpy
y_i = y_test[i].cpu().numpy()

plt.figure(figsize=(10, 3))
plt.plot(y_i, color='steelblue', linewidth=2.5)
plt.title(f"Spectrum $y$", fontsize=14)
plt.xlabel("Spectral Index")
plt.ylabel("Intensity")
plt.grid(True)
plt.tight_layout()
#plt.savefig("spectrum_y_instance.png", dpi=300)
plt.show()



# Chemical names
chemical_names = A_df.index.tolist()
g_i = g_test[i].cpu().numpy()

plt.figure(figsize=(8, 4))
bars = plt.bar(chemical_names, g_i, color='steelblue')
plt.title(f"Chemical Concentrations $g$", fontsize=14)
plt.ylabel("Concentration")
plt.xticks(rotation=45, ha='right')
plt.grid(True, axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
#plt.savefig("chemicals_g_instance.png", dpi=300)
plt.show()


print(f"Chemical Loadings for sample {i}:\n")
for name, val in zip(chemical_names, g_i):
    print(f"{name:<20}: {val:.4f}")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load aligned subspecies profiles (2785 rows, 16 columns)
V_df = pd.read_csv("./data/V_aligned.csv", index_col=0)

# Get the column (subspecies) names
subspecies_names = V_df.columns.tolist()

# Randomly pick 2 subspecies
selected = np.random.choice(subspecies_names, size=2, replace=False)

# Plot each one separately
for idx, name in enumerate(selected):
    v = V_df[name].values.astype(np.float32)
    
    plt.figure(figsize=(10, 3))
    plt.plot(v, linewidth=2, color='steelblue')
    plt.title(f"Subspecies Profile: {name}", fontsize=14)
    plt.xlabel("Spectral Index")
    plt.ylabel("Relative Intensity")
    plt.grid(True)
    plt.tight_layout()
    #plt.savefig(f"aligned_profile_{idx+1}_{name.replace('/', '_')}.png", dpi=300)
    plt.show()



    import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# === Load your A matrix from CSV ===

# === Plot ===
import seaborn as sns
import numpy as np

#A_df = pd.read_csv("./data/lab_samples/A_new.csv", index_col=0).astype(np.float32)
# Create mask for zero values
mask = A_df == 0
vmin = 0.0
vmax = 1.0  # Assuming weights are normalized and don't exceed 1
plt.figure(figsize=(12, 6))
ax = sns.heatmap(
    A_df,
    mask=A_df == 0,
    annot=True,
    fmt=".3f",
    cmap="YlGnBu",
    linewidths=1,
    linecolor='gray',
    vmin=0.0,
    vmax=1.0,
    cbar=False,
    annot_kws={"fontsize": 12},
)

# Update tick label fonts
ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=13)
ax.set_yticklabels(ax.get_yticklabels(), fontsize=13)

# Optional: dynamic color for text annotations
for text in ax.texts:
    val = text.get_text()
    try:
        num = float(val)
        text.set_color("white" if num > 0.6 else "black")
    except ValueError:
        pass

plt.tight_layout()
plt.savefig("A_matrix_large_labels_orig.png", dpi=300)
plt.show()
