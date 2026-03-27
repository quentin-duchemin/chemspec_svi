import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from MeanField import Encoder
import pyro

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pyro.clear_param_store()

state = torch.load("./svi_final_labIncluded/params/slabSpike2_200k_1e5.pt", map_location=device)
y_mean = state["y_mean"].to(device)
y_std  = state["y_std"].to(device)

y_df = pd.read_csv("./data/lab_samples/organics_spc_interpolated.csv", index_col=0)
y_np = y_df.values.astype(np.float32)
y_test = torch.tensor(y_np, dtype=torch.float32, device=device)
y_norm = (y_test - y_mean) / y_std

subspecies_names = list(pd.read_csv("./data/lab_samples/A_organics.csv", index_col=0).columns)

D = y_test.shape[1]
d_f = len(subspecies_names)

f_encoder = Encoder(D, d_f).to(device)
f_encoder.load_state_dict(state["f_encoder"])
f_encoder.eval()

logits = state["guide_logits_z"].to(device)
tau = state["tau"].to(device)
V = pyro.param("V", state["V"]).to(device)  # shape [D, d_f]

with torch.no_grad():
    f_mu, f_sigma = f_encoder(y_norm)
    f_star = torch.exp(f_mu + 0.5 * f_sigma**2)  # [N, d_f]
    z_prob = torch.sigmoid(logits / tau)         # [d_f]
    f_sparse = f_star * z_prob                   # [N, d_f]
    y_recon = y_mean + f_sparse @ V.T            # [N, D]

# plot a few reconstructed profiles 
plt.figure(figsize=(12, 6))
for i in range(min(d_f, 8)):
    plt.plot(np.arange(D), V[:, i].cpu().detach().numpy(), label=subspecies_names[i])
plt.xlabel("Wavenumber index")
plt.ylabel("Absorbance / Intensity")
plt.title("Learned Profiles (columns of V)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# original vs reconstructed spectrum for a few samples 
for i in range(3):  # change to more samples if needed
    plt.figure(figsize=(10, 4))
    plt.plot(y_test[i].cpu(), label="Original")
    plt.plot(y_recon[i].cpu(), label="Reconstructed", linestyle='--')
    plt.title(f"Spectrum reconstruction for sample {i}")
    plt.xlabel("Wavenumber index")
    plt.ylabel("Intensity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
