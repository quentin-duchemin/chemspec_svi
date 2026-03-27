from matplotlib import pyplot as plt
import torch
import pyro
import pyro.distributions as dist
from pyro.infer import SVI, Trace_ELBO
from pyro.optim import Adam
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import lognorm
from MeanFieldSplineSlab import MeanFieldSplineSlab, Encoder
from torch.distributions import constraints
from sklearn.model_selection import train_test_split
from scipy.interpolate import BSpline

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

num_steps    = 70_000
log_interval = 2000
lr           = 1e-4
save_path    = "./svi_spikeSlab/params/phase1_70k_1e4_tau1.pt"
Path(save_path).parent.mkdir(exist_ok=True, parents=True)


ppca   = np.load("./ppca/saved_parameters/ppca_parameters.npz")
mu     = torch.tensor(ppca["mu"], dtype=torch.float32, device=device)     # [D]
W      = torch.tensor(ppca["W"], dtype=torch.float32, device=device)      # [D, d_x]
sigma2 = torch.tensor(ppca["var_hat"].item(), dtype=torch.float32, device=device)
d_x    = W.shape[1]


chemical_names = ["Al","Ca","EC","OC","Fe","NO3","Si","SO4","Ti"]
#y_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_y_train.npy").astype(np.float32)
#g_np = np.load("./data/synthetic_data_A_sparse_3/synthetic_g_train.npy").astype(np.float32)
y_df = pd.read_csv("./data/larger_dataset_2/improve_filters.csv", index_col=0)
g_df = pd.read_csv("./data/larger_dataset_2/improve_mg.csv", index_col=0)
g_np = g_df.values.astype(np.float32)
y_np = y_df.values.astype(np.float32)

y    = torch.tensor(y_np, dtype=torch.float32, device=device)  # [N, D]
g    = torch.tensor(g_np, dtype=torch.float32, device=device)  # [N, m]
N, D = y.shape
m    = g.shape[1]

y_train_np, y_val_np, g_train_np, g_val_np = train_test_split(
    y_np, g_np, test_size=0.1, random_state=42
)
y_train = torch.tensor(y_train_np, dtype=torch.float32, device=device)
g_train = torch.tensor(g_train_np, dtype=torch.float32, device=device)
y_val   = torch.tensor(y_val_np, dtype=torch.float32, device=device)
g_val   = torch.tensor(g_val_np, dtype=torch.float32, device=device)

y_mean = y_train.mean(dim=0, keepdim=True)
y_std  = y_train.std(dim=0, keepdim=True).clamp(min=1e-6)


A_df = pd.read_csv("./data/A.csv", index_col=0).astype(np.float32)
common = [c for c in chemical_names if c in A_df.index]
A = torch.tensor(A_df.loc[common].values, dtype=torch.float32, device=device)  # [m, d_f]
d_f = A.shape[1]


def generate_bspline_basis(wavelengths, num_knots=250, degree=3):
    wl_min, wl_max = wavelengths[0], wavelengths[-1]
    interior = np.linspace(wl_min, wl_max, num_knots)
    #if random:: 
    #n_dense = int(num_knots * 0.5)
    #n_sparse = num_knots - n_dense
    #
    #split_point = wl_min + 0.33 * (wl_max - wl_min)
    #dense_knots = np.random.uniform(wl_min, split_point, n_dense)
    #sparse_knots = np.random.uniform(split_point, wl_max, n_sparse)
    #interior = np.concatenate([dense_knots, sparse_knots])
    #knots = np.concatenate([
    #    np.repeat(wavelengths[0], degree),
    #    interior,
    #    np.repeat(wavelengths[-1], degree)
    #])
    knots = np.concatenate([
        np.repeat(wl_min, degree),
        interior,
        np.repeat(wl_max, degree)
    ])
    L = len(knots) - degree - 1
    U = np.zeros((len(wavelengths), L), dtype=np.float32)
    for i in range(L):
        coeffs = np.zeros(L); coeffs[i] = 1.0
        U[:, i] = BSpline(knots, coeffs, degree)(wavelengths)
    return U, knots
#V_df = pd.read_csv("./data/V_aligned.csv", index_col=0).astype(np.float32)
#V    = torch.tensor(V_df.values, dtype=torch.float32, device=device)  # [D, d_f]
wavelengths = y_df.columns.astype(float).values

U_np, _ = generate_bspline_basis(wavelengths, num_knots=250)

U = torch.tensor(U_np, dtype=torch.float32, device=device)  # [D, L]
# normalize each basis function to unit L2 norm (so M scales are comparable)
U = U / U.norm(p=2, dim=0, keepdim=True)

D, L = U.shape
M = torch.full((L, d_f), 1e-5, dtype=torch.float32, device=device)

A_pinv = torch.linalg.pinv(A)  # Shape: [16 × 9]
f_est = g @ A_pinv.T  # Shape: [N × 16]
nu_list, sigma_list = [], []
f_est_np = f_est.cpu().numpy()
for i in range(d_f):
    data = f_est_np[:, i]
    data = data[np.isfinite(data) & (data > 0)]
    if len(data) < 10:
        nu, sigma = 0.0, 1.0
    else:
        s, _, scale = lognorm.fit(data, floc=0)
        nu, sigma = np.log(scale), s
    nu_list.append(nu)
    sigma_list.append(sigma)

nu0 = torch.tensor(nu_list, dtype=torch.float32, device=device)
sigma0 = torch.tensor(sigma_list, dtype=torch.float32,device=device)

#nu0    = torch.zeros(d_f, dtype=torch.float32, device=device)
#sigma0 = torch.ones(d_f,  dtype=torch.float32, device=device)
#theta  = torch.full((m,), 0.0033435798, dtype=torch.float32, device=device)
alpha  = torch.full((m,), 1e-5  ,    dtype=torch.float32, device=device)
theta = torch.full((m,), 1e-5, dtype=torch.float32, device=device)
beta   = torch.full((d_f,), 1e-5,        dtype=torch.float32, device=device)
# initialize prior/guide logits for z
prior_logits_z = torch.full((d_f,), -2, dtype=torch.float32, device=device)
guide_logits_z = torch.full((d_f,), -2, dtype=torch.float32, device=device)
tau     = torch.tensor(1, device=device)
temperature     = torch.tensor(1, device=device)

vae = MeanFieldSplineSlab(D, d_f, d_x,y_mean, y_std,
                   U, M, A, W, mu, sigma2,
                   nu0, sigma0, theta, alpha, beta, prior_logits_z, temperature, guide_logits_z, tau).to(device)



def model_phase1(y, g):
    N = y.shape[0]
    temperature = pyro.param("temperature", vae.tau,
                     constraint=constraints.positive)
    # a fixed, *prior* log-odds; you could initialize to something sparse, e.g. -2.0
    prior_logits_z = pyro.param("prior_logits_z",
                                vae.prior_logits_z)
    with pyro.plate("data", N):
        # f always drawn from the fixed log-normal prior
        f = pyro.sample("f",
            dist.LogNormal(nu0.expand(N, -1),
                           sigma0.expand(N, -1)).to_event(1))
        # z from the *prior*
        z = pyro.sample("z",
            dist.RelaxedBernoulli(temperature, logits=prior_logits_z)
            .to_event(1))
        f_sparse = f * z
        Af = f_sparse @ A.T
        g_var = theta + alpha * (Af**2)
        pyro.sample("g", dist.Normal(Af, g_var.sqrt()).to_event(1),
                    obs=g)

def guide_phase1(y, g):
    N = y.shape[0]
    # these are the *posterior* log-odds, to be learned
    guide_logits_z = pyro.param("guide_logits_z",
                                vae.guide_logits_z,
                                constraint=constraints.real)
    tau = pyro.param("tau", vae.tau,
                     constraint=constraints.positive)
    with pyro.plate("data", N):
        # variational z
        pyro.sample("z",
            dist.RelaxedBernoulli(tau, logits=guide_logits_z)
            .to_event(1))
        # variational f
        f_mu, f_sigma = vae.f_encoder((y - y_mean)/y_std)
        pyro.sample("f", dist.LogNormal(f_mu, f_sigma).to_event(1))




#nu0_hist   = []
#alpha_hist = []
#theta_hist = []
#steps      = []

optimizer = Adam({"lr": lr})
svi       = SVI(model_phase1, guide_phase1, optimizer, loss=Trace_ELBO())

print("Training Phase 1 …")
for step in range(num_steps):
    loss = svi.step(y_train, g_train)

    if step % log_interval == 0:
        # pull current param values
        #nu0   = pyro.param("nu0").detach().cpu().numpy()    # shape [d_f]
        #alpha = pyro.param("alpha").detach().cpu().numpy()  # shape [m]
        #theta = pyro.param("theta").detach().cpu().numpy()  # shape [m]
#
        #steps.append(step)
        #nu0_hist.append(nu0)
        #alpha_hist.append(alpha)
        #theta_hist.append(theta)

        with torch.no_grad():
            f_mu_val, f_sigma_val = vae.f_encoder((y_val - y_mean)/y_std)
            f_val = torch.exp(f_mu_val + 0.5*f_sigma_val**2)
            val_mse = ((f_val @ A.T - g_val)**2).mean().item()
        print(f"[{step:6d}] loss={loss/(N*m):.4f}, val MSE={val_mse:.4e}")


#nu0_hist   = np.stack(nu0_hist)    # shape [n_logs, d_f]
#alpha_hist = np.stack(alpha_hist)  # shape [n_logs, m]
#theta_hist = np.stack(theta_hist)  # shape [n_logs, m]
#steps      = np.array(steps)
torch.save({
    "f_encoder":      vae.f_encoder.state_dict(),
    "x_encoder":      vae.x_encoder.state_dict(),
    "prior_logits_z": pyro.param("prior_logits_z").cpu(),
    "temperature": pyro.param("temperature").cpu(),
    "guide_logits_z": pyro.param("guide_logits_z").cpu(),
    "tau":            pyro.param("tau").cpu(),
    "U": U.cpu(),
    "nu0":            nu0.cpu(),
    "sigma0":         sigma0.cpu(),
    "theta":          theta.cpu(),
    "alpha":          alpha.cpu(),
    "beta":           beta.cpu(),
    "y_mean":         y_mean.cpu(),
    "y_std":          y_std.cpu()
}, save_path)

