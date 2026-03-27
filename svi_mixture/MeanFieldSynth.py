
import torch
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions.constraints as constraints
from pyro.nn import PyroParam

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Encoder(PyroModule):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
        )
        self.fc_mean = nn.Linear(64, latent_dim)
        self.fc_logstd = nn.Linear(64, latent_dim)

    def forward(self, x):
        h = self.net(x)
        mean = self.fc_mean(h)
        std = F.softplus(self.fc_logstd(h)) + 1e-5
        return mean, std

class MeanField(PyroModule):
    def __init__(self, D, d_f, d_x, y_mean, y_std, V_init, A, W, mu, sigma2, nu0, sigma0, theta_init, alpha_init, beta_init):
        super().__init__()
        self.D, self.d_f, self.d_x = D, d_f, d_x
        self.y_mean = y_mean
        self.y_std = y_std
        self.A = A
        self.V = V_init
        self.mu = mu
        self.W = W
        self.sigma2 = sigma2
        self.nu0 = nu0
        self.sigma0 = sigma0

        self.theta = theta_init
        self.alpha = alpha_init
        self.beta = beta_init

        self.x_encoder = Encoder(D, d_x)
        self.f_encoder = Encoder(D, d_f)
        pyro.module("x_encoder", self.x_encoder)
        pyro.module("f_encoder", self.f_encoder)

    def get_f_prior(self, N, is_clean=None, f_clean=None):
        nu0 = pyro.param("nu0", self.nu0)
        sigma0 = pyro.param("sigma0", self.sigma0, constraint=constraints.positive)

        if is_clean is not None and f_clean is not None:
            tight_std = 1e-5  # Very confident prior around f_clean
            f_loc = torch.where(is_clean.unsqueeze(1), f_clean, nu0.expand(N, -1))
            f_scale = torch.where(is_clean.unsqueeze(1),
                                  torch.full_like(f_clean, tight_std),
                                  sigma0.expand(N, -1))
        else:
            f_loc = nu0.expand(N, -1)
            f_scale = sigma0.expand(N, -1)

        return dist.LogNormal(f_loc, f_scale).to_event(1)

    
    def model(self, y, g, is_clean=None, f_clean=None):
        theta = pyro.param("theta", self.theta, constraint=constraints.positive)
        alpha = pyro.param("alpha", self.alpha, constraint=constraints.positive)
        beta = pyro.param("beta", self.beta, constraint=constraints.interval(0.0, 0.01))
        V = pyro.param("V", self.V, constraint=constraints.positive)
        V2_beta = (V ** 2) * beta

        N, D = y.shape
        m, d_f = self.A.shape

        scale_y_base = 1.0
        scale_g_base = D / m

        with pyro.plate("data", N):
            x = pyro.sample("x", dist.Normal(torch.zeros(N, self.d_x, device=device),
                                             torch.ones(N, self.d_x, device=device)).to_event(1))

            f = pyro.sample("f", self.get_f_prior(N, is_clean, f_clean))  # shape: [N, d_f]

            mean_y = self.mu + x @ self.W.T + f @ V.T
            y_var = (f ** 2) @ V2_beta.T + self.sigma2
            y_std = torch.sqrt(y_var)

            g_mean = f @ self.A.T
            g_var = theta + alpha * (g_mean ** 2)
            g_std = torch.sqrt(g_var)

            # Per-sample weights 
            if is_clean is not None:
                scale_y_vec = torch.where(is_clean, torch.tensor(50.0, device=device), torch.tensor(scale_y_base))
                scale_g_vec = torch.where(is_clean, torch.tensor(50.0 * scale_g_base, device=device), torch.tensor(scale_g_base))
            else:
                scale_y_vec = torch.full((N,), scale_y_base, device=device)
                scale_g_vec = torch.full((N,), scale_g_base, device=device)

            # Apply per-sample scaling
            with pyro.poutine.scale(scale=scale_y_vec):
                pyro.sample("y", dist.Normal(mean_y, y_std).to_event(1), obs=y)

            with pyro.poutine.scale(scale=scale_g_vec):
                pyro.sample("g", dist.Normal(g_mean, g_std).to_event(1), obs=g)


    def guide(self, y, g, is_clean=None, f_clean=None):
        y_norm = (y - self.y_mean) / self.y_std
        x_mu, x_sigma = self.x_encoder(y_norm)
        f_mu, f_sigma = self.f_encoder(y_norm)

        if is_clean is not None and f_clean is not None:
            f_mu[is_clean] = f_clean[is_clean].log()
            f_sigma[is_clean] = 1e-5

        f_mu = f_mu.clamp(min=-10.0, max=10.0)
        f_sigma = f_sigma.clamp(min=1e-4, max=5.0)

        with pyro.plate("data", y.size(0)):
            pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))
            pyro.sample("f", dist.LogNormal(f_mu, f_sigma).to_event(1))