import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule
import torch.distributions.constraints as constraints


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

learnable_subspecies = ["ammnit",
    "aCOH", "aCH", "COOH", "estCO", "ketCO",
    "COC", "C(O)(O)(C)H", "C(O)(O)(C)C"
]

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
        self.fc_mean   = nn.Linear(64, latent_dim)
        self.fc_logstd = nn.Linear(64, latent_dim)

    def forward(self, x):
        h = self.net(x)
        mean = self.fc_mean(h)
        std = F.softplus(self.fc_logstd(h)) + 1e-5
        return mean, std

class MeanField(PyroModule):
    def __init__(self, D, d_f, d_x, y_mean, y_std,
                 V_init, A, subspecies_names, W, mu, sigma2,
                 nu0, sigma0, theta_init, alpha_init, beta_init,
                 learnable_subspecies):
        super().__init__()
        self.D, self.d_f, self.d_x = D, d_f, d_x
        self.y_mean = y_mean
        self.y_std = y_std
        self.A = A
        self.mu = mu
        self.W = W
        self.sigma2 = sigma2
        self.nu0 = nu0
        self.sigma0 = sigma0
        self.theta = theta_init
        self.alpha = alpha_init
        self.beta = beta_init

        self.subspecies_names = subspecies_names

        self.x_encoder = Encoder(D, d_x)
        self.f_encoder = Encoder(D, d_f)
        pyro.module("x_encoder", self.x_encoder)
        pyro.module("f_encoder", self.f_encoder)

        self.subspecies_names = subspecies_names
        self.learnable_subspecies = learnable_subspecies
        self.learnable_mask = torch.tensor(
            [s in learnable_subspecies for s in subspecies_names],
            dtype=torch.bool, device=device
        )
        self.V_init = V_init  # original full V


    def model(self, y, g):
        theta  = pyro.param("theta",  self.theta,  constraint=constraints.positive)
        alpha  = pyro.param("alpha",  self.alpha,  constraint=constraints.positive)
        nu0    = pyro.param("nu0",    self.nu0,    constraint=constraints.real)
        sigma0 = pyro.param("sigma0", self.sigma0, constraint=constraints.positive)
        beta   = pyro.param("beta",   self.beta,   constraint=constraints.interval(0.0, 0.01))
        V_learnable = pyro.param(
            "V_learnable",
            self.V_init[:, self.learnable_mask].clone(),
            constraint=constraints.positive
        )
        
        # reconstruct full V for decoder and ensure fixed parts arent learned
        V = self.V_init.detach().clone() 
        V[:, self.learnable_mask] = V_learnable
        N, D = y.shape
        m, d_f = self.A.shape
        V2 = V ** 2

        scale_y = 1.0
        scale_g = D / m

        with pyro.plate("data", N):
            x = pyro.sample("x", dist.Normal(torch.zeros(N, self.d_x, device=device), torch.ones(N, self.d_x, device=device)).to_event(1))
            f = pyro.sample("f", dist.LogNormal(nu0.expand(N, -1), sigma0.expand(N, -1)).to_event(1))

            mean_y = self.mu + x @ self.W.T + f @ V.T
            y_var = torch.einsum("ni,di,i->nd", f**2, V2, beta) + self.sigma2
            y_std = torch.sqrt(y_var)
            with pyro.poutine.scale(scale=scale_y):
                pyro.sample("y", dist.Normal(mean_y, y_std).to_event(1), obs=y)

            g_mean = f @ self.A.T
            g_var = theta + alpha * (g_mean ** 2)
            g_std = torch.sqrt(g_var)
            with pyro.poutine.scale(scale=scale_g):
                pyro.sample("g", dist.Normal(g_mean, g_std).to_event(1), obs=g)

    def guide(self, y, g):
        y_norm = (y - self.y_mean) / self.y_std
        x_mu, x_sigma = self.x_encoder(y_norm)
        f_mu, f_sigma = self.f_encoder(y_norm)

        f_mu = f_mu.clamp(min=-10.0, max=10.0)
        f_sigma = f_sigma.clamp(min=1e-4, max=5.0)

        with pyro.plate("data", y.size(0)):
            pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))
            pyro.sample("f", dist.LogNormal(f_mu, f_sigma).to_event(1))
