import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule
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
        self.fc_mean   = nn.Linear(64, latent_dim)
        self.fc_logstd = nn.Linear(64, latent_dim)

    def forward(self, x):
        h = self.net(x)
        mean = self.fc_mean(h)
        std = torch.nn.functional.softplus(self.fc_logstd(h)) + 1e-3
        return mean, std


class MeanFieldSplineSlab(PyroModule):
    def __init__(self, D, d_f, d_x, y_mean, y_std, U, M_init, A, W, mu, sigma2,
                 nu0, sigma0, theta_init, alpha_init, beta_init, prior_logits_z_init, temperature_init, guide_logits_z_init, tau_init):
        super().__init__()
        self.D, self.d_f, self.d_x = D, d_f, d_x
        self.y_mean = y_mean
        self.y_std = y_std
        self.A = A
        self.U = U
        self.M = M_init
        self.mu = mu
        self.W = W
        self.sigma2 = sigma2
        self.nu0 = nu0
        self.sigma0 = sigma0
        self.theta = theta_init
        self.alpha = alpha_init
        self.beta = beta_init
        self.prior_logits_z = prior_logits_z_init
        self.temperature = temperature_init
        self.guide_logits_z = guide_logits_z_init
        self.tau            = tau_init

        self.x_encoder = Encoder(D, d_x)
        self.f_encoder = Encoder(D, d_f)

        pyro.module("x_encoder", self.x_encoder)
        pyro.module("f_encoder", self.f_encoder)

    def model(self, y, g):
        N = y.shape[0]
        M = pyro.param("M", self.M, constraint=constraints.positive)
        V = self.U @ M
        V2 = V**2
        prior_logits_z = pyro.param("prior_logits_z", self.prior_logits_z, constraint=constraints.real)
        nu0      = pyro.param("nu0", self.nu0,         constraint=constraints.real)
        sigma0      = pyro.param("sigma0",       self.sigma0,      constraint=constraints.positive)
        theta       = pyro.param("theta",        self.theta,       constraint=constraints.positive)
        alpha       = pyro.param("alpha",        self.alpha,       constraint=constraints.positive)
        beta       = pyro.param("beta",         self.beta,        constraint=constraints.positive)  
        temperature      = pyro.param("temperature",           self.temperature,         constraint=constraints.positive)

        V2 = V**2
        with pyro.plate("data", N):
            x = pyro.sample("x",
                dist.Normal(torch.zeros(N,self.d_x,device=device),
                            torch.ones (N,self.d_x,device=device)).to_event(1))

            f = pyro.sample("f",
                dist.LogNormal(nu0.expand(N,-1),
                               sigma0.expand(N,-1)).to_event(1))

            z = pyro.sample("z",
                dist.RelaxedBernoulli(temperature, logits=prior_logits_z).to_event(1))

            fs = f * z

            # --- y heteroskedastic likelihood ---
            mean_y = self.mu + x @ self.W.T + fs @ V.T
            y_var  = torch.einsum("ni,di,i->nd", fs**2, V2, beta) + self.sigma2
            pyro.sample("y",
                dist.Normal(mean_y, y_var.sqrt()).to_event(1),
                obs=y)

            # --- g likelihood (scaled by D/m) ---
            #Af = fs @ self.A.T
            Af = fs[:, :-1] @ self.A.T
            gv = theta + alpha * (Af**2)

            m  = self.A.shape[0]
            with pyro.poutine.scale(scale=float(self.D)/m):
                pyro.sample("g",
                    dist.Normal(Af, gv.sqrt()).to_event(1),
                    obs=g)

    def guide(self, y, g):
        N = y.shape[0]
        y_norm = (y - self.y_mean) / self.y_std
        guide_logits_z = pyro.param("guide_logits_z", self.guide_logits_z, constraint=constraints.real)
        tau      = pyro.param("tau",           self.tau,         constraint=constraints.positive)

        with pyro.plate("data", N):
            x_mu, x_sig = self.x_encoder(y_norm)
            pyro.sample("x", dist.Normal(x_mu, x_sig).to_event(1))

            f_mu, f_sig = self.f_encoder(y_norm)
            pyro.sample("f", dist.LogNormal(f_mu, f_sig).to_event(1))

            pyro.sample("z", dist.RelaxedBernoulli(tau, logits=guide_logits_z).to_event(1))
