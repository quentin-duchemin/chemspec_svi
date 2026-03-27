import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist
import torch.nn.functional as F
import torch.distributions.constraints as constraints
from pyro.nn import PyroModule, PyroParam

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
            nn.GELU()
        )
        self.fc_mean = nn.Linear(64, latent_dim)
        self.fc_logstd = nn.Linear(64, latent_dim)

    def forward(self, x):
        h = self.net(x)
        mean = self.fc_mean(h)
        std = F.softplus(self.fc_logstd(h)) + 1e-5
        return mean, std

class MixtureEncoder(PyroModule):
    def __init__(self, input_dim, latent_dim, n_components):
        super().__init__()
        self.latent_dim = latent_dim
        self.n_components = n_components

        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU()
        )

        self.fc_logits = nn.Linear(64, n_components)
        self.fc_means = nn.Linear(64, latent_dim * n_components)
        self.fc_logstds = nn.Linear(64, latent_dim * n_components)

    def forward(self, x):
        h = self.net(x)
        logits = self.fc_logits(h)
        means = self.fc_means(h).view(-1, self.latent_dim, self.n_components)
        logstds = self.fc_logstds(h).view(-1, self.latent_dim, self.n_components)
        stds = F.softplus(logstds).clamp(min=1e-4, max=5.0)
        return logits, means, stds

class MeanFieldMixture(PyroModule):
    def __init__(self, D, d_f, d_x, y_mean, y_std, V_init, A, W, mu, sigma2,
                 nu0_list, sigma0_list, theta_init, alpha_init, beta_init,
                 n_components, pi_logits):
        super().__init__()
        self.D, self.d_f, self.d_x, self.K = D, d_f, d_x, n_components
        self.y_mean = y_mean
        self.y_std = y_std
        self.A = A
        self.V = V_init
        self.mu = mu
        self.W = W
        self.sigma2 = sigma2

        self.theta = theta_init
        self.alpha = alpha_init
        self.beta = beta_init


        self.pi_logits = pi_logits
        self.nu0 = nu0_list 
        self.sigma0 = sigma0_list

        self.x_encoder = Encoder(D, d_x)
        self.f_encoder = MixtureEncoder(D, d_f, n_components)

        pyro.module("x_encoder", self.x_encoder)
        pyro.module("f_encoder", self.f_encoder)

    def model(self, y, g):
        theta = pyro.param("theta", self.theta, constraint=constraints.positive)
        alpha = pyro.param("alpha", self.alpha, constraint=constraints.positive)
        beta = pyro.param("beta", self.beta, constraint=constraints.interval(0.0, 0.01))
        V = pyro.param("V", self.V, constraint=constraints.positive)
        nu0 = pyro.param("nu0", self.nu0.to(y.device), constraint=constraints.real)
        sigma0 = pyro.param("sigma0", self.sigma0.to(y.device), constraint=constraints.positive)

        pi_logits = pyro.param("pi_logits", self.pi_logits.to(y.device))

        N, D = y.shape
        m = self.A.shape[0]
        V2 = V ** 2

        pi = torch.softmax(pi_logits, dim=0)  # [K]

        with pyro.plate("data", N):
            x = pyro.sample("x", dist.Normal(torch.zeros(N, self.d_x, device=device),
                                             torch.ones(N, self.d_x, device=device)).to_event(1))

            k = pyro.sample("k", dist.Categorical(pi).expand([N]))  # [N]
            k = k.to(torch.long)  # make sure dtype is valid
            nu_k = nu0[k]        # [N, d_f]
            sigma_k = sigma0[k]  # [N, d_f]
            f = pyro.sample("f", dist.LogNormal(nu_k, sigma_k).to_event(1))


            mean_y = self.mu + x @ self.W.T + f @ V.T
            y_var = torch.einsum("ni,di,i->nd", f**2, V2, beta) + self.sigma2 + 1e-8
            y_std = torch.sqrt(y_var)
            pyro.sample("y", dist.Normal(mean_y, y_std).to_event(1), obs=y)

            g_mean = f @ self.A.T
            g_var = theta + alpha * (g_mean ** 2)
            g_std = torch.sqrt(g_var)
            pyro.sample("g", dist.Normal(g_mean, g_std).to_event(1), obs=g)

    def guide(self, y, g):
        y_norm = (y - self.y_mean) / self.y_std
        x_mu, x_sigma = self.x_encoder(y_norm)
        logits, f_mu, f_sigma = self.f_encoder(y_norm)

        with pyro.plate("data", y.size(0)):
            pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))
            q_k = pyro.sample("k", dist.Categorical(logits=logits))  # [N]

            #f_mu_k = torch.gather(f_mu, 2, q_k.unsqueeze(-1).expand(-1, self.d_f)).squeeze(-1)
            idx = q_k.unsqueeze(-1).unsqueeze(-1).expand(-1, self.d_f, 1)  # [N, d_f, 1]
            #f_mu_k = torch.gather(f_mu, 2, idx).squeeze(-1)                # [N, d_f]
            f_mu_k = f_mu[torch.arange(y.size(0)), :, q_k]  # [N, d_f]
            f_sigma_k = torch.gather(f_sigma, 2, idx).squeeze(-1)          # [N, d_f]

            #f_sigma_k = torch.gather(f_sigma, 2, q_k.unsqueeze(-1).expand(-1, self.d_f)).squeeze(-1)

            pyro.sample("f", dist.LogNormal(f_mu_k, f_sigma_k).to_event(1))
