import torch
import torch.nn as nn
import torch.nn.functional as F
import pyro
import pyro.distributions as dist
from pyro.nn import PyroModule
import torch.distributions.constraints as constraints

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Encoder(PyroModule):
    def __init__(self, input_dim, latent_dim, use_sample_type=False):
        super().__init__()
        self.use_sample_type = use_sample_type
        in_dim = input_dim + 1 if use_sample_type else input_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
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

    def forward(self, x, sample_type=None):
        if self.use_sample_type and sample_type is not None:
            x = torch.cat([x, sample_type.unsqueeze(1)], dim=1)
        h = self.net(x)
        return self.fc_mean(h), F.softplus(self.fc_logstd(h)) + 1e-5


class MeanField(PyroModule):
    def __init__(self, D, d_f, d_x, y_mean, y_std,
                 V_init, A_orig, A_lab, subspecies_names,
                 W_orig, mu_orig, sigma2_orig,
                 W_lab,  mu_lab,  sigma2_lab,
                 nu0, sigma0, theta, alpha, beta,
                 learnable_subspecies):
        super().__init__()
        self.D, self.d_f, self.d_x = D, d_f, d_x
        self.y_mean = y_mean
        self.y_std = y_std

        self.A_orig = A_orig
        self.A_lab  = A_lab

        self.mu_orig     = mu_orig
        self.W_orig      = W_orig
        self.sigma2_orig = sigma2_orig
        self.mu_lab      = mu_lab
        self.W_lab       = W_lab
        self.sigma2_lab  = sigma2_lab

        # shared parameters
        self.nu0    = nu0
        self.sigma0 = sigma0
        self.theta  = theta
        self.alpha  = alpha
        self.beta   = beta

        self.subspecies_names = subspecies_names
        self.learnable_mask = torch.tensor(
            [s in learnable_subspecies for s in subspecies_names],
            dtype=torch.bool, device=device
        )
        self.V_init = V_init

        #ortanic mask
        organic_set = {
            "aCOH", "aCH", "COOH", "estCO", "ketCO",
            "COC", "C(O)(O)(C)H", "C(O)(O)(C)C"
        }
        self.non_organic_mask = torch.tensor(
            [s not in organic_set for s in subspecies_names],
            dtype=torch.bool, device=device
        )

        self.x_encoder = Encoder(D, d_x, use_sample_type=True)
        self.f_encoder = Encoder(D, d_f, use_sample_type=True)
        pyro.module("x_encoder", self.x_encoder)
        pyro.module("f_encoder", self.f_encoder)

    def model(self, y, g, sample_type):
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

        V = self.V_init.detach().clone()
        V[:, self.learnable_mask] = V_learnable
        V2 = V ** 2

        N, D = y.shape
        scale_y = 1.0
        scale_g = D / self.A_orig.shape[0]

        #sample mask
        is_lab = sample_type > 0.5  # shape [N]
        is_amb = ~is_lab
        assert V_learnable.shape[1] == self.learnable_mask.sum(), "Mismatch in learnable V columns"

        with pyro.plate("data", N):
            x = pyro.sample("x", dist.Normal(
                torch.zeros(N, self.d_x, device=device),
                torch.ones(N, self.d_x, device=device)
            ).to_event(1))
            
            f = pyro.sample("f", dist.LogNormal(
                nu0.expand(N, -1),
                sigma0.expand(N, -1)
            ).to_event(1))
            
            W_all = torch.stack([self.W_orig, self.W_lab])[is_lab.long()]  # [N, D, d_x]
            
            # x @ W.T
            xW = torch.einsum("nd,ndh->nh", x, W_all.transpose(1, 2))
            
            # mean_y with correct PPCA parameters
            mu_all = torch.where(is_lab.unsqueeze(1), self.mu_lab, self.mu_orig)
            mean_y = mu_all + xW + f @ V.T
            
            # y_var with stabilized sigma2
            sigma2_all = torch.where(is_lab.unsqueeze(1), 
                                   self.sigma2_lab.clamp(min=1e-6), 
                                   self.sigma2_orig.clamp(min=1e-6))
            V2_weighted = V2 * beta  # [D, d_f]
            y_var = torch.einsum("nd,df->nf", f**2, V2_weighted.T) + sigma2_all  # [N, D]
            y_std = torch.sqrt(y_var)
            
            with pyro.poutine.scale(scale=scale_y):
                pyro.sample("y", dist.Normal(mean_y, y_std).to_event(1), obs=y)
        
        # Split data for g likelihoods
        f_lab = f[is_lab]
        f_amb = f[is_amb]
        g_lab = g[is_lab]
        g_amb = g[is_amb]
        
        # LAB samples
        if f_lab.size(0) > 0:
            g_lab_pred = f_lab @ self.A_lab.T
            g_lab_var = theta[:self.A_lab.shape[0]] + alpha[:self.A_lab.shape[0]] * (g_lab_pred ** 2)
            g_lab_std = torch.sqrt(g_lab_var)
            
            with pyro.plate("lab_data", g_lab.shape[0]):
                with pyro.poutine.scale(scale=scale_g):
                    pyro.sample("g_lab", dist.Normal(g_lab_pred, g_lab_std).to_event(1), obs=g_lab)
            
            # L1 penalty for non-organic subspecies
            f_nonorg = f_lab[:, self.non_organic_mask]
            l1_penalty = torch.abs(f_nonorg).sum()
            pyro.factor("L1_f_nonorganic", -1e-3 * l1_penalty)
        
        # AMBIENT samples
        if f_amb.size(0) > 0:
            g_amb_pred = f_amb @ self.A_orig.T
            g_amb_var = theta[:self.A_orig.shape[0]] + alpha[:self.A_orig.shape[0]] * (g_amb_pred ** 2)
            g_amb_std = torch.sqrt(g_amb_var)
            
            with pyro.plate("ambient_data", g_amb.shape[0]):
                with pyro.poutine.scale(scale=scale_g):
                    pyro.sample("g_ambient", dist.Normal(g_amb_pred, g_amb_std).to_event(1), obs=g_amb)

    def guide(self, y, g, sample_type):
        y_norm = (y - self.y_mean) / self.y_std
        x_mu, x_sigma = self.x_encoder(y_norm, sample_type)
        f_mu, f_sigma = self.f_encoder(y_norm, sample_type)

        f_mu = f_mu.clamp(min=-10.0, max=10.0)
        f_sigma = f_sigma.clamp(min=1e-4, max=5.0)

        with pyro.plate("data", y.size(0)):
            pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))
            pyro.sample("f", dist.LogNormal(f_mu, f_sigma).to_event(1))