
import torch
import torch.nn as nn
import pyro
import pyro.distributions as dist
import pandas as pd
import numpy as np
from pyro.nn import PyroModule
import torch.distributions.constraints as constraints
from pyro.nn import PyroParam

import torch.nn.functional as F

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
        std = torch.nn.functional.softplus(self.fc_logstd(h)) + 1e-5  # prevent near-zero std
        return mean, std
    

    #def forward(self, x):
    #    
    #    #x: [batch_size, input_dim]
    #    #returns: (mean, std) each of shape [batch_size, latent_dim]
    #    x = x.unsqueeze(1)                       # → [B,1,D]
    #    x = F.gelu(self.bn1(self.conv1(x)))      # → [B,8,D/2]
    #    x = F.gelu(self.bn2(self.conv2(x)))      # → [B,16,D/4]
    #    x = F.gelu(self.bn3(self.conv3(x)))      # → [B,32,D/8]
    #    x = x.flatten(1)                         # → [B, 32*(D/8)]
    #    h = F.gelu(self.fc(x))                   # → [B,64]
    #    mean   = self.fc_mean(h)                 # → [B,latent_dim]
    #    std    = F.softplus(self.fc_logstd(h))+1e-5
    #    return mean, std
class MeanField(PyroModule):
    def __init__(self, D, d_f, d_x, y_mean, y_std, V_init, A, W, mu, sigma2, nu0, sigma0, theta_init, alpha_init, beta_init):
        super().__init__()
        self.D, self.d_f, self.d_x = D, d_f, d_x
        self.y_mean = y_mean
        self.y_std = y_std
        self.A = A
        self.V = V_init  # torch.Tensor, not a PyroParam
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

    
    ##g_weight = Ny / Ng  = (N × D) / (N × m) = D / m
    # Ny = N x D, not 2 x N x D, eventhough we sample x and f* seperatly to reconstruct y, because only one pyro.sample(...) statement actually contributes 
    # a log-probability term to the ELBO for y  -> N x D observed values
    def model(self, y, g):
        theta  = pyro.param("theta",  self.theta,  constraint=constraints.positive)
        alpha  = pyro.param("alpha",  self.alpha,  constraint=constraints.positive)

        nu0    = pyro.param("nu0",    self.nu0,    constraint=constraints.real)
        sigma0 = pyro.param("sigma0", self.sigma0, constraint=constraints.positive)
        N, D = y.shape
        m, d_f = self.A.shape
        V = pyro.param("V", self.V, constraint=constraints.positive)
        V2 = V ** 2  
        beta = pyro.param("beta", self.beta, constraint=constraints.interval(0.0, 0.01))

        scale_y = 1.0 #/ (N * D)
        scale_g = D/m #1.0 / (N * m)

        with pyro.plate("data", N):
            x = pyro.sample("x", dist.Normal(torch.zeros(N, self.d_x, device=device), torch.ones(N, self.d_x, device=device)).to_event(1))
            f = pyro.sample("f", dist.LogNormal(nu0.expand(N, -1), sigma0.expand(N, -1)).to_event(1))

            # --- Y likelihood ---
            mean_y = self.mu + x @ self.W.T + f @ V.T
            y_var = torch.einsum("ni,di,i->nd", f**2, V2, beta) + self.sigma2
            y_std = torch.sqrt(y_var)
            with pyro.poutine.scale(scale=scale_y):
                pyro.sample("y", dist.Normal(mean_y, y_std).to_event(1), obs=y)

            # --- G likelihood ---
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