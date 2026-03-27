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

class Encoder(PyroModule):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.LayerNorm(64),
            nn.Linear(64, 32),
            nn.GELU(),
        )
        self.fc_mean = nn.Linear(32, latent_dim)
        self.fc_logstd = nn.Linear(32, latent_dim)

    def forward(self, x):
        h = self.net(x)
        mean = self.fc_mean(h)
        std = F.softplus(self.fc_logstd(h)) + 1e-3  # prevent near-zero std
        return mean, std

class MeanFieldReal(PyroModule):
    def __init__(self, cluster_map, D, d_f, d_x, V_init, A, W_dict, mu, sigma2_dict, nu0, sigma0, theta_init, alpha_init, beta_init):
        super().__init__()
        self.D, self.d_f, self.d_x = D, d_f, d_x
        self.cluster_map = cluster_map  # list of cluster IDs for each sample
        self.A = A
        self.V = V_init
        self.mu = mu
        self.W_dict = W_dict
        self.sigma2_dict = sigma2_dict
        self.nu0 = nu0
        self.sigma0 = sigma0
        self.theta = theta_init
        self.alpha = alpha_init
        self.beta = beta_init
        self.x_encoder = Encoder(D, d_x)
        self.f_encoder = Encoder(D, d_f)
        pyro.module("x_encoder", self.x_encoder)
        pyro.module("f_encoder", self.f_encoder)

    def get_W_sigma2_for_batch(self, cluster_ids):
        W_list = [self.W_dict[c] for c in cluster_ids]
        sigma2_list = [self.sigma2_dict[c] for c in cluster_ids]
        W_batch = torch.stack(W_list)        # [N, D, d_x]
        sigma2_batch = torch.tensor(sigma2_list).unsqueeze(1)  # [N, 1]
        return W_batch, sigma2_batch

    def model(self, y, g):
        V = pyro.param("V", self.V, constraint=constraints.positive)
        A = self.A
        N = y.shape[0]
        W_batch, sigma2_batch = self.get_W_sigma2_for_batch(self.cluster_map)
        
        with pyro.plate("data", N):
            x = pyro.sample("x", dist.Normal(torch.zeros(N, self.d_x), torch.ones(N, self.d_x)).to_event(1))
            f = pyro.sample("f", dist.LogNormal(self.nu0.expand(N, -1), self.sigma0.expand(N, -1)).to_event(1))

            # x @ W_k^T: [N, d_x] x [N, d_x, D] -> [N, D]
            recon_x = torch.bmm(W_batch.transpose(1, 2), x.unsqueeze(2)).squeeze(2)
            mean_y = self.mu + recon_x + f @ V.T

            y_variance = torch.einsum("ni,di,i->nd", f**2, V**2, self.beta) + sigma2_batch
            y_std = y_variance.sqrt()
            Af = f @ A.T
            g_variance = self.theta + self.alpha * (Af**2)

            pyro.sample("y", dist.Normal(mean_y, y_std).to_event(1), obs=y)
            pyro.sample("g", dist.Normal(Af, g_variance.sqrt()).to_event(1), obs=g)

    def guide(self, y, g):
        x_mu, x_sigma = self.x_encoder(y)
        f_mu, f_sigma = self.f_encoder(y)

        with pyro.plate("data", y.size(0)):
            pyro.sample("x", dist.Normal(x_mu, x_sigma).to_event(1))
            pyro.sample("f", dist.LogNormal(f_mu, f_sigma).to_event(1))
