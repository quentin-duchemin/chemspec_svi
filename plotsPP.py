import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.stats import lognorm

# Target multimodal distribution: mixture of two lognormals
def true_posterior(x):
    return 0.5 * lognorm.pdf(x, s=0.3, scale=np.exp(1.5)) + 0.5 * lognorm.pdf(x, s=0.3, scale=np.exp(3.5))

# Variational posterior: single lognormal we try to optimize
def variational_posterior(x, mu, sigma):
    return lognorm.pdf(x, s=sigma, scale=np.exp(mu))

# Approximate KL divergence (illustrative only)
def compute_kl(true_p, variational_p, dx):
    return np.sum(true_p * (np.log(true_p + 1e-10) - np.log(variational_p + 1e-10))) * dx

# Plot domain
x = np.linspace(0.01, 10, 500)
true_p = true_posterior(x)
dx = x[1] - x[0]

# Animation parameters
mus = np.linspace(1.0, 3.5, 60)
sigmas = np.linspace(0.3, 1.0, 60)

fig, ax = plt.subplots(figsize=(8, 5))
line_true, = ax.plot(x, true_p, label='True Posterior (Mixture)', linewidth=2)
line_var, = ax.plot([], [], label='Variational Posterior (LogNormal)', linestyle='--')
text_kl = ax.text(0.05, 0.95, '', transform=ax.transAxes, verticalalignment='top')
ax.set_ylim(0, np.max(true_p) * 1.3)
ax.set_xlim(0, 10)
ax.set_xlabel('$f^*$')
ax.set_ylabel('Density')
ax.legend()

def update(frame):
    mu = mus[frame]
    sigma = sigmas[frame]
    var_p = variational_posterior(x, mu, sigma)
    kl = compute_kl(true_p, var_p, dx)
    line_var.set_data(x, var_p)
    text_kl.set_text(f"$\\mathrm{{KL}}$: {kl:.3f}\n$\\mu$={mu:.2f}, $\\sigma$={sigma:.2f}")
    return line_var, text_kl

ani = animation.FuncAnimation(fig, update, frames=len(mus), blit=False)
from matplotlib.animation import FFMpegWriter
writer = FFMpegWriter(fps=10, metadata=dict(artist='Me'), bitrate=1800)
ani.save("svi_base_fit_elbo_kl.mp4", writer=writer)

print("Animation saved as 'svi_base_fit_elbo_kl.mp4'")
