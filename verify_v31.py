import numpy as np
import matplotlib.pyplot as plt
from scipy.special import airy as sp_airy, gamma as G

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
a1 = 2.338107410459767
Ai_p_a1 = abs(sp_airy(-a1)[1])
c_small = 2.0 * G(0.75) / (np.pi**1.5)  # 0.44014


def eval_N_exact(mu):
    """Cancellation-free exact evaluation: N = 2*exp(-mu^3/3 - a1*mu) * int_{s>0, Ai(-a1-s)<0} e^{-mu*s}|Ai| ds."""
    s_max = 18.0 / mu if mu >= 0.3 else 32.0 / mu
    s_max = min(s_max, 2500.0)
    n_pts = 120000 if mu < 0.2 else 40000
    s = np.linspace(0.0, s_max, n_pts)
    ai = sp_airy(-a1 - s)[0]
    integrand = np.where(ai < 0.0, -ai * np.exp(-mu * s), 0.0)
    return 2.0 * np.exp(-(mu**3) / 3.0 - a1 * mu) * trapz(integrand, s)


mu_grid = np.geomspace(0.01, 4.0, 30)
N_vals = np.array([eval_N_exact(mu) for mu in mu_grid])

# Fit exact additive offset C0 from the small-mu tail (mu <= 0.03)
mask_fit = mu_grid <= 0.03
c_off_fit = float(np.mean(c_small * mu_grid[mask_fit] ** (-0.75) - N_vals[mask_fit]))

lg_lead = 2.0 * Ai_p_a1 * mu_grid ** (-2.0) * np.exp(-(mu_grid**3) / 3.0 - a1 * mu_grid)
lg_corr = lg_lead * (1.0 - a1 / mu_grid**2 - 2.0 / mu_grid**3 + a1**2 / mu_grid**4)

print(f"c_small = {c_small:.5f}, fitted c_off = {c_off_fit:.4f}, 2*Ai'(-a1) = {2*Ai_p_a1:.5f}")
for mu, Nv, l0, lc_ in zip(mu_grid[::5], N_vals[::5], lg_lead[::5], lg_corr[::5]):
    print(f"mu={mu:5.3f} | N={Nv:10.3e} | 2term={c_small*mu**-0.75 - c_off_fit:7.3f} | "
          f"N/lg_lead={Nv/l0 if l0>1e-30 else np.nan:6.3f} | N/lg_corr={Nv/lc_ if lc_>1e-30 else np.nan:6.3f}")
# Print mu = 4.0 specifically too
print(f"mu={mu_grid[-1]:5.3f} | N={N_vals[-1]:10.3e} | N/lg_lead={N_vals[-1]/lg_lead[-1]:6.3f} | N/lg_corr={N_vals[-1]/lg_corr[-1]:6.3f}")

plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10.5})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300)

u_p = np.linspace(-4.5, 8.5, 1200)
for mu, col in [(0.0, "#1f77b4"), (0.3, "#2ca02c"), (1.0, "#d62728"), (2.5, "#9467bd")]:
    K = sp_airy(-u_p)[0] if mu == 0 else np.exp((2.0 / 3.0) * mu**3 - mu * u_p) * sp_airy(mu**2 - u_p)[0]
    ax1.plot(u_p, K, color=col, lw=1.65, label=r"$\mu = 0$" if mu == 0 else rf"$\mu = {mu:.1f}$")
lc_g = 1.0 / (2.0 * np.sqrt(2.5))
ax1.plot(u_p, (lc_g / np.sqrt(np.pi)) * np.exp(-(lc_g * u_p) ** 2), "k--", lw=1.25, label=r"Gaussian ($\mu=2.5$)")
ax1.axhline(0, color="k", lw=0.6, alpha=0.4)
ax1.set_xlim(-4.5, 8.5); ax1.set_ylim(-0.48, 0.62)
ax1.set_xlabel(r"$\Delta k / \kappa$"); ax1.set_ylabel(r"$|\kappa|\,K_{3,\ell_c}(\Delta k)$")
ax1.set_title(r"(a) Decohered Airy kernel")
ax1.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="0.8")
ax1.grid(True, ls=":", alpha=0.45)

ax2.loglog(mu_grid, N_vals, "o-", color="#d62728", ms=3.8, lw=1.65, label=r"Exact $\mathcal{N}(\mu)$")
ms = mu_grid <= 0.15
ax2.loglog(mu_grid[ms], c_small * mu_grid[ms] ** (-0.75) - c_off_fit, "--", color="#1f77b4", lw=1.4,
           label=rf"Small-$\mu$: $0.440\,\mu^{{-3/4}}-{c_off_fit:.2f}$")
ml = mu_grid >= 1.2
ax2.loglog(mu_grid[ml], lg_lead[ml], "k:", lw=1.4,
           label=r"Large-$\mu$: $2\mathrm{Ai}'(-a_1)\mu^{-2}e^{-\mu^3/3-a_1\mu}$")
ax2.set_ylim(1e-13, 5e1)
ax2.set_xlabel(r"Decoherence--curvature parameter $\mu$")
ax2.set_ylabel(r"Wigner negativity $\mathcal{N}(\mu)$")
ax2.set_title(r"(b) Universal negativity curve")
ax2.legend(loc="lower left", fontsize=7.5, frameon=True, edgecolor="0.8")
ax2.grid(True, which="both", ls=":", alpha=0.45)

fig.tight_layout()
fig.savefig("fig_caustic_negativity.pdf", bbox_inches="tight")
fig.savefig("fig_caustic_negativity.png", dpi=300, bbox_inches="tight")
print("Saved fig_caustic_negativity.pdf and fig_caustic_negativity.png")