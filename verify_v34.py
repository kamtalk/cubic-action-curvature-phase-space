#!/usr/bin/env python3
"""Universal negativity curve and decohered Airy kernel figure (v3.4).

Fixes relative to the v3.3 script
---------------------------------
1. mu values are printed unrounded.  The grid is geomspace(0.01, 4.0, 30),
   so the points printed every fifth step are mu = 0.010000, 0.028095,
   0.078934, 0.221765, 0.623052, 1.750472 -- not 0.028, 0.079, ... .
   Comparing N at those points against formulae evaluated at the rounded
   mu was the source of the apparent disagreement with the referee.
2. The single-offset fit  mean(c_small*mu^-0.75 - N)  over mu <= 0.03 is
   not the asymptotic constant C0: C0(mu) drifts linearly over that
   window, so the mean (0.6351) is a window-dependent effective value.
   The small-mu law used here is the three-term form
       N(mu) ~= c_small*mu^-0.75 - C0 + C1*mu,
       C0 = 0.6388, C1 = 0.2144,
   and a two-parameter fit of the computed N values is printed as a
   diagnostic.
3. N(mu) quadrature is done on a uniform grid in the Airy phase
   theta = (2/3)(a1+s)^(3/2) instead of a uniform s grid, which keeps
   a fixed number of points per oscillation out to large s.  (The old
   uniform-s quadrature was already accurate to ~0.006% on this grid;
   this mainly makes the small-mu values stable to ~1e-4 absolute.)
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import airy as sp_airy, ai_zeros, gamma as G, gammaincc

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
a1 = 2.338107410459767
Ai_p_a1 = abs(sp_airy(-a1)[1])
c_small = 2.0 * G(0.75) / (np.pi**1.5)  # 0.4401381180
C0 = 0.6388   # asymptotic offset, C0 = lim_{mu->0} [c_small*mu^-0.75 - N(mu)]
C1 = 0.2144   # coefficient of the linear term in the small-mu expansion

# --- Precompute the oscillatory integrand on a uniform Airy-phase grid ---
_X_MAX = 2500.0
_dtheta = np.pi / 192.0
_theta = np.arange((2.0 / 3.0) * a1**1.5, (2.0 / 3.0) * _X_MAX**1.5, _dtheta)
_x = (1.5 * _theta) ** (2.0 / 3.0)        # x = a1 + s
_s = _x - a1
_ai = sp_airy(-_x)[0]
# ds/dtheta = 1/sqrt(x); keep only the negative Airy lobes.
_base = np.where(_ai < 0.0, -_ai, 0.0) / np.sqrt(_x)


_AI_ZEROS = np.abs(ai_zeros(60)[0])  # magnitudes of Ai zeros, for mu >= 0.5


def eval_N_exact(mu):
    """Cancellation-free exact evaluation:
    N = 2*exp(-mu^3/3 - a1*mu) * int_{s>0, Ai(-a1-s)<0} e^{-mu*s}|Ai| ds,
    plus the averaged asymptotic tail beyond the integration cutoff.
    For mu >= 0.5 only a few negative lobes contribute, so each lobe is
    integrated with adaptive quadrature between consecutive Ai zeros."""
    if mu >= 0.5:
        integral = 0.0
        for j in range(0, len(_AI_ZEROS) - 1, 2):
            lo, hi = _AI_ZEROS[j] - a1, _AI_ZEROS[j + 1] - a1
            if mu * lo > 50.0:
                break
            integral += quad(lambda s: np.exp(-mu * s) * abs(sp_airy(-a1 - s)[0]),
                             lo, hi, epsabs=1e-14, epsrel=1e-12)[0]
        return 2.0 * np.exp(-(mu**3) / 3.0 - a1 * mu) * integral
    s_cut = min(_X_MAX - a1, 35.0 / mu)
    n = int(np.searchsorted(_s, s_cut))
    integral = trapz(np.exp(-mu * _s[:n]) * _base[:n], _theta[:n])
    # Tail: 2*exp(...) * pi^-3/2 * int_{s_cut}^inf s^-1/4 e^{-mu s} ds
    tail = (np.pi**-1.5) * mu**-0.75 * G(0.75) * gammaincc(0.75, mu * _s[n - 1])
    return 2.0 * np.exp(-(mu**3) / 3.0 - a1 * mu) * (integral + tail)


def small_mu_law(mu):
    """Three-term small-mu asymptotic law."""
    return c_small * mu**-0.75 - C0 + C1 * mu


mu_grid = np.geomspace(0.01, 4.0, 30)
N_vals = np.array([eval_N_exact(mu) for mu in mu_grid])

# Diagnostic two-parameter fit: c_small*mu^-0.75 - N(mu) = C0_fit - C1_fit*mu
mask_fit = mu_grid <= 0.10
y_fit = c_small * mu_grid[mask_fit] ** (-0.75) - N_vals[mask_fit]
A_fit = np.vstack([np.ones(mask_fit.sum()), -mu_grid[mask_fit]]).T
(C0_fit, C1_fit), *_ = np.linalg.lstsq(A_fit, y_fit, rcond=None)
# Old (superseded) single-offset mean over mu <= 0.03, for comparison only.
mask_old = mu_grid <= 0.03
c_off_old = float(np.mean(c_small * mu_grid[mask_old] ** (-0.75) - N_vals[mask_old]))

lg_lead = 2.0 * Ai_p_a1 * mu_grid ** (-2.0) * np.exp(-(mu_grid**3) / 3.0 - a1 * mu_grid)
lg_corr = lg_lead * (1.0 - a1 / mu_grid**2 - 2.0 / mu_grid**3 + a1**2 / mu_grid**4)

print(f"c_small = {c_small:.5f}, C0 = {C0:.4f}, C1 = {C1:.4f}, "
      f"2*Ai'(-a1) = {2*Ai_p_a1:.5f}")
print(f"two-parameter fit (mu<=0.10): C0_fit = {C0_fit:.4f}, C1_fit = {C1_fit:.4f}; "
      f"old single-offset mean (mu<=0.03) = {c_off_old:.4f} (window-dependent)")
for mu, Nv, l0, lc_ in zip(mu_grid[::5], N_vals[::5], lg_lead[::5], lg_corr[::5]):
    print(f"mu={mu:.6f} | N={Nv:10.3e} | 3term={small_mu_law(mu):7.3f} | "
          f"N-3term={Nv - small_mu_law(mu):+.1e} | "
          f"N/lg_lead={Nv/l0 if l0 > 1e-30 else np.nan:6.3f} | "
          f"N/lg_corr={Nv/lc_ if lc_ > 1e-30 else np.nan:6.3f}")
# Print mu = 4.0 specifically too
print(f"mu={mu_grid[-1]:.6f} | N={N_vals[-1]:10.3e} | "
      f"N/lg_lead={N_vals[-1]/lg_lead[-1]:6.3f} | N/lg_corr={N_vals[-1]/lg_corr[-1]:6.3f}")

plt.rcParams.update({"font.family": "serif", "font.size": 9.5,
                     "axes.labelsize": 10, "axes.titlesize": 10.5})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300)

u_p = np.linspace(-4.5, 8.5, 1200)
for mu, col in [(0.0, "#1f77b4"), (0.3, "#2ca02c"), (1.0, "#d62728"), (2.5, "#9467bd")]:
    K = sp_airy(-u_p)[0] if mu == 0 else np.exp((2.0 / 3.0) * mu**3 - mu * u_p) * sp_airy(mu**2 - u_p)[0]
    ax1.plot(u_p, K, color=col, lw=1.65, label=r"$\mu = 0$" if mu == 0 else rf"$\mu = {mu:.1f}$")
lc_g = 1.0 / (2.0 * np.sqrt(2.5))
ax1.plot(u_p, (lc_g / np.sqrt(np.pi)) * np.exp(-(lc_g * u_p) ** 2), "k--", lw=1.25,
         label=r"Gaussian ($\mu=2.5$)")
ax1.axhline(0, color="k", lw=0.6, alpha=0.4)
ax1.set_xlim(-4.5, 8.5); ax1.set_ylim(-0.48, 0.62)
ax1.set_xlabel(r"$\Delta k / \kappa$"); ax1.set_ylabel(r"$|\kappa|\,K_{3,\ell_c}(\Delta k)$")
ax1.set_title(r"(a) Decohered Airy kernel")
ax1.legend(loc="upper right", fontsize=8.0, frameon=True, edgecolor="0.8")
ax1.grid(True, ls=":", alpha=0.45)

ax2.loglog(mu_grid, N_vals, "o-", color="#d62728", ms=3.8, lw=1.65,
           label=r"Exact $\mathcal{N}(\mu)$")
ms = mu_grid <= 0.15
ax2.loglog(mu_grid[ms], small_mu_law(mu_grid[ms]), "--", color="#1f77b4", lw=1.4,
           label=rf"Small-$\mu$: $0.440\,\mu^{{-3/4}}-{C0:.3f}+{C1:.3f}\,\mu$")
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
