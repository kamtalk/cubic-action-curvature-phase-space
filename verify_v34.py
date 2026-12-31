#!/usr/bin/env python3
"""Complete Section 4 verification for
"Cubic Action Curvature in Phase Space: From Airy Caustics to
Non-Gaussian Transport" (v3.4), m = hbar = 1 throughout.

Three checks, matching Section 4 of the manuscript:

  Check 1  Decohered Airy kernel vs inverse FFT, universal negativity
           N(mu) (small-/large-mu asymptotics), and Figure 1 generation
           (fig_caustic_negativity.pdf / .png in the current directory).
  Check 2  Cubic-chirped Gaussian packet: direct FFT of
           psi(x-eta/2) psi*(x+eta/2) exp[-eta^2/(4 ell_c^2)] against
           the analytic n(x) K_{3,ell_tot}(k - S_R'(x)).
  Check 3  Moment hierarchy r = 0..4 for -L_q applied to a mixed
           thermal Gaussian envelope, with v(x,t) from forced Burgers
           flow.  L_q is applied in eta space via the exact
           finite-difference nonlocal velocity parts
           vx_nl = (v(x+eta/2)+v(x-eta/2))/2 - v(x),
           ve_nl = v(x+eta/2)-v(x-eta/2) - v'(x) eta,
           with v(x +/- eta/2) from periodic cubic-spline interpolation.

Provenance: Check 3 and the kernel-vs-FFT part of Check 1 follow the
author's original verify script (extended here from r <= 3 to r <= 4);
the negativity/figure part is the fixed v3.4 version (unrounded mu
grid, three-term small-mu law instead of the window-dependent
single-offset fit).  Check 2 follows the parameters stated in
Section 4.  Conventions: tilde W(x,eta) = rho(x-eta/2, x+eta/2) and
W(x,k) = (1/2pi) int exp(i k eta) tilde W(x,eta) d eta.

Dependencies: numpy, scipy, matplotlib.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, ifft, fftshift, ifftshift, fftfreq
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.special import airy as sp_airy, ai_zeros, gamma as G, gammaincc

m = 1.0
hbar = 1.0
trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

a1 = 2.338107410459767          # |first zero of Ai|
Ai_p_a1 = abs(sp_airy(-a1)[1])  # Ai'(-a1)
c_small = 2.0 * G(0.75) / (np.pi**1.5)  # 0.4401381180
C0 = 0.6388   # asymptotic offset, C0 = lim_{mu->0} [c_small*mu^-0.75 - N(mu)]
C1 = 0.2144   # coefficient of the linear term in the small-mu expansion


# ----------------------------------------------------------------------
# Universal negativity N(mu): cancellation-free exact evaluation
#   N = 2 exp(-mu^3/3 - a1 mu)
#       * int_{s>0, Ai(-a1-s)<0} exp(-mu s) |Ai(-a1-s)| ds
# Quadrature on a uniform grid in the Airy phase theta=(2/3)(a1+s)^(3/2)
# (fixed points per oscillation out to large s) plus an averaged
# asymptotic tail; for mu >= 0.5, adaptive quadrature per negative lobe.
# ----------------------------------------------------------------------
_X_MAX = 2500.0
_dtheta = np.pi / 192.0
_theta = np.arange((2.0 / 3.0) * a1**1.5, (2.0 / 3.0) * _X_MAX**1.5, _dtheta)
_x = (1.5 * _theta) ** (2.0 / 3.0)        # x = a1 + s
_s = _x - a1
_ai = sp_airy(-_x)[0]
_base = np.where(_ai < 0.0, -_ai, 0.0) / np.sqrt(_x)  # ds/dtheta = 1/sqrt(x)
_AI_ZEROS = np.abs(ai_zeros(60)[0])


def eval_N_exact(mu):
    """Exact universal kernel negativity N(mu) for mu > 0."""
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
    tail = (np.pi**-1.5) * mu**-0.75 * G(0.75) * gammaincc(0.75, mu * _s[n - 1])
    return 2.0 * np.exp(-(mu**3) / 3.0 - a1 * mu) * (integral + tail)


def small_mu_law(mu):
    """Three-term small-mu asymptotic law for N(mu)."""
    return c_small * mu**-0.75 - C0 + C1 * mu


def decohered_kernel(dk, mu, kappa=1.0):
    """K_{3,ell_c}(dk), Eq. (airy_decohered); mu=0 gives Ai(-dk/kappa)/|kappa|."""
    if mu == 0.0:
        return sp_airy(-dk / kappa)[0] / abs(kappa)
    return (np.exp((2.0 / 3.0) * mu**3 - mu * dk / kappa)
            * sp_airy(mu**2 - dk / kappa)[0] / abs(kappa))


# ----------------------------------------------------------------------
# Check 1: decohered Airy kernel vs inverse FFT + negativity + figure
# ----------------------------------------------------------------------
def check1_kernel_and_negativity():
    print("=" * 84)
    print("CHECK 1: DECOHERED AIRY KERNEL vs INVERSE FFT + UNIVERSAL NEGATIVITY")
    print("=" * 84)

    # --- Kernel vs inverse FFT (kappa = 1), author's original method ---
    kappa = 1.0
    dk_grid = np.linspace(-6.0, 9.0, 1501)
    N_fft = 4096
    eta_max = 60.0
    d_eta = 2.0 * eta_max / N_fft
    eta = np.linspace(-eta_max, eta_max, N_fft, endpoint=False)
    k_fft = 2.0 * np.pi * fftshift(fftfreq(N_fft, d_eta))
    print(f"Inverse FFT: N_fft={N_fft}, eta_max={eta_max}, "
          f"dk_grid=linspace(-6,9,1501) (linear interpolation from FFT k grid)")
    for mu in [0.0, 0.3, 1.0, 2.5]:
        K_ana = decohered_kernel(dk_grid, mu, kappa)
        c2 = 0.0 if mu == 0.0 else mu * kappa**2  # 1/(4 ell_c^2), mu=1/(4 ell_c^2 kappa^2)
        f_eta = np.exp(-c2 * eta**2 - 1j * (kappa * eta)**3 / 3.0)
        K_fft = np.real(fftshift(ifft(ifftshift(f_eta)))) * (N_fft * d_eta / (2.0 * np.pi))
        K_fft_i = np.interp(dk_grid, k_fft, K_fft)
        peak_ratio = abs(np.min(K_ana)) / np.max(K_ana)
        print(f"  mu={mu:3.1f}: max|K_ana-K_fft|={np.max(np.abs(K_ana - K_fft_i)):.3e}, "
              f"int_[-6,9] K_ana d(dk)={trapz(K_ana, dk_grid):.4f}, "
              f"peak neg/pos ratio={peak_ratio:.3e}" if mu > 0 else
              f"  mu={mu:3.1f}: peak neg/pos ratio={peak_ratio:.3f} "
              f"(analytic; mu=0 kernel not in L^1, FFT comparison not quoted)")
    origin_ratio = decohered_kernel(np.array([0.0]), 1.0, kappa)[0] / sp_airy(0.0)[0]
    print(f"  Origin ratio |kappa|K(0)/Ai(0) at mu=1: {origin_ratio:.3f} "
          f"(= exp(2/3) Ai(1)/Ai(0))")

    # --- Universal negativity curve ---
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
    print(f"mu={mu_grid[-1]:.6f} | N={N_vals[-1]:10.3e} | "
          f"N/lg_lead={N_vals[-1]/lg_lead[-1]:6.3f} | "
          f"N/lg_corr={N_vals[-1]/lg_corr[-1]:6.3f}")

    # --- Figure 1 ---
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5,
                         "axes.labelsize": 10, "axes.titlesize": 10.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9), dpi=300)

    u_p = np.linspace(-4.5, 8.5, 1200)
    for mu, col in [(0.0, "#1f77b4"), (0.3, "#2ca02c"), (1.0, "#d62728"), (2.5, "#9467bd")]:
        K = decohered_kernel(u_p, mu, kappa=1.0)
        ax1.plot(u_p, K, color=col, lw=1.65,
                 label=r"$\mu = 0$" if mu == 0 else rf"$\mu = {mu:.1f}$")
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
    plt.close(fig)
    print("Saved fig_caustic_negativity.pdf and fig_caustic_negativity.png")


# ----------------------------------------------------------------------
# Check 2: cubic-chirped Gaussian packet (localization-decoherence
# equivalence).  Direct FFT of psi(x-eta/2) psi*(x+eta/2)
# exp[-eta^2/(4 ell_c^2)] vs n(x) K_{3,ell_tot}(k - S_R'(x)).
# ----------------------------------------------------------------------
def check2_chirped_gaussian():
    print("=" * 84)
    print("CHECK 2: CUBIC-CHIRPED GAUSSIAN PACKET (LOCALIZATION-DECOHERENCE)")
    print("=" * 84)
    sigma, Sppp, ell_c = 1.2, 1.6, 1.5
    L, Nx, Nk, k_max = 24.0, 256, 256, 10.0
    kappa = (Sppp / (8.0 * hbar)) ** (1.0 / 3.0)
    ell_tot = 1.0 / np.sqrt(1.0 / ell_c**2 + 1.0 / sigma**2)
    Ca = abs(Sppp) * sigma**3 / hbar
    mu_tot = 1.0 / (4.0 * ell_tot**2 * kappa**2)
    print(f"sigma={sigma}, S_R'''={Sppp}, ell_c={ell_c} -> kappa={kappa:.4f}, "
          f"ell_tot={ell_tot:.4f}, Ca={Ca:.3f}, mu_tot={mu_tot:.4f}")

    x = np.linspace(-L / 2, L / 2, Nx, endpoint=False)
    dx = x[1] - x[0]
    k = np.linspace(-k_max, k_max, Nk, endpoint=False)
    dk = k[1] - k[0]
    # eta grid conjugate to the k grid: deta = 2pi/(Nk dk), eta in [-pi/dk, pi/dk)
    deta = 2.0 * np.pi / (Nk * dk)
    eta = np.linspace(-np.pi / dk, np.pi / dk, Nk, endpoint=False)

    def psi(z):
        return ((np.pi * sigma**2) ** -0.25
                * np.exp(-z**2 / (2.0 * sigma**2) + 1j * Sppp * z**3 / (6.0 * hbar)))

    X, E = x[:, None], eta[None, :]
    tilde = psi(X - E / 2) * np.conj(psi(X + E / 2)) * np.exp(-E**2 / (4.0 * ell_c**2))
    # W(x,k) = (1/2pi) int exp(i k eta) tilde d eta, via FFT over eta.
    # eta_j = eta[0] + j*deta, so the phase factor exp(i k eta[0]) is needed;
    # the FFT k values coincide with the k grid above (endpoint=False).
    F = fftshift(ifft(tilde, axis=1) * Nk, axes=1)  # FFT k order -> ascending k grid
    W_num = np.real((deta / (2.0 * np.pi)) * np.exp(1j * k[None, :] * eta[0]) * F)

    n_x = np.exp(-x**2 / sigma**2) / (np.sqrt(np.pi) * sigma)
    Sp = Sppp * x**2 / 2.0  # S_R'(x) for S_R = S_R''' x^3 / 6
    W_ana = n_x[:, None] * decohered_kernel(k[None, :] - Sp[:, None] / hbar, mu_tot, kappa)

    rel_l2_pct = np.linalg.norm(W_num - W_ana) / np.linalg.norm(W_ana) * 100.0
    max_abs = np.max(np.abs(W_num - W_ana))
    negativity = np.sum(np.abs(W_num)) * dx * dk - 1.0
    print(f"L={L}, Nx=Nk={Nx}, k_max={k_max} (k grid endpoint=False, "
          f"eta_max={np.pi/dk:.2f})")
    print(f"  rel L2 error = {rel_l2_pct:.4e}%")
    print(f"  max abs error = {max_abs:.4e}")
    print(f"  Wigner negativity N_W = {negativity:.5f} "
          f"(analytic N(mu_tot) = {eval_N_exact(mu_tot):.5f})")


# ----------------------------------------------------------------------
# Check 3: moment hierarchy r = 0..4 (author's original Experiment 1,
# extended from r <= 3 to r = 4).  -L_q is applied in eta space via
# the exact finite-difference nonlocal velocity parts; analytic rates
# from Eqs. (duality_id), (m3_exact), (m4_exact) with m = hbar = 1.
# ----------------------------------------------------------------------
def check3_moment_hierarchy():
    print("=" * 84)
    print("CHECK 3: NONLOCAL OPERATOR L_q MOMENT HIERARCHY r=0-4 (MIXED STATE)")
    print("=" * 84)
    L, Nx, Nk, k_max = 64.0, 256, 256, 10.0
    x = np.linspace(-L / 2, L / 2, Nx, endpoint=False)
    dx = L / Nx
    kx = 2.0 * np.pi * fftfreq(Nx, dx)
    k = np.linspace(-k_max, k_max, Nk, endpoint=False)
    dk = k[1] - k[0]
    eta = 2.0 * np.pi * fftshift(fftfreq(Nk, dk))
    k_eta = 2.0 * np.pi * fftfreq(Nk, eta[1] - eta[0])

    # Forced Burgers flow v_t + v v_x = F0 cos(2 pi x / L)  (= -U_smooth'),
    # U_smooth = -(F0 L / 2pi) sin(2 pi x / L), v(x,0) = 0, RK4, spectral v_x.
    F0, dt, T = 4.8, 0.005, 1.2
    F_sm = F0 * np.cos(2.0 * np.pi * x / L)
    v = np.zeros(Nx)

    def rhs_v(vc):
        return -vc * np.real(ifft(1j * kx * fft(vc))) + F_sm / m

    for _ in range(int(round(T / dt))):
        k1 = rhs_v(v); k2 = rhs_v(v + 0.5 * dt * k1)
        k3 = rhs_v(v + 0.5 * dt * k2); k4 = rhs_v(v + dt * k3)
        v = v + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    dv = {i: np.real(ifft((1j * kx) ** i * fft(v))) for i in range(1, 6)}
    dv1, dv2, dv3, dv4, dv5 = dv[1], dv[2], dv[3], dv[4], dv[5]

    # Nonlocal velocity parts from v(x +/- eta/2), periodic cubic spline.
    Xp = (x[:, None] + 0.5 * eta[None, :] + 0.5 * L) % L - 0.5 * L
    Xm = (x[:, None] - 0.5 * eta[None, :] + 0.5 * L) % L - 0.5 * L
    cs_v = CubicSpline(np.append(x, L / 2), np.append(v, v[0]), bc_type="periodic")
    vp, vm = cs_v(Xp), cs_v(Xm)
    vx_nl = 0.5 * (vp + vm) - v[:, None]
    ve_nl = vp - vm - dv1[:, None] * eta[None, :]

    # Mixed thermal Gaussian envelope in eta space:
    #   tilde W_env = n(x) exp[-eta^2 (1/sx^2 + 1/lc^2)/4 - i k_env0 eta],
    #   n(x) = exp[-((x-x0)/sx)^2] / (sqrt(pi) sx),
    # so sigma_x = sx/sqrt(2), var_k = (1/sx^2 + 1/lc^2)/2,
    # purity = 1/sqrt(1 + (sx/lc)^2).
    x0, sx, lc, k_env0 = -4.0, 2.0, 0.8 * 2.0, 0.7
    purity = 1.0 / np.sqrt(1.0 + (sx / lc) ** 2)
    We = ((1.0 / (np.sqrt(np.pi) * sx)) * np.exp(
        -((x[:, None] - x0) / sx) ** 2
        - 0.25 * eta[None, :] ** 2 * (1.0 / sx**2 + 1.0 / lc**2)
        - 1j * k_env0 * eta[None, :]))

    d_dx = lambda f: ifft(1j * kx[:, None] * fft(f, axis=0), axis=0)
    d_de = lambda f: ifft(1j * k_eta[None, :] * fft(f, axis=1), axis=1)
    # d_t tilde W_env|_{L_q} = -L_q in eta representation (symmetrized form).
    dWe_q = -(0.5 * (vx_nl * d_dx(We) + d_dx(vx_nl * We))
              + 0.5 * (ve_nl * d_de(We) + d_de(ve_nl * We)))
    Wk_q = np.real(fftshift(ifft(ifftshift(dWe_q, axes=1), axis=1), axes=1)) / dk

    # Envelope raw moments (analytic): m0 = n, m1 = k_env0 n,
    # m2 = (var_k + k_env0^2) n.
    ez = Nk // 2
    n_x = np.real(We[:, ez])
    var_k = 0.5 * (1.0 / sx**2 + 1.0 / lc**2)
    m1_env = k_env0 * n_x
    m2_env = (var_k + k_env0**2) * n_x
    dm1_dx = np.real(ifft(1j * kx * fft(m1_env)))
    dm2_dx = np.real(ifft(1j * kx * fft(m2_env)))

    exact = [
        np.zeros_like(x),
        np.zeros_like(x),
        0.25 * np.real(ifft(1j * kx * fft(dv2 * n_x))),                    # (1/4) d_x(v'' n)
        0.75 * dv2 * dm1_dx + dv3 * m1_env,                                # Eq. (m3_exact)
        1.5 * dv2 * dm2_dx + 2.5 * dv3 * m2_env
        - (1.0 / 16.0) * np.real(ifft(1j * kx * fft(dv4 * n_x))),          # Eq. (m4_exact)
    ]
    rel = lambda a, b: np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-15)

    print(f"State purity = {purity:.4f}, k_env0 = {k_env0}, x0 = {x0}, sx = {sx} "
          f"(sigma_x = {sx/np.sqrt(2):.4f}), lc = {lc}")
    print(f"max|v''| = {np.max(np.abs(dv2)):.4f}, max|v'''| = {np.max(np.abs(dv3)):.4f}, "
          f"max|v^(4)| = {np.max(np.abs(dv4)):.4f}, max|v^(5)| = {np.max(np.abs(dv5)):.4f} "
          f"at t = {T}")
    # First Jacobian fold: characteristic through x0 = L/4 is stationary
    # (F = F0 cos(pi/2) = 0) and its variational equation is
    # xi'' = -(2 pi F0 / L) xi, first zero at sqrt(pi L / (8 F0));
    # F'(x) >= -2 pi F0 / L everywhere, so no characteristic folds earlier.
    t_caustic = np.sqrt(np.pi * L / (8.0 * F0))
    print(f"t_caustic = sqrt(pi L/(8 F0)) = {t_caustic:.4f}, t/t_caustic = {T/t_caustic:.4f}")
    for r in range(5):
        mr_num = np.sum(k[None, :] ** r * Wk_q, axis=1) * dk
        if r < 2:
            print(f"  r={r} moment: max|m{r}| = {np.max(np.abs(mr_num)):.3e}")
        else:
            print(f"  r={r} moment: rel L2 err = {rel(mr_num, exact[r]) * 100:.4e}%, "
                  f"int dt m{r} dx = {np.sum(mr_num) * dx:.4e} "
                  f"(exact {np.sum(exact[r]) * dx:.4e})")


def main():
    check1_kernel_and_negativity()
    check2_chirped_gaussian()
    check3_moment_hierarchy()
    print("=" * 84)
    print("All three Section 4 checks complete.")


if __name__ == "__main__":
    main()
