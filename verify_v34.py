"""
verify_v34.py
Complete numerical verification suite and Figure 1 generator for:
"Cubic Action Curvature in Phase Space: From Airy Caustics to Non-Gaussian Transport"
(Menard, v3.4 / v3.5; m = hbar = 1, 64-bit double precision)

Runs all three Section 4 verification checks:
  Check 1: Decohered Airy kernel vs. FFT, ODE residual, and universal negativity N(mu)
  Check 2: Cubic-chirped Gaussian localization-decoherence equivalence (Prop. 3)
  Check 3: Forced Burgers HJ flow and nonlocal moment hierarchy r = 0..4 (Thm. 7)
and generates publication-ready fig_caustic_negativity.pdf / fig_caustic_negativity.png.
"""

import time
import numpy as np
from scipy.integrate import quad
from scipy.special import ai_zeros, airy, gamma, gammaincc
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Matplotlib styling (clean IOP / APS / Springer serif look)
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "STIXGeneral", "Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11.5,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.85,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})

# ---------------------------------------------------------------------------
# Precomputed Airy constants (cancellation-free negativity quadrature)
# ---------------------------------------------------------------------------
M_LOBES = 300
_ai_z, _, _, _ = ai_zeros(2 * M_LOBES + 1)
A_ZEROS = -_ai_z                                       # positive magnitudes: a_1 < a_2 < ...
A1 = float(A_ZEROS[0])                                 # 2.338107410459767
AIP_NEG_A1 = float(airy(-A1)[1])                       # Ai'(-a_1) = +0.7012108227206918
U_SHIFT = float(0.5 * (A_ZEROS[2 * M_LOBES - 1] + A_ZEROS[2 * M_LOBES]))
SMALL_MU_LEAD = float(2.0 * gamma(0.75) / np.pi**1.5)  # 0.440138...

SHOW_FOUR_TERM = True


# ---------------------------------------------------------------------------
# Shared analytical kernel & negativity functions
# ---------------------------------------------------------------------------
def airy_kernel_scaled(u: np.ndarray, mu: float) -> np.ndarray:
    """Dimensionless rescaled kernel |kappa| K_{3,ell_c}(Delta k) vs u = Delta k / kappa."""
    u = np.asarray(u, dtype=float)
    if mu == 0.0:
        return airy(-u)[0]
    arg = mu**2 - u
    out = np.zeros_like(u, dtype=float)
    safe = arg < 40.0
    if np.any(safe):
        out[safe] = np.exp((2.0 / 3.0) * mu**3 - mu * u[safe]) * airy(arg[safe])[0]
    if np.any(~safe):
        z = arg[~safe]
        log_k = (
            (2.0 / 3.0) * mu**3
            - mu * u[~safe]
            - (2.0 / 3.0) * z**1.5
            - 0.25 * np.log(z)
            - np.log(2.0 * np.sqrt(np.pi))
        )
        out[~safe] = np.exp(np.maximum(log_k, -700.0))
    return out


def airy_kernel(dk: np.ndarray, kappa: float, ell_c: float) -> np.ndarray:
    """Physical decohered Airy kernel K_{3,ell_c}(dk) (Eq. 13)."""
    if np.isinf(ell_c):
        mu = 0.0
    else:
        mu = 1.0 / (4.0 * ell_c**2 * kappa**2)
    return airy_kernel_scaled(dk / kappa, mu) / abs(kappa)


def gaussian_ref_scaled(u: np.ndarray, mu: float) -> np.ndarray:
    """Gaussian limit |kappa| K_G(Delta k) = (2 sqrt(pi mu))^{-1} exp(-u^2 / (4 mu))."""
    return np.exp(-(u**2) / (4.0 * mu)) / (2.0 * np.sqrt(np.pi * mu))


def negativity_exact(mu: float) -> float:
    """
    Cancellation-free exact evaluation of:
        N(mu) = 2 exp(-mu^3/3 - a_1 mu) * sum_{m>=0} int_{s_lo}^{s_hi} exp(-mu s) |Ai(-a_1 - s)| ds
    Uses M_LOBES exact negative lobes plus a midpoint-shifted gammaincc asymptotic tail.
    """
    pref = 2.0 * np.exp(-(mu**3) / 3.0 - A1 * mu)
    lobe_sum = 0.0
    for m in range(M_LOBES):
        s_lo = A_ZEROS[2 * m] - A1
        s_hi = A_ZEROS[2 * m + 1] - A1
        if mu * s_lo > 55.0:
            break
        val, _ = quad(
            lambda s: np.exp(-mu * s) * (-airy(-A1 - s)[0]),
            s_lo,
            s_hi,
            epsabs=0.0,
            epsrel=1e-12,
            limit=100,
        )
        lobe_sum += val
        if m > 5 and val < 1e-15 * lobe_sum:
            break

    total = pref * lobe_sum
    if mu * (U_SHIFT - A1) < 55.0:
        tail = (
            np.exp(-(mu**3) / 3.0)
            * SMALL_MU_LEAD
            * (mu**-0.75)
            * gammaincc(0.75, mu * U_SHIFT)
        )
        total += tail
    return total


def negativity_small_mu(mu: np.ndarray) -> np.ndarray:
    """Eq. (17): 3-term small-mu approximation."""
    return SMALL_MU_LEAD * mu**-0.75 - 0.6388 + 0.2144 * mu


def negativity_large_mu(mu: np.ndarray, four_term: bool = False) -> np.ndarray:
    """Eq. (18): leading and 4-term large-mu asymptotic expansion."""
    lead = 2.0 * AIP_NEG_A1 * (mu**-2) * np.exp(-(mu**3) / 3.0 - A1 * mu)
    if not four_term:
        return lead
    corr = 1.0 - A1 / mu**2 - 2.0 / mu**3 + A1**2 / mu**4
    return lead * corr


# ---------------------------------------------------------------------------
# CHECK 1: Decohered Airy Kernel, ODE, and Universal Negativity
# ---------------------------------------------------------------------------
def check_1_airy_and_negativity() -> None:
    print("=" * 72)
    print("CHECK 1: Decohered Airy Kernel & Universal Negativity (Lem. 2, Cor. 4)")
    print("=" * 72)

    kappa = 1.0
    S_ppp = 8.0 * kappa**3  # hbar = 1
    N = 4096
    eta_max = 60.0
    d_eta = 2.0 * eta_max / N
    eta = (np.arange(N) - N // 2) * d_eta
    k = np.fft.fftshift(np.fft.fftfreq(N, d=d_eta)) * (2.0 * np.pi)
    dk = k[1] - k[0]
    win = (k / kappa >= -6.0) & (k / kappa <= 9.0)

    print(f"FFT grid: N={N}, eta_max={eta_max}, dk={dk:.5f}, window=[-6, 9]")
    for mu in [0.3, 1.0, 2.5]:
        ell_c = 1.0 / (2.0 * np.sqrt(mu) * abs(kappa))
        chi = np.exp(-(eta**2) / (4.0 * ell_c**2) - 1j * (kappa * eta)**3 / 3.0)
        K_fft = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(chi))) * (N * d_eta / (2.0 * np.pi))
        K_fft = np.real(K_fft)
        K_ana = airy_kernel(k, kappa, ell_c)

        max_err = np.max(np.abs(K_fft[win] - K_ana[win]))
        trunc_int = np.sum(K_ana[win]) * dk
        neg_peak = -np.min(K_ana[win])
        pos_peak = np.max(K_ana[win])
        ratio = max(neg_peak, 0.0) / pos_peak

        print(
            f"  mu={mu:3.1f}: max|FFT-ana|={max_err:.2e}, "
            f"int_[-6,9]={trunc_int:.4f}, |min|/max={ratio:.4g}"
        )

    # Pure Airy (mu = 0) peak negative-to-positive ratio
    u_fine = np.linspace(-4.5, 8.5, 4000)
    ai_fine = airy(-u_fine)[0]
    print(f"  mu=0.0: |min|/max={-np.min(ai_fine)/np.max(ai_fine):.3f}")

    # Origin ratio at mu = 1.0
    k0_ratio = float(airy_kernel_scaled(np.array([0.0]), 1.0)[0] / airy(0.0)[0])
    k0_theory = float(np.exp(2.0 / 3.0) * airy(1.0)[0] / airy(0.0)[0])
    print(f"  mu=1.0 origin ratio |kappa|K(0)/Ai(0): {k0_ratio:.4f} (exact {k0_theory:.4f})")

    # Direct ODE check (Eq. 14) at mu = 1.0 via centered high-order FD
    mu_ode = 1.0
    ell_ode = 1.0 / (2.0 * np.sqrt(mu_ode) * abs(kappa))
    u_ode = np.linspace(-3.0, 6.0, 4001)
    du = u_ode[1] - u_ode[0]
    K_ode = airy_kernel(u_ode, kappa, ell_ode)
    Kp = (K_ode[2:] - K_ode[:-2]) / (2.0 * du)
    Kpp = (K_ode[2:] - 2.0 * K_ode[1:-1] + K_ode[:-2]) / (du**2)
    ode_res = (S_ppp / 8.0) * Kpp + (1.0 / (2.0 * ell_ode**2)) * Kp + u_ode[1:-1] * K_ode[1:-1]
    print(f"  ODE residual (Eq. 14, mu=1.0): max|res|={np.max(np.abs(ode_res)):.2e}")

    # Negativity asymptotics
    print("  Small-mu negativity vs. 3-term Eq. (17):")
    for mu_c in [0.010000, 0.028095, 0.078934]:
        ex = negativity_exact(mu_c)
        sm = float(negativity_small_mu(np.array([mu_c]))[0])
        print(f"    mu={mu_c:.6f}: exact={ex:.4f}, 3-term={sm:.4f}, diff={ex - sm:+.2e}")

    print("  Large-mu negativity vs. Eq. (18):")
    for mu_c in [1.75, 4.0]:
        ex = negativity_exact(mu_c)
        ld = float(negativity_large_mu(np.array([mu_c]), four_term=False)[0])
        ft = float(negativity_large_mu(np.array([mu_c]), four_term=True)[0])
        print(f"    mu={mu_c:4.2f}: exact={ex:.3e}, ratio/lead={ex/ld:.3f}, ratio/4-term={ex/ft:.3f}")


# ---------------------------------------------------------------------------
# CHECK 2: Cubic-Chirped Gaussian Localization-Decoherence Equivalence
# ---------------------------------------------------------------------------
def check_2_chirped_gaussian() -> None:
    print("\n" + "=" * 72)
    print("CHECK 2: Cubic-Chirped Gaussian Packet (Prop. 3)")
    print("=" * 72)

    sigma = 1.2
    S_ppp = 1.6
    ell_c = 1.5
    L = 24.0
    Nx = Nk = 256
    k_max = 10.0

    kappa = (S_ppp / 8.0) ** (1.0 / 3.0)
    ell_star = (1.0 / abs(S_ppp)) ** (1.0 / 3.0)
    ell_tot = (1.0 / ell_c**2 + 1.0 / sigma**2) ** (-0.5)
    Ca = abs(S_ppp) * sigma**3
    mu_tot = (ell_star / ell_tot) ** 2

    dx = L / Nx
    x = np.linspace(-L / 2.0, L / 2.0, Nx, endpoint=False)
    dk = 2.0 * k_max / Nk
    k = np.linspace(-k_max, k_max, Nk, endpoint=False)
    d_eta = 2.0 * np.pi / (Nk * dk)
    eta = (np.arange(Nk) - Nk // 2) * d_eta

    X, ETA = np.meshgrid(x, eta, indexing="ij")
    Xm = X - 0.5 * ETA
    Xp = X + 0.5 * ETA

    norm_A = (np.pi * sigma**2) ** (-0.25)
    psi_m = norm_A * np.exp(-(Xm**2) / (2.0 * sigma**2) + 1j * (S_ppp / 6.0) * Xm**3)
    psi_p = norm_A * np.exp(-(Xp**2) / (2.0 * sigma**2) + 1j * (S_ppp / 6.0) * Xp**3)
    W_tilde = psi_m * np.conj(psi_p) * np.exp(-(ETA**2) / (4.0 * ell_c**2))

    W_fft = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(W_tilde, axes=1), axis=1), axes=1)
    W_fft = np.real(W_fft) * (Nk * d_eta / (2.0 * np.pi))

    X_k, K_k = np.meshgrid(x, k, indexing="ij")
    n_x = (np.sqrt(np.pi) * sigma) ** (-1) * np.exp(-(X_k**2) / sigma**2)
    Sp_x = 0.5 * S_ppp * X_k**2
    W_ana = n_x * airy_kernel(K_k - Sp_x, kappa, ell_tot)

    rel_l2_pct = 100.0 * np.linalg.norm(W_fft - W_ana) / np.linalg.norm(W_ana)
    max_abs = np.max(np.abs(W_fft - W_ana))
    norm_fft = np.sum(W_fft) * dx * dk
    neg_fft = np.sum(np.abs(W_fft)) * dx * dk - 1.0
    neg_exact = negativity_exact(mu_tot)

    print(
        f"  Params: sigma={sigma}, S'''={S_ppp}, ell_c={ell_c} | "
        f"kappa={kappa:.4f}, ell_tot={ell_tot:.4f}, Ca={Ca:.3f}, mu_tot={mu_tot:.4f}"
    )
    print(f"  Grid: L={L}, Nx=Nk={Nx}, k_max={k_max}, norm={norm_fft:.8f}")
    print(f"  Rel L2 error: {rel_l2_pct:.3e}%, max abs error: {max_abs:.3e}")
    print(f"  Negativity: N_W(FFT)={neg_fft:.5f}, exact N(mu_tot)={neg_exact:.5f}")


# ---------------------------------------------------------------------------
# CHECK 3: Forced Burgers HJ Flow & Moment Hierarchy r = 0..4
# ---------------------------------------------------------------------------
def _burgers_rhs(v: np.ndarray, kx: np.ndarray, F_force: np.ndarray, dealias: np.ndarray) -> np.ndarray:
    """RHS of v_t = -v v_x + F_force with 2/3-rule spectral dealiasing."""
    v_hat = np.fft.fft(v) * dealias
    vx_hat = 1j * kx * v_hat
    v_d = np.fft.ifft(v_hat).real
    vx_d = np.fft.ifft(vx_hat).real
    adv = np.fft.ifft(np.fft.fft(v_d * vx_d) * dealias).real
    return -adv + F_force


def check_3_moment_hierarchy() -> None:
    print("\n" + "=" * 72)
    print("CHECK 3: Moment Hierarchy r = 0..4 under Burgers Flow (Thm. 7)")
    print("=" * 72)

    L = 64.0
    Nx = Nk = 256
    k_max = 10.0
    F0 = 4.8
    t_final = 1.2
    sigma = 2.0
    ell_c = 1.6
    k0 = 0.7
    # Envelope center (shifted off x=0 symmetry so int(dm3) is nonzero; adjust if matching a specific run)
    x0 = -6.0

    t_caustic = np.sqrt(np.pi * L / (8.0 * F0))
    dx = L / Nx
    x = np.linspace(-L / 2.0, L / 2.0, Nx, endpoint=False)
    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    k_cut = (2.0 / 3.0) * np.max(np.abs(kx))
    dealias = (np.abs(kx) <= k_cut).astype(float)

    # U_smooth = -(F0 L / (2 pi)) sin(2 pi x / L)  =>  F = -U' = F0 cos(2 pi x / L)
    F_force = F0 * np.cos(2.0 * np.pi * x / L)

    # Integrate Burgers equation via RK4 to t_final
    n_steps = 600
    dt = t_final / n_steps
    v = np.zeros(Nx, dtype=float)
    for _ in range(n_steps):
        k1 = _burgers_rhs(v, kx, F_force, dealias)
        k2 = _burgers_rhs(v + 0.5 * dt * k1, kx, F_force, dealias)
        k3 = _burgers_rhs(v + 0.5 * dt * k2, kx, F_force, dealias)
        k4 = _burgers_rhs(v + dt * k3, kx, F_force, dealias)
        v = v + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    v_hat = np.fft.fft(v)
    v1 = np.fft.ifft((1j * kx) * v_hat).real
    v2 = np.fft.ifft((1j * kx) ** 2 * v_hat).real
    v3 = np.fft.ifft((1j * kx) ** 3 * v_hat).real
    v4 = np.fft.ifft((1j * kx) ** 4 * v_hat).real
    v5 = np.fft.ifft((1j * kx) ** 5 * v_hat).real

    print(
        f"  Burgers flow: t={t_final}, t_caustic={t_caustic:.4f}, t/t_caustic={t_final/t_caustic:.3f}"
    )
    print(
        f"  max|v''|={np.max(np.abs(v2)):.4f}, max|v'''|={np.max(np.abs(v3)):.4f}, "
        f"max|v^(4)|={np.max(np.abs(v4)):.4f}, max|v^(5)|={np.max(np.abs(v5)):.4f}"
    )

    # Mixed thermal Gaussian envelope in dual space
    ell_tot = (1.0 / ell_c**2 + 1.0 / sigma**2) ** (-0.5)
    purity = ell_tot / sigma
    print(
        f"  Envelope: sigma={sigma}, ell_c={ell_c}, ell_tot={ell_tot:.4f}, "
        f"purity={purity:.4f}, k_env0={k0}, x0={x0}"
    )

    dk = 2.0 * k_max / Nk
    k = np.linspace(-k_max, k_max, Nk, endpoint=False)
    d_eta = 2.0 * np.pi / (Nk * dk)
    eta = (np.arange(Nk) - Nk // 2) * d_eta

    n = (np.sqrt(np.pi) * sigma) ** (-1) * np.exp(-((x - x0) ** 2) / sigma**2)
    W_tilde = n[:, None] * np.exp(-(eta[None, :] ** 2) / (4.0 * ell_tot**2) - 1j * k0 * eta[None, :])

    # Exact nonlocal operator -L_q in dual space using Fourier-shifted v(x +/- eta/2)
    phase_p = np.exp(+0.5j * kx[:, None] * eta[None, :])
    phase_m = np.exp(-0.5j * kx[:, None] * eta[None, :])
    v_p = np.fft.ifft(v_hat[:, None] * phase_p, axis=0).real
    v_m = np.fft.ifft(v_hat[:, None] * phase_m, axis=0).real
    vp_hat = 1j * kx * v_hat
    vp_p = np.fft.ifft(vp_hat[:, None] * phase_p, axis=0).real
    vp_m = np.fft.ifft(vp_hat[:, None] * phase_m, axis=0).real

    vx_nl = 0.5 * (v_p + v_m) - v[:, None]
    veta_nl = (v_p - v_m) - v1[:, None] * eta[None, :]
    dx_vx_nl = 0.5 * (vp_p + vp_m) - v1[:, None]  # equals d_eta(veta_nl) identically

    d_x_Wtilde = (-2.0 * (x - x0) / sigma**2)[:, None] * W_tilde
    d_eta_Wtilde = (-eta[None, :] / (2.0 * ell_tot**2) - 1j * k0) * W_tilde
    rhs_tilde = -(vx_nl * d_x_Wtilde + veta_nl * d_eta_Wtilde + dx_vx_nl * W_tilde)

    rhs_k = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(rhs_tilde, axes=1), axis=1), axes=1)
    rhs_k = np.real(rhs_k) * (Nk * d_eta / (2.0 * np.pi))

    # Numerical moments from -L_q[W_env] in (x, k) space
    dm_num = [np.sum((k[None, :] ** r) * rhs_k, axis=1) * dk for r in range(5)]

    # Exact analytical RHS from Eqs. (27)-(29)
    dln_n = -2.0 * (x - x0) / sigma**2
    dn_dx = dln_n * n
    m1 = k0 * n
    dm1_dx = k0 * dn_dx
    sig_k2 = 1.0 / (2.0 * ell_tot**2)
    m2 = (k0**2 + sig_k2) * n
    dm2_dx = (k0**2 + sig_k2) * dn_dx

    dm_exact = [
        np.zeros_like(x),
        np.zeros_like(x),
        0.25 * (v2 * dn_dx + v3 * n),
        0.75 * v2 * dm1_dx + v3 * m1,
        1.5 * v2 * dm2_dx + 2.5 * v3 * m2 - (1.0 / 16.0) * (v4 * dn_dx + v5 * n),
    ]

    print(f"  r=0: max|dm0|={np.max(np.abs(dm_num[0])):.3e}")
    print(f"  r=1: max|dm1|={np.max(np.abs(dm_num[1])):.3e}")
    for r in [2, 3, 4]:
        rel_pct = 100.0 * np.linalg.norm(dm_num[r] - dm_exact[r]) / np.linalg.norm(dm_exact[r])
        int_num = np.sum(dm_num[r]) * dx
        int_ex = np.sum(dm_exact[r]) * dx
        print(
            f"  r={r}: rel L2 error={rel_pct:.3e}% | "
            f"int(num)={int_num:+.4e}, int(exact)={int_ex:+.4e}"
        )

    # Central variance check (Eq. 30) on region with significant density
    mask = n > 1e-4 * np.max(n)
    dsig2_num = dm_num[2][mask] / n[mask]
    dsig2_exact = 0.25 * (v3[mask] + v2[mask] * dln_n[mask])
    sig2_err = 100.0 * np.linalg.norm(dsig2_num - dsig2_exact) / np.linalg.norm(dsig2_exact)
    print(f"  Variance (Eq. 30, n>1e-4*max): rel L2 error={sig2_err:.3e}%")


# ---------------------------------------------------------------------------
# FIGURE 1: Decohered Airy Kernel & Universal Negativity Curve
# ---------------------------------------------------------------------------
def make_figure(
    pdf_path: str = "fig_caustic_negativity.pdf",
    png_path: str = "fig_caustic_negativity.png",
) -> None:
    print("\n" + "=" * 72)
    print("GENERATING FIGURE 1")
    print("=" * 72)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))
    fig.subplots_adjust(wspace=0.22)

    # Panel (a): Decohered Airy kernel
    u = np.linspace(-4.5, 8.5, 1600)
    styles = [
        (0.0, "#1f77b4", r"$\mu = 0$"),
        (0.3, "#2ca02c", r"$\mu = 0.3$"),
        (1.0, "#d62728", r"$\mu = 1.0$"),
        (2.5, "#9467bd", r"$\mu = 2.5$"),
    ]

    ax1.axhline(0.0, color="0.55", lw=0.75, zorder=1)
    for z_idx, (mu_val, color, label) in enumerate(styles):
        ax1.plot(u, airy_kernel_scaled(u, mu_val), color=color, lw=1.75, label=label, zorder=2 + z_idx)

    ax1.plot(
        u,
        gaussian_ref_scaled(u, 2.5),
        color="black",
        ls=(0, (4.2, 2.6)),
        lw=1.35,
        label=r"Gaussian ($\mu = 2.5$)",
        zorder=7,
    )

    ax1.set_xlim(-4.5, 8.5)
    ax1.set_ylim(-0.48, 0.64)
    ax1.set_xlabel(r"$\Delta k / \kappa$")
    ax1.set_ylabel(r"$|\kappa|\,K_{3,\ell_c}(\Delta k)$")
    ax1.set_title(r"(a) Decohered Airy kernel", pad=8)
    ax1.grid(True, ls=":", lw=0.55, color="0.78", zorder=0)
    ax1.legend(
        loc="upper left",
        fontsize=7.9,
        labelspacing=0.32,
        borderpad=0.38,
        handlelength=2.0,
        frameon=True,
        facecolor="white",
        edgecolor="0.80",
        framealpha=0.95,
    )

    # Panel (b): Universal negativity curve
    mu_pts = np.geomspace(0.01, 3.6, 26)
    N_pts = np.array([negativity_exact(m) for m in mu_pts])

    mu_small = np.geomspace(0.01, 0.14, 200)
    mu_lead = np.geomspace(1.40, 4.00, 200)
    mu_4term = np.geomspace(1.75, 4.00, 200)

    ax2.loglog(
        mu_pts,
        N_pts,
        color="#d62728",
        marker="o",
        ms=3.8,
        lw=1.75,
        label=r"Exact $\mathcal{N}(\mu)$",
        zorder=4,
    )
    ax2.loglog(
        mu_small,
        negativity_small_mu(mu_small),
        color="#1f77b4",
        ls=(0, (5.0, 2.5)),
        lw=1.65,
        label=r"Small-$\mu$: $0.44014\,\mu^{-3/4}-0.6388+0.2144\,\mu$",
        zorder=5,
    )
    ax2.loglog(
        mu_lead,
        negativity_large_mu(mu_lead, four_term=False),
        color="0.35" if SHOW_FOUR_TERM else "black",
        ls=":",
        lw=1.45 if SHOW_FOUR_TERM else 1.55,
        label=r"Large-$\mu$ (leading): $2\operatorname{Ai}'(-a_1)\mu^{-2}e^{-\mu^3/3-a_1\mu}$",
        zorder=3,
    )
    if SHOW_FOUR_TERM:
        ax2.loglog(
            mu_4term,
            negativity_large_mu(mu_4term, four_term=True),
            color="black",
            ls=(0, (3.2, 1.8, 1.0, 1.8)),
            lw=1.45,
            label=r"Large-$\mu$ (4-term, Eq. (18))",
            zorder=6,
        )

    ax2.set_xlim(0.0085, 4.6)
    ax2.set_ylim(1e-13, 4e1)
    ax2.set_xlabel("Decoherence\u2013curvature parameter $\\mu$")
    ax2.set_ylabel(r"Wigner negativity $\mathcal{N}(\mu)$")
    ax2.set_title(r"(b) Universal negativity curve", pad=8)
    ax2.grid(True, which="major", ls=":", lw=0.6, color="0.72", zorder=0)
    ax2.grid(True, which="minor", ls=":", lw=0.35, color="0.88", zorder=0)
    ax2.legend(
        loc="lower left",
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        edgecolor="0.80",
        framealpha=0.95,
        borderpad=0.5,
        handlelength=2.2,
    )

    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"  Saved: {pdf_path}, {png_path}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    check_1_airy_and_negativity()
    check_2_chirped_gaussian()
    check_3_moment_hierarchy()
    make_figure()
    print(f"\nCompleted all checks + figure in {time.perf_counter() - t0:.2f} s.")