"""
make_figure_v35.py
Generates polished, publication-ready fig_caustic_negativity.pdf (and preview PNG)
matching Version 3.4/3.5 of:
"Cubic Action Curvature in Phase Space: From Airy Caustics to Non-Gaussian Transport"
"""

import numpy as np
from scipy.integrate import quad
from scipy.special import ai_zeros, airy, gamma, gammaincc
import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Styling (clean IOP / APS / Springer serif look)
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

# Precompute Airy zeros once (M_LOBES exact negative lobes + midpoint-shifted tail)
M_LOBES = 300
_ai_z, _, _, _ = ai_zeros(2 * M_LOBES + 1)
A_ZEROS = -_ai_z                    # positive magnitudes: a_1 < a_2 < ...
A1 = float(A_ZEROS[0])              # 2.338107410459767
AIP_NEG_A1 = float(airy(-A1)[1])    # Ai'(-a_1) = +0.7012108227206918
U_SHIFT = float(0.5 * (A_ZEROS[2 * M_LOBES - 1] + A_ZEROS[2 * M_LOBES]))
SMALL_MU_LEAD = float(2.0 * gamma(0.75) / np.pi**1.5)  # 0.440138...

# Toggle whether to overlay the 4-term large-mu asymptotic series (Eq. 18)
SHOW_FOUR_TERM = True


def airy_kernel_scaled(u: np.ndarray, mu: float) -> np.ndarray:
    """Dimensionless rescaled kernel |kappa| K_{3,ell_c}(Delta k) vs u = Delta k / kappa."""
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


def gaussian_ref_scaled(u: np.ndarray, mu: float) -> np.ndarray:
    """Gaussian limit |kappa| K_G(Delta k) = (2 sqrt(pi mu))^{-1} exp(-u^2 / (4 mu))."""
    return np.exp(-(u**2) / (4.0 * mu)) / (2.0 * np.sqrt(np.pi * mu))


def negativity_exact(mu: float) -> float:
    """
    Cancellation-free exact evaluation of:
        N(mu) = 2 exp(-mu^3/3 - a_1 mu) * sum_{m>=0} int_{s_lo}^{s_hi} exp(-mu s) |Ai(-a_1 - s)| ds
    Uses M_LOBES exact negative lobes plus the midpoint-shifted gammaincc asymptotic tail.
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

    # Midpoint-shifted smooth asymptotic tail (cancels O(mu L) error)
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


def make_figure(
    pdf_path: str = "fig_caustic_negativity.pdf",
    png_path: str = "fig_caustic_negativity.png",
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.15))
    fig.subplots_adjust(wspace=0.22)

    # ------------------------------------------------------------------
    # Panel (a): Decohered Airy kernel
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Panel (b): Universal negativity curve
    # ------------------------------------------------------------------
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

    # ------------------------------------------------------------------
    # Quick console verification against Section 4 values
    # ------------------------------------------------------------------
    print("Verification against Section 4:")
    for mu_c in [0.010000, 0.028095, 0.078934]:
        ex = negativity_exact(mu_c)
        sm = float(negativity_small_mu(np.array([mu_c]))[0])
        print(f"  mu={mu_c:.6f}: exact={ex:.4f}, 3-term={sm:.4f}")
    ex4 = negativity_exact(4.0)
    ld4 = float(negativity_large_mu(np.array([4.0]), four_term=False)[0])
    ft4 = float(negativity_large_mu(np.array([4.0]), four_term=True)[0])
    print(f"  mu=4.000000: exact={ex4:.3e}, ratio/lead={ex4/ld4:.3f}, ratio/4-term={ex4/ft4:.3f}")
    ex175 = negativity_exact(1.75)
    ft175 = float(negativity_large_mu(np.array([1.75]), four_term=True)[0])
    print(f"  mu=1.750000: exact={ex175:.3e}, ratio/4-term={ex175/ft175:.3f}")
    print(f"Saved: {pdf_path}, {png_path}")


if __name__ == "__main__":
    make_figure()