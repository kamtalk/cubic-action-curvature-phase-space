![fig_caustic_negativity](fig_caustic_negativity.png)

# Cubic Action Curvature in Phase Space: From Airy Caustics to Non-Gaussian Transport

Companion verification code and figure generator for:

> **Kenneth A. Menard**, *"Cubic Action Curvature in Phase Space: From Airy Caustics to Non-Gaussian Transport"* (2027).

## Summary of Results Verified

1. **Quasi-Cumulant Decoupling:** Real and imaginary actions separate into odd and even local quasi-cumulants (in wavenumber units, $`k = p/\hbar`$), leaving odd quasi-cumulants $`\kappa_{2j+1} = (-1)^j S_R^{(2j+1)}/(4^j\hbar)`$ invariant under symmetric spatial decoherence.
2. **Localization–Decoherence Equivalence & Universal Negativity:** For a cubic-chirped Gaussian packet, spatial confinement combines with environmental decoherence as $`\ell_{\mathrm{tot}}^{-2} = \ell_c^{-2} + \sigma^{-2}`$, yielding a universal negativity curve $\mathcal{N}(\mu)$ with explicit small- and large-$\mu$ asymptotics.
3. **Mixed-State Gauge Splitting & Binomial Moment Hierarchy:** Under a smooth Hamilton–Jacobi reference phase $S(x,t)$, the nonlocal operator $`\mathcal{L}_{\mathrm{q}}`$ vanishes iff $`\Delta U_{\mathrm{step}} \equiv 0`$ and $S''' \equiv 0$, and drives the second raw comoving moment via $`\left.\partial_t m_2\right|_{\mathcal{L}_{\mathrm{q}}} = -\frac{\hbar}{m}\partial_x[\kappa_3^{(S)}n] = \frac{1}{4m}\partial_x(S'''n)`$.

## Repository Contents

- `verify_v34.py` — Runs all three Section 4 verification checks (decohered Airy kernel and $\mathcal{N}(\mu)$, exact cubic-chirped Gaussian check, and $r = 0\text{--}4$ binomial moment hierarchy) and generates `fig_caustic_negativity.pdf` and `fig_caustic_negativity.png`.
- `fig_caustic_negativity.pdf` / `.png` — Figure 1 from the manuscript.
- `requirements.txt` — Python dependencies (`numpy`, `scipy`, `matplotlib`).
- `CITATION.cff` — Machine-readable citation metadata.

## Quickstart

```bash
git clone https://github.com/kamtalk/cubic-action-curvature-phase-space.git
cd cubic-action-curvature-phase-space
pip install -r requirements.txt
python verify_v34.py
```

Runs all three checks and regenerates Figure 1 in ~3 s (64-bit double precision, $m = \hbar = 1$).

## License

The verification scripts are released under the **MIT License** (see `LICENSE`).
