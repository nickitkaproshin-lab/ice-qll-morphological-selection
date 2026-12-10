# Interfacial Premelting Thermodynamics and Exact Spectral Morphological Selection in Vapor-Grown Hexagonal Ice

**Author:** Nikita V. Proshin ([ORCID: 0009-0002-4093-5399](https://orcid.org/0009-0002-4093-5399))

This repository contains standalone, parameter-free Python source codes accompanying the manuscript submitted to *The Journal of Physical Chemistry C* (ACS). The scripts implement first-principles disjoining pressure thermodynamics of the quasi-liquid layer (QLL), similarity-scaled $4 \times 4$ Routh–Hurwitz linear stability analysis, and 2D/3D anisotropic hexagonal graph-Laplacian simulations of vapor-grown ice ($\mathrm{I}_h$).

## Repository Structure

Each script is self-contained and directly reproduces the corresponding publication figure without empirical fitting parameters:

| Script | Output Figure | Physical-Chemical Content |
| :--- | :--- | :--- |
| `make_fig1.py` | `Fig1_QLL.png` | Facet-dependent equilibrium QLL thickness $h_{\mathrm{eq}}(T)$ on basal $\{0001\}$ and prismatic $\{10\bar{1}0\}$ planes and parameter-free kinetic habit inversions ($T \approx -9.1^\circ\mathrm{C}$ and $-14.0^\circ\mathrm{C}$). |
| `make_fig2.py` | `Fig2_Spectrum.png` | Exact $4 \times 4$ Jacobian linear growth rate spectra ($\lambda_* \approx 77,\ 228,\ 48\ \mu\mathrm{m}$) and analytical vs. simulated dendrite tip velocity scaling $V_{\mathrm{tip}}(u_\infty)$. |
| `make_fig3.py` | `Fig3_3D_Nakaya.png` | Direct 3D hexagonal-prism lattice simulations ($56 \times 56 \times 36$ nodes) verifying the columnar ($T = -5.5^\circ\mathrm{C}$) to stellar-plate ($T = -15.0^\circ\mathrm{C}$) morphological inversion. |
| `make_fig4.py` | `Fig4_Dendrite_HQ.png` | High-resolution ($180 \times 180$ nodes) 3D surface relief of a fernlike dendrite ($T = -15^\circ\mathrm{C}, u_\infty = 0.25$) resolving curvature-induced QLL thinning ($0.19\text{--}0.26\ \mathrm{nm}$). |
| `make_fig5.py` | `Fig5_PhaseDiagram.png` | Complete theoretical Nakaya phase diagram from Routh–Hurwitz invariants ($a_4 = 0$, $\Delta_3 = 0$) and 2D hexagonal graph simulations across four representative regimes `(a)–(d)`. |

## Requirements & Quick Start

The codes require Python 3.9+ and standard scientific libraries:

```bash
pip install numpy scipy matplotlib
```

To regenerate any figure, run the corresponding script directly:

```bash
python make_fig1.py
python make_fig2.py
python make_fig3.py
python make_fig4.py
python make_fig5.py
```

Each script saves a high-resolution (300 DPI) PNG figure in the working directory.

## Citation

If you use these codes or analytical formulations in your research, please cite:

```bibtex
@article{Proshin2026IceQLL,
  author  = {Proshin, Nikita V.},
  title   = {Interfacial Premelting Thermodynamics, Disjoining Pressure Anisotropy, and Exact Spectral Morphological Selection at Growing Ice--Vapor Interfaces},
  journal = {The Journal of Physical Chemistry C},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
