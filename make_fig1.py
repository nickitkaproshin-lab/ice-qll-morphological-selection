import os
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

Tm, Lf = 273.15, 3.34e5
m_H2O, kB, rho_i, rho_w = 2.99e-26, 1.380649e-23, 917.0, 1000.0
Omega_i, Omega_w = m_H2O / rho_i, m_H2O / rho_w
a_H2O = Omega_w ** (1.0 / 3.0)
c0 = 0.736e-9
AH, xi0 = 3.5e-21, 0.35e-9
gamma_sl_basal, gamma_sl_prism = 31.7e-3, 34.5e-3
dgamma_basal, dgamma_prism = 5.0e-3, 7.6e-3
Ea0 = 0.080 * 1.60218e-19
eta0 = (Lf * m_H2O) / (kB * Tm)

def h_eq(T, facet):
  dT = np.maximum(Tm - T, 1e-3)
  dg = dgamma_prism if facet == "prism" else dgamma_basal
  term_s = np.maximum(0.0, xi0 * np.log((dg * Tm) / (xi0 * rho_w * Lf * dT)))
  term_v = ((AH * Tm) / (6.0 * np.pi * rho_w * Lf * dT)) ** (1.0 / 3.0)
  return term_s + term_v

def alpha_kin(h, T, facet):
  h_r = np.maximum(h, 0.05e-9)
  g_sl = gamma_sl_prism if facet == "prism" else gamma_sl_basal
  h_star = (kB * Tm) / (g_sl * a_H2O**2)
  x = h_r / xi0
  z_fac = (4.0 / 3.0) if facet == "prism" else 1.0
  Ea_eff = Ea0 * (g_sl / gamma_sl_basal) ** 1.4
  return z_fac * np.exp(-Ea_eff / (kB * T) - h_r / h_star) * (1.0 + eta0 * (x**2) * np.exp(-x))

def u_nuc(h, T, facet):
  g_sl = gamma_sl_prism if facet == "prism" else gamma_sl_basal
  return (np.pi * Omega_i * (g_sl**2) * (c0**2)) / (4.0 * (kB * T) ** 2) * np.exp(-h / xi0)

temps_C = np.linspace(-20.0, -1.0, 300)
T_K = Tm + temps_C
hb, hp = h_eq(T_K, "basal"), h_eq(T_K, "prism")
vb = alpha_kin(hb, T_K, "basal") * np.exp(-0.25 * u_nuc(hb, T_K, "basal") / 0.18)
vp = alpha_kin(hp, T_K, "prism") * np.exp(-0.25 * u_nuc(hp, T_K, "prism") / 0.18)
gamma_ratio = vp / vb

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.9), facecolor="white")

ax1.plot(temps_C, hp * 1e9, color="#1d3557", lw=2.4, label=r"Prismatic $\{10\bar{1}0\}$ ($h_{\mathrm{eq}}^{\mathrm{prism}}$)")
ax1.plot(temps_C, hb * 1e9, color="#457b9d", lw=2.4, ls="--", label=r"Basal $\{0001\}$ ($h_{\mathrm{eq}}^{\mathrm{basal}}$)")
ax1.set_xlabel(r"Temperature $T$ ($^\circ\mathrm{C}$)")
ax1.set_ylabel(r"Equilibrium QLL Thickness $h_{\mathrm{eq}}$ (nm)")
ax1.set_title("(a) Facet-Dependent Premelting Thickness", pad=54)
ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=8.5, frameon=True)
ax1.grid(True, alpha=0.3)

ax2.plot(temps_C, gamma_ratio, color="#e63946", lw=2.5, label=r"Growth Ratio $\Gamma(T) = v_n^{\mathrm{prism}} / v_n^{\mathrm{basal}}$")
ax2.axhline(1.0, color="black", ls=":", lw=1.3, label=r"Isometric Threshold ($\Gamma = 1$)")
ax2.fill_between(temps_C, 0.5, 1.5, where=(gamma_ratio < 1.0), color="#dbeafe", alpha=0.65, label=r"Columnar Regime ($c$-axis dominant)")
ax2.set_ylim(0.84, 1.16)
ax2.set_xlabel(r"Temperature $T$ ($^\circ\mathrm{C}$)")
ax2.set_ylabel(r"Kinetic Growth Ratio $\Gamma(T)$")
ax2.set_title("(b) Parameter-Free Nakaya Habit Inversions", pad=54)
ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=1, fontsize=8.3, frameon=True)
ax2.grid(True, alpha=0.3)

fig.tight_layout()
plt.savefig("Fig1_QLL.png", dpi=300)
print("Saved Fig1_QLL.png")
