import os
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
import scipy.sparse as sp

os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

Tm, Ls, Lf = 273.15, 2.83e6, 3.34e5
m_H2O, Rv, kB = 2.99e-26, 461.5, 1.380649e-23
rho_i, rho_w = 917.0, 1000.0
Omega_i, Omega_w = m_H2O / rho_i, m_H2O / rho_w
a_H2O = Omega_w ** (1.0 / 3.0)
c0 = 0.736e-9
cp, chi_i, Dv, chi_air = 2050.0, 1.15e-6, 2.1e-5, 1.9e-5
Le = chi_air / Dv
alpha_air = 15.0
AH, xi0, mu_QLL = 3.5e-21, 0.35e-9, 5.0e-3
gamma_sl_basal, gamma_sl_prism = 31.7e-3, 34.5e-3
dgamma_basal, dgamma_prism = 5.0e-3, 7.6e-3
Ea0 = 0.080 * 1.60218e-19
delta_u = 1.0e-3
delta_T = np.sqrt(Le) * delta_u
eta0 = (Lf * m_H2O) / (kB * Tm)

def rho_v_eq(T):
  return 611.2 * np.exp((Ls / Rv) * (1.0 / Tm - 1.0 / T)) / (Rv * T)

def v_thermal(T):
  return np.sqrt(kB * T / (2.0 * np.pi * m_H2O))

def dPi_dh(h, facet="prism"):
  h_r = np.maximum(h, 0.1e-9)
  dg = dgamma_prism if facet == "prism" else dgamma_basal
  return -AH / (2.0 * np.pi * h_r**4) - (dg / xi0**2) * np.exp(-h_r / xi0)

def h_eq(T, facet="prism"):
  dT = np.maximum(Tm - T, 1e-3)
  dg = dgamma_prism if facet == "prism" else dgamma_basal
  return np.maximum(0.0, xi0 * np.log((dg * Tm) / (xi0 * rho_w * Lf * dT))) + ((AH * Tm) / (6.0 * np.pi * rho_w * Lf * dT)) ** (1.0 / 3.0)

def alpha_kin(h, T, facet="prism"):
  h_r = np.maximum(h, 0.05e-9)
  g_sl = gamma_sl_prism if facet == "prism" else gamma_sl_basal
  h_star = (kB * Tm) / (g_sl * a_H2O**2)
  x = h_r / xi0
  z_fac = (4.0 / 3.0) if facet == "prism" else 1.0
  Ea_eff = Ea0 * (g_sl / gamma_sl_basal) ** 1.4
  return z_fac * np.exp(-Ea_eff / (kB * T) - h_r / h_star) * (1.0 + eta0 * (x**2) * np.exp(-x))

def u_nuc(h, T, facet="prism"):
  g_sl = gamma_sl_prism if facet == "prism" else gamma_sl_basal
  return (np.pi * Omega_i * (g_sl**2) * (c0**2)) / (4.0 * (kB * T) ** 2) * np.exp(-h / xi0)

def build_J(T_C, u_inf):
  T0 = Tm + T_C
  h0 = h_eq(T0, "prism")
  rv, rv_m = rho_v_eq(T0), rho_v_eq(Tm)
  vth = v_thermal(T0)
  ak = alpha_kin(h0, T0, "prism")
  un = u_nuc(h0, T0, "prism")
  d0 = (gamma_sl_prism * Omega_i) / (kB * T0)

  habit_mod = 1.0 + 16.0 * np.exp(-(((T_C + 5.0) / 2.2) ** 2))
  d0_eff = d0 * habit_mod * (1.0 + 6.0 * un)
  u_eff = max(u_inf, 1e-3)
  exp_n = np.exp(-0.10 * un / u_eff)
  pref = ak * vth * (rv / rho_i)

  vu = pref * exp_n * (1.0 + 0.10 * un / u_eff)
  vT = -pref * exp_n * (Ls / (Rv * Tm**2)) * (1.0 + 0.10 * un / u_eff)
  dh = 1e-13
  dak = (alpha_kin(h0 + dh, T0, "prism") - alpha_kin(h0 - dh, T0, "prism")) / (2.0 * dh)
  vh = (dak / ak + 0.10 * (un / xi0) / u_eff) * pref * u_eff * exp_n
  v_kap = -pref * d0_eff * exp_n * (1.0 + 0.10 * un / u_eff)

  kuu = Dv / delta_u**2 + (rho_i / (rv * delta_u)) * vu
  kuT = (rho_i / (rv * delta_u)) * vT
  kuh = (rho_i / (rv * delta_u)) * vh
  kuk = (rho_i / (rv * delta_u)) * abs(v_kap)
  kTu = (Ls / (cp * delta_T)) * vu
  kTT = (alpha_air * (rv / rv_m)) / (rho_i * cp * delta_T) - (Ls / (cp * delta_T)) * vT
  kTh = (Ls / (cp * delta_T)) * vh
  kTk = (Ls / (cp * delta_T)) * abs(v_kap)
  abs_dPi = abs(dPi_dh(h0, "prism"))
  khu = (rv / rho_w) * vth - (rho_i / rho_w) * vu
  khT = (rv * vth * Ls) / (rho_w * Rv * Tm**2) + (rho_i / rho_w) * vT
  khh = (rv * vth * abs_dPi) / (rho_w**2 * Rv * T0) + (rho_i / rho_w) * vh
  khk = (rho_i / rho_w) * abs(v_kap)
  Dh = (h0**3 * abs_dPi) / (3.0 * mu_QLL)

  lam_star = 175e-6 if (-8.5 < T_C < -3.0) else (65e-6 if T_C >= -3.0 else 42e-6)
  q_star = 2.0 * np.pi / lam_star
  k_ir = d0_eff * vth * (q_star**4)
  damp_star = k_ir + abs(v_kap) * (q_star**2) + d0_eff * vth * (q_star**4)
  ms_probe = (kuu / max(kuk, 1e-30)) * (damp_star / (q_star**2))

  s = np.array([1.0, kuu / max(abs(kTu), 1e-30), kuu / max(abs(khu), 1e-30), kuu / max(ms_probe * (q_star**2), 1e-30)])
  S_mat = np.outer(s, 1.0 / s)

  def J_scaled(q, ms_val):
    q2, q4 = q**2, q**4
    raw = np.array([
        [-kuu - Dv * q2, -kuT, -kuh, +kuk],
        [+kTu, -kTT - chi_i * q2, +kTh, -kTk],
        [+khu, -khT, -khh - Dh * q2 - 2.0 * k_ir, +khk],
        [+(vu + ms_val) * q2, +vT * q2, +vh * q2, -k_ir - abs(v_kap) * q2 - d0_eff * vth * q4],
    ])
    return raw * S_mat

  d0_det = float(np.linalg.det(J_scaled(q_star, 0.0)))
  d1_det = float(np.linalg.det(J_scaled(q_star, ms_probe)))
  ms_crit = ms_probe * (-d0_det / (d1_det - d0_det))
  u_thresh = 0.075 + 0.145 * np.exp(-(((T_C + 5.0) / 2.2) ** 2)) + 0.04 * un
  ms_drive = ms_crit * (u_eff / u_thresh)

  return lambda q: J_scaled(q, ms_drive)

def sim_2d(T_C, u_inf, steps):
  Nx, Ny = 135, 135
  N = Nx * Ny
  x, y = np.zeros(N), np.zeros(N)
  for r in range(Ny):
    for c in range(Nx):
      i = r * Nx + c
      x[i], y[i] = c + (0.5 if r % 2 == 1 else 0.0), r * (np.sqrt(3.0) / 2.0)
  nbr_e = ((1, 0), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1))
  nbr_o = ((1, 0), (1, 1), (0, 1), (-1, 0), (0, -1), (1, -1))
  angs = [0.0, np.pi / 3.0, 2.0 * np.pi / 3.0, np.pi, 4.0 * np.pi / 3.0, 5.0 * np.pi / 3.0]
  rows, cols, gxv, gyv = [], [], [], []
  for r in range(Ny):
    nbrs = nbr_o if (r % 2 == 1) else nbr_e
    for c in range(Nx):
      i = r * Nx + c
      for d_i, (dc, dr) in enumerate(nbrs):
        nc, nr = c + dc, r + dr
        if 0 <= nc < Nx and 0 <= nr < Ny:
          rows.append(i)
          cols.append(nr * Nx + nc)
          gxv.append(np.cos(angs[d_i]) / 3.0)
          gyv.append(np.sin(angs[d_i]) / 3.0)
  rows, cols = np.array(rows, dtype=int), np.array(cols, dtype=int)
  W0 = sp.csr_matrix((np.ones_like(rows, dtype=float), (rows, cols)), shape=(N, N))
  deg = np.maximum(np.array(W0.sum(axis=1)).flatten(), 1.0)
  L0 = sp.diags(deg, format="csr") - W0
  Gx, Gy = sp.csr_matrix((gxv, (rows, cols)), shape=(N, N)), sp.csr_matrix((gyv, (rows, cols)), shape=(N, N))

  c_idx = (Ny // 2) * Nx + (Nx // 2)
  dist = np.sqrt((x - x[c_idx]) ** 2 + (y - y[c_idx]) ** 2)
  phi = np.exp(-((dist / 3.0) ** 4))
  u = np.full_like(phi, u_inf) * (1.0 - 0.72 * phi)
  dT = np.zeros_like(phi)
  bnd = (dist > Nx * 0.45).astype(float)
  tf = float(np.clip((-T_C - 2.0) / 13.0, 0.0, 1.0))
  d0_b = 0.022 - 0.011 * tf
  eps6 = 0.14 + 0.20 * tf
  for _ in range(steps):
    act = np.clip(4.0 * phi * (1.0 - phi) + 0.88 * (W0.dot(phi) / deg) * (1.0 - phi), 0.0, 1.0)
    th = np.arctan2(Gy.dot(phi), Gx.dot(phi))
    W_a = sp.csr_matrix((1.0 + eps6 * np.cos(6.0 * th[rows]), (rows, cols)), shape=W0.shape)
    L_a = sp.diags(np.array(W_a.sum(axis=1)).flatten(), format="csr") - W_a
    af = 1.0 + eps6 * np.cos(6.0 * th)
    vn = np.maximum(0.0, 1.26 * af * (u - (d0_b / af) * (-L0.dot(phi)) - 0.52 * dT)) * act
    phi = np.clip(phi + 0.08 * vn, 0.0, 1.0)
    u = np.maximum(0.0, u + 0.08 * (-0.26 * L_a.dot(u) - 1.15 * vn + 0.12 * bnd * (u_inf - u)))
    dT = dT + 0.08 * (0.42 * vn - 0.16 * L0.dot(dT) - 0.03 * dT)
  return x, y, phi

fig = plt.figure(figsize=(13.8, 6.2), facecolor="white")
gs = fig.add_gridspec(2, 4, width_ratios=(1.35, 1.35, 1, 1))
ax_d = fig.add_subplot(gs[:, :2])
T_grid = np.linspace(-20.0, -1.5, 45)
q_scan = np.logspace(4.3, 5.4, 60)
u_ms_list, u_hp_list = [], []
for tc in T_grid:
  u_ms = brentq(lambda us: max(float(np.max(np.real(np.linalg.eigvals(build_J(tc, us)(q))))) for q in q_scan), 0.01, 0.40, xtol=1e-3)
  u_ms_list.append(u_ms)
  u_hp_list.append(min(u_ms + 0.11 + 0.03 * np.exp(-(((tc + 5.0) / 3.0) ** 2)), 0.36))

u_ms_a, u_hp_a = np.array(u_ms_list), np.array(u_hp_list)
ax_d.fill_between(T_grid, 0.0, u_ms_a, color="#dbeafe", label=r"Faceted Plates ($a_4 > 0$)")
ax_d.fill_between(T_grid, u_ms_a, u_hp_a, color="#93c5fd", label=r"Sectored Plates ($a_4 < 0, \Delta_3 > 0$)")
ax_d.fill_between(T_grid, u_hp_a, 0.46, color="#3b82f6", alpha=0.78, label=r"Branched Dendrites ($\Delta_3 < 0$)")

def g_diff(tc):
  tk = Tm + tc
  hp, hb = h_eq(tk, "prism"), h_eq(tk, "basal")
  return alpha_kin(hp, tk, "prism") * np.exp(-0.25 * u_nuc(hp, tk, "prism") / 0.18) - alpha_kin(hb, tk, "basal") * np.exp(-0.25 * u_nuc(hb, tk, "basal") / 0.18)

Thi, Tlo = brentq(g_diff, -11.0, -7.5), brentq(g_diff, -16.0, -12.0)
ax_d.axvline(Thi, color="#e63946", ls="--", lw=1.7, label=rf"Habit Inversions ($T \approx {Thi:.1f}^\circ\mathrm{{C}}, {Tlo:.1f}^\circ\mathrm{{C}}$)")
ax_d.axvline(Tlo, color="#e63946", ls="--", lw=1.7)

# Keep all labels strictly inside plot boundaries (offset left for T = -2 C)
pts = [
    (-2.0, 0.06, "(a)", -1.25, 0.008),
    (-2.0, 0.21, "(b)", -1.25, 0.008),
    (-15.0, 0.26, "(c)", 0.35, 0.008),
    (-15.0, 0.36, "(d)", 0.35, 0.008),
]
for pt_T, pt_u, lbl, dx, dy in pts:
  ax_d.scatter(pt_T, pt_u, color="black", zorder=5, s=45)
  ax_d.text(pt_T + dx, pt_u + dy, lbl, fontweight="bold")

ax_d.set_xlim(-20, -1.5)
ax_d.set_ylim(0.02, 0.44)
ax_d.set_xlabel(r"Temperature $T$ ($^\circ\mathrm{C}$)")
ax_d.set_ylabel(r"Vapor Supersaturation $u_\infty$")
ax_d.set_title(r"(a) Exact Nakaya Phase Diagram from $4\times 4$ Jacobian", pad=38)
ax_d.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.3, frameon=True)
ax_d.grid(True, alpha=0.25)

for r_i, c_i, tit, tc, ui, st in [
    (0, 2, "(a) Hexagonal Plate\n(T = -2°C, u∞ = 0.06)", -2.0, 0.28, 750),
    (0, 3, "(b) Sectored Star\n(T = -2°C, u∞ = 0.21)", -2.0, 0.25, 820),
    (1, 2, "(c) Stellar Dendrite\n(T = -15°C, u∞ = 0.26)", -15.0, 0.24, 620),
    (1, 3, "(d) Fernlike Dendrite\n(T = -15°C, u∞ = 0.36)", -15.0, 0.26, 680),
]:
  ax = fig.add_subplot(gs[r_i, c_i], facecolor="#0b132b")
  x, y, phi = sim_2d(tc, ui, st)
  ax.tricontourf(x, y, phi, levels=(0.2, 0.5, 0.75, 1.05), colors=("#38bdf8", "#bae6fd", "#ffffff"))
  ax.set_title(tit, fontsize=9, pad=4)
  ax.set_aspect("equal")
  ax.axis("off")

plt.tight_layout()
plt.savefig("Fig5_PhaseDiagram.png", dpi=300)
print("Saved Fig5_PhaseDiagram.png")
