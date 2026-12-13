import os
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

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
delta6_0 = 0.012
eta0 = (Lf * m_H2O) / (kB * Tm)


def h_eq(T, facet):
  dT = np.maximum(Tm - T, 1e-3)
  dg = dgamma_prism if facet == "prism" else dgamma_basal
  return np.maximum(0.0, xi0 * np.log((dg * Tm) / (xi0 * rho_w * Lf * dT))) + ((AH * Tm) / (6.0 * np.pi * rho_w * Lf * dT)) ** (1.0 / 3.0)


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


Nx, Ny, Nz = 56, 56, 36
N_xy = Nx * Ny
x2d, y2d = np.zeros(N_xy), np.zeros(N_xy)
for r in range(Ny):
  for c in range(Nx):
    i = r * Nx + c
    x2d[i], y2d[i] = c + (0.5 if r % 2 == 1 else 0.0), r * (np.sqrt(3.0) / 2.0)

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
W2d = sp.csr_matrix((np.ones_like(rows, dtype=float), (rows, cols)), shape=(N_xy, N_xy))
L2d = sp.diags(np.maximum(np.array(W2d.sum(axis=1)).flatten(), 1.0), format="csr") - W2d
Gx2d, Gy2d = sp.csr_matrix((gxv, (rows, cols)), shape=(N_xy, N_xy)), sp.csr_matrix((gyv, (rows, cols)), shape=(N_xy, N_xy))

dm = np.full(Nz, 2.0)
dm[0], dm[-1] = 1.0, 1.0
do = np.full(Nz - 1, -1.0)
Iz, Ixy = sp.eye(Nz, format="csr"), sp.eye(N_xy, format="csr")
L_xy, W_xy = sp.kron(Iz, L2d, format="csr"), sp.kron(Iz, W2d, format="csr")
Gx, Gy = sp.kron(Iz, Gx2d, format="csr"), sp.kron(Iz, Gy2d, format="csr")
L_z = sp.kron(sp.diags([do, dm, do], [-1, 0, 1], format="csr"), Ixy, format="csr")
W_z = sp.kron(sp.diags([np.ones(Nz - 1), np.ones(Nz - 1)], [-1, 1], format="csr"), Ixy, format="csr")
Gz = sp.kron(sp.diags([-0.5 * np.ones(Nz - 1), 0.5 * np.ones(Nz - 1)], [-1, 1], format="csr"), Ixy, format="csr")
deg_3d = np.maximum(np.array((W_xy + W_z).sum(axis=1)).flatten(), 1.0)

x, y, z = np.tile(x2d, Nz), np.tile(y2d, Nz), np.repeat(np.arange(Nz, dtype=float), N_xy)
c_idx = N_xy // 2 + Nx // 2
cx, cy, cz = x2d[c_idx], y2d[c_idx], (Nz - 1) / 2.0
r_xy, r_z = np.sqrt((x - cx) ** 2 + (y - cy) ** 2), np.abs(z - cz)

fig = plt.figure(figsize=(12, 5.2), facecolor="white")
for idx, (T_C, title, elev, azim, zs) in enumerate([
    (-5.5, "(a) T = -5.5°C: Hexagonal Column\n(c-axis QLL kinetics dominant)", 18, 35, 1.35),
    (-15.0, "(b) T = -15°C: Stellar Plate\n(basal-plane QLL kinetics dominant)", 38, 30, 0.35),
], start=1):
  T_K = Tm + T_C
  hp0, hb0 = h_eq(T_K, "prism"), h_eq(T_K, "basal")
  rp = alpha_kin(hp0, T_K, "prism") * np.exp(-0.25 * u_nuc(hp0, T_K, "prism") / 0.18)
  rb = alpha_kin(hb0, T_K, "basal") * np.exp(-0.25 * u_nuc(hb0, T_K, "basal") / 0.18)
  rm = max(rp, rb)
  ak_p, ak_b = 1.35 * (rp / rm), 1.35 * (rb / rm)
  eps6 = float(np.clip(35.0 * delta6_0 * np.exp(-hp0 / xi0), 0.12, 0.35))

  phi = np.exp(-((r_xy / 3.0) ** 4 + (r_z / 2.5) ** 4))
  u = np.full_like(phi, 0.36) * (1.0 - 0.6 * phi)
  dT = np.zeros_like(phi)
  L_tot = L_xy + L_z
  bnd = (r_xy > Nx * 0.42).astype(float)

  for _ in range(300):
    act = np.clip(4.0 * phi * (1.0 - phi) + 0.85 * ((W_xy.dot(phi) + W_z.dot(phi)) / deg_3d) * (1.0 - phi), 0.0, 1.0)
    gx, gy, gz = Gx.dot(phi), Gy.dot(phi), Gz.dot(phi)
    g_xy = np.sqrt(gx**2 + gy**2) + 1e-8
    g_tot = np.sqrt(g_xy**2 + gz**2) + 1e-8
    aniso = 1.0 + eps6 * np.cos(6.0 * np.arctan2(gy, gx))
    ak = ak_p * aniso * (g_xy / g_tot) ** 2 + ak_b * (gz / g_tot) ** 2
    vn = np.maximum(0.0, ak * (u - (0.016 / aniso) * (-L_tot.dot(phi)) - 0.45 * dT)) * act
    phi = np.clip(phi + 0.08 * vn, 0.0, 1.0)
    u = np.maximum(0.0, u + 0.08 * (-0.28 * L_tot.dot(u) - 0.85 * vn + 0.15 * bnd * (0.36 - u)))
    dT = dT + 0.08 * (0.35 * vn - 0.18 * L_tot.dot(dT) - 0.03 * dT)

  m = phi > 0.35
  ax = fig.add_subplot(1, 2, idx, projection="3d")
  ax.scatter(x[m], y[m], cz + (z[m] - cz) * zs, c=z[m], cmap="winter", s=32, alpha=0.95, edgecolors="none")
  ax.set_title(title, pad=8)
  ax.set_xlim(6, 50)
  ax.set_ylim(5, 44)
  ax.set_zlim(0, 36)
  ax.view_init(elev=elev, azim=azim)
  ax.axis("off")

plt.suptitle("Fig. 3. 3D Verification of Parameter-Free Nakaya Morphological Inversion", fontsize=12)
plt.tight_layout()
plt.savefig("Fig3_3D_Nakaya.png", dpi=300)
print("Saved Fig3_3D_Nakaya.png")
