import os
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
import numpy as np
import scipy.sparse as sp

os.chdir(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})

Nx, Ny, steps, u_inf = 180, 180, 680, 0.25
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
thickness = phi.copy()
bnd = (dist > Nx * 0.45).astype(float)

for _ in range(steps):
  act = np.clip(4.0 * phi * (1.0 - phi) + 0.88 * (W0.dot(phi) / deg) * (1.0 - phi), 0.0, 1.0)
  th = np.arctan2(Gy.dot(phi), Gx.dot(phi))
  W_a = sp.csr_matrix((1.0 + 0.34 * np.cos(6.0 * th[rows]), (rows, cols)), shape=W0.shape)
  L_a = sp.diags(np.array(W_a.sum(axis=1)).flatten(), format="csr") - W_a
  af = 1.0 + 0.34 * np.cos(6.0 * th)
  vn = np.maximum(0.0, 1.26 * af * (u - (0.011 / af) * (-L0.dot(phi)) - 0.52 * dT)) * act
  phi = np.clip(phi + 0.08 * vn, 0.0, 1.0)
  thickness += 0.08 * vn * (0.45 + u)
  u = np.maximum(0.0, u + 0.08 * (-0.26 * L_a.dot(u) - 1.15 * vn + 0.12 * bnd * (u_inf - u)))
  dT = dT + 0.08 * (0.42 * vn - 0.16 * L0.dot(dT) - 0.03 * dT)

fig = plt.figure(figsize=(7.6, 6.8), facecolor="white")
ax = fig.add_subplot(111, projection="3d", facecolor="white")
tri = Triangulation(x, y)
xt, yt = x[tri.triangles], y[tri.triangles]
max_edge = np.max(np.hypot(xt - np.roll(xt, 1, axis=1), yt - np.roll(yt, 1, axis=1)), axis=1)
tri.set_mask((max_edge > 1.35) | (np.mean(phi[tri.triangles], axis=1) < 0.21))

r_norm = np.clip(dist / 52.0, 0.0, 1.0)
hm = 0.16 + 0.22 * (1.0 - r_norm) * (0.4 + 0.6 * phi)
tri_h = np.mean(hm[tri.triangles], axis=1)
valid_h = tri_h[~tri.mask]
norm = plt.Normalize(vmin=float(np.percentile(valid_h, 3)), vmax=float(np.percentile(valid_h, 97)))

surf = ax.plot_trisurf(tri, thickness, cmap="plasma", norm=norm, linewidth=0.0, alpha=0.98)
surf.set_array(valid_h)
surf.set_facecolors(plt.cm.plasma(norm(valid_h)))
cbar = fig.colorbar(surf, ax=ax, shrink=0.58, pad=0.02)
cbar.set_label(r"Local QLL Thickness $h_{\mathrm{QLL}}$ (nm)")
ax.set_title(r"Fig. 3. Reconstructed 3D Dendrite Relief and QLL Distribution ($T = -15^\circ\mathrm{C}$)", fontsize=11)
ax.set_xlim(30, 150)
ax.set_ylim(25, 130)
ax.set_box_aspect((1, 1, 0.16))
ax.view_init(elev=58, azim=30)
ax.axis("off")
plt.tight_layout()
plt.savefig("Fig3_Dendrite_HQ.png", dpi=300, facecolor="white")
print("Saved Fig3_Dendrite_HQ.png")
