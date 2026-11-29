"""Addition (item 7, Book 1): the mean exit time as a backward-Kolmogorov PDE, gradient test case for Chapter 12
(figure ch12_exittime).

Model (the book's convention (12.1): noise variance D per unit time):
  dx = -grad V dt + sqrt(D) dW,  V(x, y) = x^4/4 - x^2/2 + y^2/2   (the Chapter 12 double well plus a harmonic y).
Mean time to reach the line x = 1 (through the right-hand minimum) from (x, y):
  F . grad T + (D/2) Laplacian T = -1,  T = 0 on x = 1,  dT/dn = 0 on the other edges of [-2.2, 1] x [-1.6, 1.6].
Checks: (i) the problem is separable, so T(x, y) = T1(x) exactly, with the 1-D quadrature formula
  T1(x0) = (2/D) int_{x0}^{1} e^{2V(z)/D} int_{-2.2}^{z} e^{-2V(w)/D} dw dz;
(ii) Eyring–Kramers in this convention:  T ~ (2 pi/|lambda_s|) sqrt(|det H_s| / det H_a) exp(2 Delta V / D);
(iii) 400 Euler–Maruyama Langevin runs per noise level.
FEM: P1 on a gmsh mesh refined at the minimum and the saddle; matrix = minus the transpose of the flux-corrected
Fokker–Planck matrix (scripts/simmcp/additions/fpfem.py), which keeps T >= 0 (discrete maximum principle).

Needs dolfinx (conda env simmcp):
  flock /tmp/figkit-sm.lock ~/anaconda3/envs/simmcp/bin/python scripts/statmech-neuro/figs/add07_exittime.py"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "simmcp" / "additions"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
import figkit as K
import fpfem as P

BOX = (-2.2, 1.0, -1.6, 1.6)
DS = [0.08, 0.10, 0.12, 0.16, 0.20]
DV = 0.25
PREF = 2 * np.pi / 1.0 * np.sqrt(1.0 / 2.0)      # |lambda_s| = 1, |det H_s| = 1, det H_a = 2


def V(x, y):
    return x ** 4 / 4 - x ** 2 / 2 + y ** 2 / 2


def T_exact_1d(D, xq):
    z = np.linspace(BOX[0], 1.0, 200001)
    inner = cumulative_trapezoid(np.exp(-2 * V(z, 0) / D), z, initial=0)
    g = np.exp(2 * V(z, 0) / D) * inner
    G = cumulative_trapezoid(g, z, initial=0)
    return (2 / D) * (G[-1] - np.interp(xq, z, G))


def fem(D, h=0.05):
    msh, _ = P.rect_mesh(BOX, h, spots=[(-1, 0, h / 3, 0.3, 1.0), (0, 0, h / 3, 0.3, 1.0)])
    fp = P.FP(msh, lambda X: [X[0] - X[0] ** 3, -X[1]], lambda X: [[D / 2, 0], [0, D / 2]])
    absorb = np.where(np.abs(fp.xy[:, 0] - 1.0) < 1e-9)[0]
    T = fp.exit_time(absorb)
    return fp, T


def langevin(D, n=400, dt=0.005, seed=1, tmax=2e5):
    rng = np.random.default_rng(seed)
    x = np.full(n, -1.0); y = np.zeros(n)
    t_exit = np.full(n, np.nan)
    alive = np.ones(n, bool)
    t, s = 0.0, np.sqrt(D * dt)
    while alive.any() and t < tmax:
        k = np.where(alive)[0]
        x[k] += (x[k] - x[k] ** 3) * dt + s * rng.standard_normal(len(k))
        y[k] += -y[k] * dt + s * rng.standard_normal(len(k))
        t += dt
        hit = k[x[k] >= 1.0]
        t_exit[hit] = t; alive[hit] = False
    return t_exit


def main():
    out = {}
    rows = []
    for D in DS:
        fp, T = fem(D)
        it = fp.on_grid
        Tm = float(it(T, np.array([-1.0]), np.array([0.0]))[0][0, 0])
        Tex = float(T_exact_1d(D, np.array([-1.0]))[0])
        Tek = PREF * np.exp(2 * DV / D)
        te = langevin(D)
        Tl, se = np.nanmean(te), np.nanstd(te) / np.sqrt(np.isfinite(te).sum())
        # separability check: spread of T across y at x = -1 and maximum error against the exact 1-D solution
        Tex_nodes = T_exact_1d(D, fp.xy[:, 0])
        err = np.abs(T - Tex_nodes).max() / Tex
        rows.append((D, Tm, Tex, Tek, Tl, se, err, T.min()))
        print(f"D = {D}: {len(T)} dofs; T(-1, 0): FEM {Tm:.2f}, exact 1-D {Tex:.2f}, Eyring–Kramers {Tek:.2f} "
              f"(ratio exact/EK {Tex / Tek:.3f}), Langevin {Tl:.1f} ± {se:.1f} ({np.isfinite(te).sum()} runs); "
              f"max |FEM - exact| / T = {err:.1e}; min T {T.min():.1e}")
        if D == 0.12:
            fp12, T12 = fp, T
    out["table"] = np.array(rows)

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ax = axs[0]
    xs = np.linspace(BOX[0], BOX[1], 321); ys = np.linspace(BOX[2], BOX[3], 321)
    Tg, _, _ = fp12.on_grid(T12, xs, ys)
    im = ax.imshow(Tg, origin="lower", extent=BOX, cmap="viridis", aspect="auto")
    XX, YY = np.meshgrid(xs, ys)
    ax.contour(XX, YY, V(XX, YY), levels=[-0.2, 0, 0.25, 0.75, 1.5], colors="white", linewidths=0.7, alpha=0.8)
    ax.plot([-1], [0], "o", color="white", mec=K.INK, ms=7)
    ax.plot([0], [0], "x", color="white", ms=8, mew=2)
    ax.axvline(1.0, color=K.ACC2, lw=3)
    ax.text(0.93, -1.5, "absorbing", color=K.ACC2, rotation=90, ha="right", va="bottom", fontsize=10, bbox=K.BOX)
    ax.text(-1, 0.42, "minimum", color="white", ha="center", fontsize=9)
    ax.text(0.03, -0.3, "saddle", color="white", ha="center", fontsize=9)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("$T(x, y)$")
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.set_title("mean exit time from every start ($D = 0.12$)")
    # cut along y = 0
    ax = axs[1]
    xc = np.linspace(BOX[0], 1, 400)
    Tc, _, _ = fp12.on_grid(T12, xc, np.array([0.0]))
    ax.plot(xc, Tc[0], color=K.ACC, lw=2.4, label="FEM, $y = 0$")
    Tc2, _, _ = fp12.on_grid(T12, xc, np.array([0.8]))
    ax.plot(xc, Tc2[0], color=K.ORANGE, lw=1.4, ls="--", label="FEM, $y = 0.8$")
    ax.plot(xc[::12], T_exact_1d(0.12, xc[::12]), "o", ms=3.5, color=K.INK, label="exact 1-D quadrature")
    ax.axhline(PREF * np.exp(2 * DV / 0.12), color=K.ACC2, lw=1.2, ls=":", label="Eyring–Kramers")
    ax.axvline(0, color=K.GREY, lw=0.8)
    ax.set_xlabel("start $x$"); ax.set_ylabel("$T$"); ax.legend(fontsize=8.5, loc="lower left")
    ax.set_title("a plateau over the well, a cliff at the saddle")
    # Arrhenius plot
    ax = axs[2]
    tab = out["table"]
    inv = 1 / tab[:, 0]
    ii = np.linspace(inv.min() * 0.95, inv.max() * 1.03, 50)
    ax.semilogy(ii, PREF * np.exp(2 * DV * ii), color=K.ACC2, lw=1.4, ls=":", label="Eyring–Kramers")
    ax.semilogy(inv, tab[:, 2], "-", color=K.INK, lw=1.0, label="exact 1-D")
    ax.semilogy(inv, tab[:, 1], "s", color=K.ACC, ms=7, mfc="none", mew=1.6, label="FEM")
    ax.errorbar(inv, tab[:, 4], yerr=2 * tab[:, 5], fmt="o", ms=4, color=K.ORANGE, label="Langevin (400 runs, ±2 s.e.)")
    ax.set_xlabel("$1/D$"); ax.set_ylabel("$T$ from the minimum")
    ax.set_title("Kramers' law: slope $2\\Delta V = 0.5$")
    ax.legend(fontsize=8.5, loc="upper left")
    out["xs"] = xs; out["ys"] = ys; out["T12"] = Tg.astype(np.float32)
    K.savedata("ch12_exittime", **out)
    fig.tight_layout()
    K.save(fig, "ch12_exittime", wide=True)


if __name__ == "__main__":
    main()
