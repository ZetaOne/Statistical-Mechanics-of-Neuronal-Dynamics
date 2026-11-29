"""Addition (item 6): detailed balance as a picture.  Stationary probability currents of two coupled units,
symmetric against antisymmetric couplings, for Chapter 11 (figure ch11_currents; data also used by a Chapter 3 slide).

(a, b) Linear (Ornstein–Uhlenbeck) case, analytic: dx = A x dt + sqrt(D) dW with A = -I + diag(phi') J (11.2),
       phi' = m(1 - m) = 1/4 at m = 1/2 (logistic, unit gain), J = [[0, g], [+-g, 0]], g = 3.2 so phi' g = 0.8,
       D = diag(2 m (1 - m)) = 1/2.  Stationary current J = A x p - (1/2) D grad p = (A + D C^-1 / 2) x p.
(c)    Nonlinear case with FEniCSx: two populations of N Glauber units (each unit updated at rate 1, active with
       probability phi(u), u_1 = g x_2 + h_1, u_2 = +-g x_1 + h_2, h chosen so that the mean field sits at 1/2),
       in the diffusion approximation: F_i = -x_i + phi(u_i), FP diffusion D_ii = [x_i + phi(u_i)(1 - 2 x_i)]/(2N),
       zero-flux edges of [0, 1]^2, P1 + algebraic flux correction (scripts/simmcp/additions/fpfem.py).
Checks printed: Lyapunov covariance (11.3); J = 0 iff A D = D A^T; FEM current divergence-free (equal flux through
four rays from the centre) and tending to the linear circulation g phi'/(2 pi) as N grows.

Needs dolfinx (conda env simmcp):
  flock /tmp/figkit-sm.lock ~/anaconda3/envs/simmcp/bin/python scripts/statmech-neuro/figs/add06_currents.py"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "simmcp" / "additions"))
import numpy as np
_trapz = getattr(np, "trapezoid", None) or np.trapz   # NumPy 2 renamed trapz
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import ufl
import figkit as K
import fpfem as P

G, PHI1 = 3.2, 0.25            # coupling and gain phi'(0) of the unit-gain logistic: phi' g = 0.8
Dn = 0.5                        # 2 m (1 - m) at m = 1/2
CLOUD = LinearSegmentedColormap.from_list("cloud", ["#ffffff", "#e3eff5", "#9cc3d9", "#4f8fbf", "#2f6db5", "#1d3a66"])


def linear(sign):
    Jm = np.array([[0, G], [sign * G, 0]])
    A = -np.eye(2) + PHI1 * Jm
    D = Dn * np.eye(2)
    C = P.lyapunov_gauss(A, D)
    Om = A + 0.5 * D @ np.linalg.inv(C)            # J = Om x p
    chi = -np.linalg.inv(A) * PHI1                   # (11.5) linearised: response of the mean to h
    return A, D, C, Om, chi


def ray_flux_linear(Om, C, e, n):
    """Flux of J = Om x p through the ray {r e, r > 0} in the direction n (p a centred Gaussian)."""
    a = e @ np.linalg.solve(C, e)
    return (n @ Om @ e) / (a * 2 * np.pi * np.sqrt(np.linalg.det(C)))


def phi(u):
    return 1 / (1 + np.exp(-u))


def nonlinear(sign, N, rounds=4, verbose=True, g=G):
    g1, g2 = g, sign * g
    h1, h2 = -g1 / 2, -g2 / 2

    def drift(X):
        p1 = 1 / (1 + ufl.exp(-(g1 * X[1] + h1))); p2 = 1 / (1 + ufl.exp(-(g2 * X[0] + h2)))
        return [-X[0] + p1, -X[1] + p2]

    def diff(X):
        p1 = 1 / (1 + ufl.exp(-(g1 * X[1] + h1))); p2 = 1 / (1 + ufl.exp(-(g2 * X[0] + h2)))
        return [[(X[0] + p1 * (1 - 2 * X[0])) / (2 * N), 0], [0, (X[1] + p2 * (1 - 2 * X[1])) / (2 * N)]]

    def Fn(x, y):
        return [-x + phi(g1 * y + h1), -y + phi(g2 * x + h2)]

    def Dd(x, y):                                     # diagonal of D and its divergence
        p1, p2 = phi(g1 * y + h1), phi(g2 * x + h2)
        return (x + p1 * (1 - 2 * x)) / (2 * N), (y + p2 * (1 - 2 * y)) / (2 * N), (1 - 2 * p1) / (2 * N), (1 - 2 * p2) / (2 * N)

    def Dmin(x, y):
        d1, d2, _, _ = Dd(x, y)
        return np.minimum(d1, d2)
    msh, _ = P.rect_mesh((0, 1, 0, 1), 0.04, spots=[(0.5, 0.5, 0.01 / np.sqrt(N / 10), 0.05, 0.4)])
    fp = P.adapt_fp(msh, drift, diff, Fn, Dmin, rounds=rounds, max_dofs=120_000, verbose=verbose)
    fp.Fn, fp.Dd = Fn, Dd
    return fp


def fem_current(fp, x, y):
    """J = F p - div(D p) at points, from the P1 density (linear interpolation and its gradient)."""
    import matplotlib.tri as mtri
    it = mtri.LinearTriInterpolator(fp.triangulation(), np.maximum(fp.p, 0))
    p = np.ma.filled(it(x, y), np.nan)
    gx, gy = [np.ma.filled(g, np.nan) for g in it.gradient(x, y)]
    F1, F2 = fp.Fn(x, y)
    d1, d2, dd1, dd2 = fp.Dd(x, y)
    return F1 * p - dd1 * p - d1 * gx, F2 * p - dd2 * p - d2 * gy, p


def fem_ray_fluxes(fp):
    """Flux through the four rays from (1/2, 1/2) to the edges, each counted clockwise."""
    r = np.linspace(0, 0.5, 4001)[1:-1]
    out = []
    for e, n in (((1, 0), (0, -1)), ((0, -1), (-1, 0)), ((-1, 0), (0, 1)), ((0, 1), (1, 0))):
        x, y = 0.5 + e[0] * r, 0.5 + e[1] * r
        J1, J2, _ = fem_current(fp, x, y)
        out.append(_trapz(J1 * n[0] + J2 * n[1], r))
    return np.array(out)


def main():
    out = {}
    print("linear (Ornstein–Uhlenbeck) case, A = -I + phi' J, D = 1/2:")
    for sign, name in ((1, "sym"), (-1, "asym")):
        A, D, C, Om, chi = linear(sign)
        res = A @ C + C @ A.T + D
        db = np.abs(A @ D - D @ A.T).max()
        fl = [ray_flux_linear(Om, C, np.array(e, float), np.array(n, float))
              for e, n in (((1, 0), (0, -1)), ((0, -1), (-1, 0)), ((-1, 0), (0, 1)), ((0, 1), (1, 0)))]
        print(f"  {name}: C = {C.round(4).tolist()}, Lyapunov residual {np.abs(res).max():.1e}; |AD - DA^T| = {db:.3f}; "
              f"current matrix A + D C^-1/2 = {Om.round(4).tolist()}; clockwise flux through rays {np.round(fl, 4)}")
        print(f"        response chi = {chi.round(4).tolist()};  covariance C = {C.round(4).tolist()}")
        out[f"C_{name}"] = C; out[f"Om_{name}"] = Om; out[f"chi_{name}"] = chi; out[f"A_{name}"] = A
    print(f"  linear circulation phi' g / (2 pi) = {PHI1 * G / (2 * np.pi):.4f}")

    print("nonlinear FEM (two populations of N Glauber units, diffusion approximation):")
    conv = []
    fps = {}
    for sign, name in ((-1, "asym"), (1, "sym")):
        for N in ((10, 100, 1000) if sign < 0 else (10,)):
            fp = nonlinear(sign, N, verbose=False)
            fl = fem_ray_fluxes(fp)
            w = fp.m * np.maximum(fp.p, 0)
            mu = w @ fp.xy
            C = np.einsum("n,ni,nj->ij", w, fp.xy - mu, fp.xy - mu)
            print(f"  {name}, N = {N}: {len(fp.p)} dofs, mass {fp.m @ fp.p:.10f}, min p / max p {fp.p.min() / fp.p.max():.1e}, "
                  f"residual {fp.residual:.1e}; mean ({mu[0]:.4f}, {mu[1]:.4f}); N C = {(N * C).round(4).tolist()}; "
                  f"clockwise ray fluxes {np.round(fl, 4)} (spread {np.ptp(fl) / np.abs(fl).mean():.1%})")
            conv.append((sign, N, *fl, N * C[0, 0], N * C[0, 1]))
            fps[(name, N)] = fp
    out["conv"] = np.array(conv)
    GS = 8.0                                          # strong coupling for panel (c): phi' g = 2
    fp = nonlinear(-1, 10, verbose=False, g=GS)
    fl = fem_ray_fluxes(fp)
    w = fp.m * np.maximum(fp.p, 0); mu = w @ fp.xy
    C = np.einsum("n,ni,nj->ij", w, fp.xy - mu, fp.xy - mu)
    Cl = P.lyapunov_gauss(-np.eye(2) + PHI1 * np.array([[0, GS], [-GS, 0]]), Dn * np.eye(2))
    kurt = (w @ ((fp.xy[:, 0] - mu[0]) ** 4)) / C[0, 0] ** 2
    print(f"  strong asym g = {GS}, N = 10: {len(fp.p)} dofs, min p / max p {fp.p.min() / fp.p.max():.1e}; N C = {(10 * C).round(4).tolist()} "
          f"(linear theory {Cl.round(4).tolist()}); kurtosis of x1 {kurt:.2f} (Gaussian 3); ray fluxes {np.round(fl, 4)} "
          f"(linear {PHI1 * GS / (2 * np.pi):.4f})")
    fps[("strong", 10)] = fp
    out["strong"] = np.array([GS, *fl, 10 * C[0, 0], Cl[0, 0], kurt])

    # ---------------------------------------------------------------- figure
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.6))
    L = 2.4                                           # half-width of the linear panels
    xs = np.linspace(-L, L, 241)
    XX, YY = np.meshgrid(xs, xs)
    for ax, name, title in ((axs[0], "sym", "symmetric coupling: no current"), (axs[1], "asym", "antisymmetric coupling: a whirlpool")):
        C, Om = out[f"C_{name}"], out[f"Om_{name}"]
        Ci = np.linalg.inv(C)
        Pp = np.exp(-0.5 * (Ci[0, 0] * XX ** 2 + 2 * Ci[0, 1] * XX * YY + Ci[1, 1] * YY ** 2)) / (2 * np.pi * np.sqrt(np.linalg.det(C)))
        ax.imshow(Pp, origin="lower", extent=(-L, L, -L, L), cmap=CLOUD)
        J1 = (Om[0, 0] * XX + Om[0, 1] * YY) * Pp; J2 = (Om[1, 0] * XX + Om[1, 1] * YY) * Pp
        # drift part of the current (A x p) in grey: diffusion cancels it exactly in (a), only partly in (b)
        A = out[f"A_{name}"]
        k = slice(None, None, 30)
        Fd1 = (A[0, 0] * XX + A[0, 1] * YY) * Pp; Fd2 = (A[1, 0] * XX + A[1, 1] * YY) * Pp
        ax.quiver(XX[k, k], YY[k, k], Fd1[k, k], Fd2[k, k], color=K.GREY, scale=1.2, width=0.005, zorder=3)
        sp = np.hypot(J1, J2)
        if sp.max() > 1e-9:
            ax.streamplot(xs, xs, J1, J2, color=K.ACC2, density=0.9, linewidth=0.6 + 2.6 * sp / sp.max(), arrowsize=1.1, zorder=4)
        else:
            ax.text(0, -1.38, "$\\vec J = A\\vec x\\,p - \\frac{1}{2}D\\nabla p = 0$ everywhere", ha="center", fontsize=10.5, color=K.ACC2, bbox=K.BOX)
        w, V = np.linalg.eigh(C)
        t = np.linspace(0, 2 * np.pi, 200)
        E2 = V @ (2 * np.sqrt(w)[:, None] * np.vstack([np.cos(t), np.sin(t)]))
        ax.plot(E2[0], E2[1], color=K.INK, lw=1.0, ls="--")
        Lp = L if name == "sym" else 1.3
        ax.set_xlim(-Lp, Lp); ax.set_ylim(-Lp, Lp); ax.set_aspect("equal")
        ax.set_xlabel("$\\delta x_1$"); ax.set_ylabel("$\\delta x_2$"); ax.set_title(title)
    axs[0].plot([], [], color=K.GREY, lw=2, label="drift current $A\\vec x\\,p$")
    axs[0].plot([], [], color=K.INK, lw=1, ls="--", label="$2\\sigma$ ellipse, (11.3)")
    axs[0].legend(fontsize=8.5, loc="upper left")
    axs[1].plot([], [], color=K.ACC2, lw=2, label="net current $\\vec J$")
    axs[1].legend(fontsize=8.5, loc="upper left")
    # nonlinear FEM, antisymmetric, N = 10
    fp = fps[("strong", 10)]
    gx = np.linspace(0, 1, 201)
    GX, GY = np.meshgrid(gx, gx)
    J1, J2, Pp = fem_current(fp, GX, GY)
    ax = axs[2]
    ax.imshow(Pp, origin="lower", extent=(0, 1, 0, 1), cmap=CLOUD)
    sp = np.hypot(J1, J2)
    ax.streamplot(gx, gx, J1, J2, color=K.ACC2, density=0.9, linewidth=0.6 + 2.6 * sp / np.nanmax(sp), arrowsize=1.1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("$x_1$ (fraction active)"); ax.set_ylabel("$x_2$")
    ax.set_title("nonlinear (FEM), $N = 10$, $\\phi' g = 2$: the whirlpool bends")
    out["fem_grid"] = gx; out["fem_p"] = Pp.astype(np.float32); out["fem_J1"] = J1.astype(np.float32); out["fem_J2"] = J2.astype(np.float32)
    K.savedata("ch11_currents", **out)
    fig.tight_layout()
    K.save(fig, "ch11_currents", wide=True)


if __name__ == "__main__":
    main()
