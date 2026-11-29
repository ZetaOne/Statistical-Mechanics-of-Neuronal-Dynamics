"""Addition (item 8, Book 1): free-energy landscapes rendered in Blender, with balls that follow computed trajectories.

(1) SM ch00: the mean-field Ising free energy (0.6), f(m; T) - f(0; T), as a surface over (m, T) for zJ = 4, h = 0.
    The valley floor is drawn from the roots of m = tanh(4m/T); balls follow the mean-field Glauber equation
    dm/dt = -m + tanh((zJ m + h)/T) (exactly downhill: its fixed points are the stationary points of f).
(2) SM ch04: the two-pattern Hopfield free energy (4.3) at a sequence of temperatures. Balls follow (a) the
    mean-field overlap equations dm_mu/dt = -m_mu + < xi_mu tanh(beta m.xi) > = -df/dm_mu, and (b) an asynchronous
    Glauber simulation of N = 4000 neurons storing 2 random patterns (overlaps recorded every N/20 updates).

Checks printed: (4.3) recomputed equals ch04_landscape.npz; valley positions = roots of m = tanh(m/T) (SM 4.4) and of
m = tanh(4m/T) (SM 2.4 with zJ = 4); curvature at the origin 1 - 1/T changes sign at T = 1 (melting); Landau
curvature f''(0) = T - 4 vanishes at T_c = 4.

Run:  flock /tmp/figkit-sm.lock .venv/bin/python scripts/statmech-neuro/figs/add08_landscapes.py [landau] [hopfield]
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts" / "simmcp" / "additions"))
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize
from numba import njit
import figkit as K
import blendrun as BR

OUT = K.DATA / "blender"
ZJ = 4.0
DECK_TS = [0.2, 0.4, 0.6, 0.8, 0.95, 1.1]       # temperature sequence for the deck (melting at T = 1)
BOOK_TS = [0.2, 0.6, 1.1]                       # the three panels of ch04_landscape
CUE = (0.22, 0.12)                              # starting overlaps (m1, m2) of the ball


# ------------------------------------------------------------------ shared rendering setup
LIGHT = dict(sun=[dict(rot=[40, 6, -35], strength=2.6, angle=10)],
             area=[dict(loc=[6, -8, 10], target=[0, 0, 0], power=700, size=10)])


def surface_mesh(X, Y, Z, cmap, vmin=None, vmax=None):
    nr, nc = Z.shape
    V = np.c_[X.ravel(), Y.ravel(), Z.ravel()]
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(nc - 1), indexing="ij")
    F = np.stack([i * nc + j, i * nc + j + 1, (i + 1) * nc + j + 1, (i + 1) * nc + j], -1).reshape(-1, 4)
    vmin = Z.min() if vmin is None else vmin
    vmax = Z.max() if vmax is None else vmax
    C = BR.cmap_lin(cmap, (Z.ravel() - vmin) / (vmax - vmin))
    return V, F, C


# ------------------------------------------------------------------ (1) Landau / mean-field Ising
def f_ising(m, T, h=0.0):
    s = -(1 + m) / 2 * np.log((1 + m) / 2) - (1 - m) / 2 * np.log((1 - m) / 2)
    return -ZJ / 2 * m ** 2 - h * m - T * s


def mstar(T, zj=ZJ):
    if T >= zj:
        return 0.0
    return brentq(lambda m: m - np.tanh(zj * m / T), 1e-9, 1.0)


def landau():
    ms = np.linspace(-0.97, 0.97, 241)
    Ts = np.linspace(2.0, 6.0, 161)
    M, TT = np.meshgrid(ms, Ts)
    Fz = f_ising(M, TT) - f_ising(0 * M, TT)               # subtract f(0; T): a constant per T, shape unchanged
    Fz = np.clip(Fz, -0.66, 0.62)                          # keep the scene compact: cut the steep walls; valleys and curves untouched
    # checks: minima of f on each T row vs tanh roots
    errs = []
    for T in (2.0, 2.5, 3.0, 3.5, 3.9):
        r = minimize(lambda x: f_ising(x[0], T), [0.5], bounds=[(1e-6, 0.999)], tol=1e-14)
        errs.append(abs(r.x[0] - mstar(T)))
    curv = [(f_ising(1e-4, T) + f_ising(-1e-4, T) - 2 * f_ising(0.0, T)) / 1e-8 for T in (3.5, 4.0, 4.5)]
    print(f"[check] Landau: max |argmin f - root of m = tanh(4m/T)| over T in 2..3.9 = {max(errs):.1e}")
    print(f"[check] Landau: f''(0) at T = 3.5, 4, 4.5 = {curv[0]:.4f}, {curv[1]:.4f}, {curv[2]:.4f}  (theory T - 4)")
    SX, SY, SZ = 4.0, 1.4, 3.0
    wx = lambda m: m * SX
    wy = lambda T: (T - 4.0) * SY
    wz = lambda fz: fz * SZ
    zmin = wz(Fz.min())
    V, F, C = surface_mesh(wx(M), wy(TT), wz(Fz), plt.get_cmap("Blues_r"), vmin=zmin, vmax=wz(0.25))
    A = dict(sv=V, sf=F, sc=C)
    # valley floor m*(T) (both branches) and the hilltop m = 0 for T < 4
    Tv = np.linspace(2.0, 6.0, 300)
    mv = np.array([mstar(T) for T in Tv])
    for sgn, key in ((1, "vp"), (-1, "vm")):
        A[key] = np.c_[wx(sgn * mv), wy(Tv), wz(f_ising(sgn * mv, Tv) - f_ising(0 * Tv, Tv)) + 0.03]
    # balls: mean-field Glauber relaxation at T = 2.5 (from m = 0.04) and at T = 5 (from m = 0.8)
    runs = {}
    for T, m0, key in ((2.5, 0.04, "b1"), (5.0, 0.8, "b2"), (2.5, -0.9, "b3")):
        sol = solve_ivp(lambda t, m: -m + np.tanh(ZJ * m / T), (0, 30), [m0], max_step=0.02, rtol=1e-10, atol=1e-12)
        m = sol.y[0]
        runs[key] = (sol.t, m, T)
        A[key] = np.c_[wx(m), np.full(len(m), wy(T)), wz(f_ising(m, T) - f_ising(0.0, T)) + 0.12]
        print(f"[check] ball at T = {T}: m(0) = {m0} -> m(30) = {m[-1]:.5f}; mean-field root {np.sign(m[-1]) * mstar(T):.5f};"
              f" f decreases along it: {np.all(np.diff(f_ising(m, T)) <= 1e-12)}")
    zf = zmin - 0.6
    A["axm"] = np.array([[wx(-1), wy(2) - 0.05, zf], [wx(1), wy(2) - 0.05, zf]])
    A["axT"] = np.array([[wx(1) + 0.05, wy(2), zf], [wx(1) + 0.05, wy(6), zf]])
    A["tc"] = np.c_[wx(np.linspace(-0.97, 0.97, 100)), np.full(100, wy(4.0)), wz(f_ising(np.linspace(-0.97, 0.97, 100), 4.0) - f_ising(0.0, 4.0)) + 0.02]
    A["tm"] = np.array([[wx(v), wy(2) - 0.05, zf] for v in (-1, 0, 1)])
    A["tT"] = np.array([[wx(1) + 0.05, wy(v), zf] for v in (2, 4, 6)])
    A["ends"] = np.array([A["b1"][-1], A["b2"][-1], A["b1"][0], A["b2"][0], A["b3"][-1]])
    mats = dict(surf=dict(vcol=True, rough=0.45), valley=dict(color=K.ACC2, rough=0.35), tc=dict(color=K.ORANGE, rough=0.4),
                ball=dict(color=K.ORANGE, rough=0.25), trail=dict(color="#333333", rough=0.4), axis=dict(color="#59626d", rough=0.6))
    spec = dict(render=dict(w=1500, h=1000, samples=32), camera=dict(loc=[-11.5, -12.5, 9.0], target=[0, 0.0, -0.9], lens=40),
                floor=zf - 0.01, materials=mats,
                meshes=[dict(name="surf", verts="sv", faces="sf", mat="surf", colors="sc")],
                tubes=[dict(name="vp", pts="vp", radius=0.04, mat="valley"), dict(name="vm", pts="vm", radius=0.04, mat="valley"),
                       dict(name="tc", pts="tc", radius=0.03, mat="tc"),
                       dict(name="t1", pts="b1", radius=0.025, mat="trail"), dict(name="t2", pts="b2", radius=0.025, mat="trail"),
                       dict(name="t3", pts="b3", radius=0.025, mat="trail"),
                       dict(name="axm", pts="axm", radius=0.015, mat="axis"), dict(name="axT", pts="axT", radius=0.015, mat="axis")],
                spheres=[dict(name="s1", at=A["b1"][-1].tolist(), radius=0.13, mat="ball"),
                         dict(name="s2", at=A["b2"][-1].tolist(), radius=0.13, mat="ball"),
                         dict(name="s3", at=A["b3"][-1].tolist(), radius=0.13, mat="ball")],
                anchors=dict(tm="tm", tT="tT", ends="ends", b1="b1", b2="b2", tcl="tc"), **LIGHT)
    img, anc = BR.render(spec, A, "ch00_landau3d")

    def comp(dark):
        bg = BR.DARK_BG if dark else BR.LIGHT_BG; ink = "#e8e8e8" if dark else K.INK
        x0, x1, y0, y1 = BR.crop_box(img, pad=70); off = np.array([x0, y0])
        fig, ax = plt.subplots(figsize=(7.4, 7.4 * (y1 - y0) / (x1 - x0)))
        fig.patch.set_facecolor(bg)
        ax.imshow(BR.over(img[y0:y1, x0:x1], bg), interpolation="lanczos"); ax.set_axis_off()
        for (x, y), l in zip(anc["tm"] - off, ("$-1$", "$0$", "$1$")):
            ax.text(x, y + 22, l, color=ink, fontsize=10, ha="center", va="top")
        for (x, y), l in zip(anc["tT"] - off, ("2", "$T_c = 4$", "6")):
            ax.text(x + 18, y, l, color=ink, fontsize=10, ha="left", va="center")
        tm = anc["tm"] - off; tT = anc["tT"] - off
        ax.text(tm[1, 0] + 60, tm[1, 1] + 120, "magnetisation $m$", color=ink, fontsize=12, ha="center")
        ax.text(tT[0, 0] + 90, tT[0, 1] + 70, "temperature $T$", color=ink, fontsize=12, ha="left")
        e = anc["ends"] - off
        ax.annotate("valley floor = root of\n$m = \\tanh(4m/T)$", xy=e[0], xytext=(e[0][0] + 80, e[0][1] - 230), color=K.ACC2 if not dark else "#e0559a",
                    fontsize=10.5, arrowprops=dict(arrowstyle="-", color=K.ACC2 if not dark else "#e0559a", lw=0.8))
        ax.annotate("$T = 5$: rolls back to $m = 0$", xy=e[1], xytext=(e[1][0] - 330, e[1][1] - 190), color=ink, fontsize=10.5,
                    arrowprops=dict(arrowstyle="-", color=ink, lw=0.8))
        tc = anc["tcl"] - off
        ax.annotate("$T = T_c$: flat bottom", xy=tc[70], xytext=(tc[70][0] - 760, tc[70][1] + 150), color=K.ORANGE, fontsize=10.5,
                    arrowprops=dict(arrowstyle="-", color=K.ORANGE, lw=0.8))
        return fig
    fig = comp(False)
    fig.axes[0].set_title("the mean-field free energy (0.6) over $(m, T)$: one valley splits into two at $T_c$")
    K.save(fig, "ch00_landau3d")
    OUT.mkdir(parents=True, exist_ok=True)
    fig = comp(True); fig.savefig(OUT / "ch00_landau3d_dark.png", dpi=170, facecolor=BR.DARK_BG, bbox_inches="tight", pad_inches=0.05); plt.close(fig)
    BR.save_png(BR.over(img, BR.DARK_BG), OUT / "ch00_landau3d_dark_raw.png")
    K.savedata("ch00_landau3d", b1_px=anc["b1"], b2_px=anc["b2"], img_hw=np.array(img.shape[:2]),
               t1=runs["b1"][0], m1=runs["b1"][1], t2=runs["b2"][0], m2=runs["b2"][1])


# ------------------------------------------------------------------ (2) Hopfield, two patterns
def f_hop(M1, M2, T):
    b = 1 / T
    avg = 0
    for x1 in (1, -1):
        for x2 in (1, -1):
            avg = avg + 0.25 * np.log(2 * np.cosh(b * (M1 * x1 + M2 * x2)))
    return 0.5 * (M1 ** 2 + M2 ** 2) - T * avg


def grad_flow(m, T):
    b = 1 / T
    out = -np.array(m, float)
    for x1 in (1, -1):
        for x2 in (1, -1):
            t = np.tanh(b * (m[0] * x1 + m[1] * x2))
            out += 0.25 * np.array([x1 * t, x2 * t])
    return out


@njit(cache=True)
def glauber_fine(xi, beta, sweeps, rec, seed, s):
    """Asynchronous Glauber dynamics with Hebbian couplings from xi (P, N), computed through the overlaps
    (h_i = sum_mu xi_mu_i m_mu - P/N s_i), recording the overlaps every `rec` single-spin updates."""
    np.random.seed(seed)
    P, N = xi.shape
    m = np.zeros(P)
    for mu in range(P):
        m[mu] = (xi[mu] * s).sum() / N
    nrec = sweeps * N // rec + 1
    out = np.empty((nrec, P)); out[0] = m
    k = 1
    for step in range(sweeps * N):
        i = np.random.randint(N)
        h = 0.0
        for mu in range(P):
            h += xi[mu, i] * m[mu]
        h -= P / N * s[i]                       # J_ii = 0
        new = 1 if np.random.random() < 1.0 / (1.0 + np.exp(-2.0 * beta * h)) else -1
        if new != s[i]:
            for mu in range(P):
                m[mu] += xi[mu, i] * (new - s[i]) / N
            s[i] = new
        if (step + 1) % rec == 0 and k < nrec:
            out[k] = m; k += 1
    return out


def cue_state(xi, m1, m2, rng):
    """A +-1 state with overlaps close to (m1, m2) with the two patterns: per bit-combination class choose
    the probability of agreeing with pattern 1 so that the class averages give (m1, m2)."""
    P, N = xi.shape
    s = np.empty(N, np.int64)
    for a in (1, -1):
        for b in (1, -1):
            idx = np.where((xi[0] == a) & (xi[1] == b))[0]
            mean = np.clip(a * m1 + b * m2, -0.999, 0.999)      # mean of s in this class (exact for the 4-class average)
            s[idx] = np.where(rng.random(len(idx)) < (1 + mean) / 2, 1, -1)
    return s


def hopfield():
    g = np.linspace(-1.3, 1.3, 241)
    M1, M2 = np.meshgrid(g, g)
    ref = K.loaddata("ch04_landscape")
    for T in BOOK_TS:
        f = f_hop(M1, M2, T); f -= f.min()
        print(f"[check] (4.3) recomputed vs ch04_landscape.npz at T = {T}: max diff {np.abs(f - ref[f'T{T}']).max():.1e}")
    for T in (0.2, 0.6, 0.95):
        ms = brentq(lambda m: m - np.tanh(m / T), 1e-9, 1.0)
        r = minimize(lambda x: f_hop(x[0], x[1], T), [0.6, 0.05], tol=1e-14, method="Nelder-Mead",
                     options=dict(xatol=1e-12, fatol=1e-15, maxiter=4000))
        print(f"[check] T = {T}: valley of (4.3) at ({r.x[0]:.6f}, {r.x[1]:.1e}); root of m = tanh(m/T): {ms:.6f}")
    for T in (0.9, 1.0, 1.1):
        h = 1e-4
        c = (f_hop(h, 0.0, T) + f_hop(-h, 0.0, T) - 2 * f_hop(0.0, 0.0, T)) / h ** 2
        print(f"[check] curvature of (4.3) at the origin, T = {T}: {c:.5f} (theory 1 - 1/T = {1 - 1 / T:.5f})")
    # balls
    N = 4000
    rng = np.random.default_rng(7)
    xi = np.where(rng.random((2, N)) < 0.5, 1, -1).astype(np.int64)
    runs = {}
    for k, T in enumerate(DECK_TS):
        sol = solve_ivp(lambda t, m: grad_flow(m, T), (0, 30), list(CUE), max_step=0.02, rtol=1e-9, atol=1e-11)
        s = cue_state(xi, *CUE, np.random.default_rng(100 + k))
        sim = glauber_fine(xi, 1 / T, 30, N // 20, 11 + k, s.copy())
        tsim = np.arange(len(sim)) / 20
        mf_end = sol.y[:, -1]
        ms = brentq(lambda m: m - np.tanh(m / T), 1e-9, 1.0) if T < 1 else 0.0
        runs[T] = (sol.t, sol.y.T, tsim, sim)
        fd = f_hop(sol.y[0], sol.y[1], T)
        print(f"[check] T = {T}: mean-field ball ends at ({mf_end[0]:.4f}, {mf_end[1]:.4f}) (valley m* = {ms:.4f});"
              f" Glauber N = {N} ends at ({sim[-20:, 0].mean():.3f}, {sim[-20:, 1].mean():.3f}); f monotone: {np.all(np.diff(fd) <= 1e-12)}")
    K.savedata("ch04_landscape3d", Ts=np.array(DECK_TS), cue=np.array(CUE),
               **{f"mf_t_{T}": runs[T][0] for T in DECK_TS}, **{f"mf_m_{T}": runs[T][1] for T in DECK_TS},
               **{f"sim_t_{T}": runs[T][2] for T in DECK_TS}, **{f"sim_m_{T}": runs[T][3] for T in DECK_TS})
    # renders: one per temperature; common height scale so the valleys visibly fill in
    SXY, SZ = 3.0, 9.0
    gg = np.linspace(-1.25, 1.25, 181)
    G1, G2 = np.meshgrid(gg, gg)
    fmax = 0.0
    surfs = {}
    for T in DECK_TS:
        f = f_hop(G1, G2, T) - f_hop(0.0, 0.0, T)
        surfs[T] = f
    lo = min(s.min() for s in surfs.values())
    hi = 0.45
    imgs, ancs = {}, {}
    for T in DECK_TS:
        f = np.minimum(surfs[T], hi)
        V, F, C = surface_mesh(G1 * SXY, G2 * SXY, f * SZ, plt.get_cmap("Blues_r"), vmin=lo * SZ, vmax=hi * SZ)
        tm, mm, ts_, sm = runs[T]
        A = dict(sv=V, sf=F, sc=C)
        A["mf"] = np.c_[mm * SXY, (f_hop(mm[:, 0], mm[:, 1], T) - f_hop(0.0, 0.0, T)) * SZ + 0.07]
        A["sim"] = np.c_[sm * SXY, (f_hop(sm[:, 0], sm[:, 1], T) - f_hop(0.0, 0.0, T)) * SZ + 0.07]
        ball = A["mf"][-1] + np.array([0, 0, 0.12])
        zf = lo * SZ - 0.5
        A["tick"] = np.array([[SXY * 1.25, 0, zf], [0, SXY * 1.25, zf], [-SXY * 1.25, 0, zf], [0, -SXY * 1.25, zf],
                              [SXY, 0, (f_hop(1.0, 0.0, T) - f_hop(0.0, 0.0, T)) * SZ], ball])
        A["start"] = A["mf"][:1]
        mats = dict(surf=dict(vcol=True, rough=0.45), mf=dict(color=K.ACC2, rough=0.35), sim=dict(color="#333333", rough=0.4),
                    ball=dict(color=K.ORANGE, rough=0.25), cue=dict(color="#ffffff", rough=0.3))
        spec = dict(render=dict(w=1200, h=950, samples=32), camera=dict(loc=[-7.5, -9.0, 9.5], target=[0, 0, -0.8], lens=42),
                    floor=zf, materials=mats, meshes=[dict(name="surf", verts="sv", faces="sf", mat="surf", colors="sc")],
                    tubes=[dict(name="mf", pts="mf", radius=0.04, mat="mf"), dict(name="sim", pts="sim", radius=0.022, mat="sim")],
                    spheres=[dict(name="ball", at=ball.tolist(), radius=0.15, mat="ball"),
                             dict(name="cue", at=(A["mf"][0] + np.array([0, 0, 0.06])).tolist(), radius=0.07, mat="cue")],
                    anchors=dict(tick="tick", mf="mf", sim="sim"), **LIGHT)
        imgs[T], ancs[T] = BR.render(spec, A, f"ch04_land_T{T}")
    OUT.mkdir(parents=True, exist_ok=True)
    # common crop over all temperatures
    boxes = np.array([BR.crop_box(imgs[T], pad=40) for T in DECK_TS])
    x0, y0 = boxes[:, 0].min(), boxes[:, 2].min(); x1, y1 = boxes[:, 1].max(), boxes[:, 3].max()
    off = np.array([x0, y0])

    def label(ax, T, ink, dark):
        a = ancs[T]["tick"] - off
        ax.text(*a[0], "pattern 1", color=ink, fontsize=10, ha="left", va="center")
        ax.text(*a[1], "pattern 2", color=ink, fontsize=10, ha="left", va="bottom")
        ax.text(*a[2], "reversed 1", color=ink, fontsize=9, ha="right", va="center")
        ax.text(0.03, 0.97, f"$T = {T}$", transform=ax.transAxes, color=ink, fontsize=14, va="top")
    for T in DECK_TS:
        fig, ax = plt.subplots(figsize=(6.4, 6.4 * (y1 - y0) / (x1 - x0)))
        fig.patch.set_facecolor(BR.DARK_BG)
        ax.imshow(BR.over(imgs[T][y0:y1, x0:x1], BR.DARK_BG), interpolation="lanczos"); ax.set_axis_off()
        label(ax, T, "#e8e8e8", True)
        fig.savefig(OUT / f"ch04_landscape3d_T{T}_dark.png", dpi=170, facecolor=BR.DARK_BG, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        BR.save_png(BR.over(imgs[T], BR.DARK_BG), OUT / f"ch04_landscape3d_T{T}_dark_raw.png")
    K.savedata("ch04_landscape3d_px", Ts=np.array(DECK_TS), img_hw=np.array(imgs[DECK_TS[0]].shape[:2]),
               **{f"mf_px_{T}": ancs[T]["mf"] for T in DECK_TS}, **{f"sim_px_{T}": ancs[T]["sim"] for T in DECK_TS})
    # book figure: three rendered panels + the overlap traces of the balls
    fig = plt.figure(figsize=(13.0, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1])
    for k, T in enumerate(BOOK_TS):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(BR.over(imgs[T][y0:y1, x0:x1]), interpolation="lanczos"); ax.set_axis_off()
        ax.set_title(f"$T = {T}$" + (": four valleys" if T < 0.5 else (": shallower valleys" if T < 1 else ": one valley (memory melted)")))
        label(ax, T, K.INK, False)
        ax.texts[-1].set_visible(False)
    ax = fig.add_subplot(gs[1, :2])
    cols = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(DECK_TS)))
    for c, T in zip(cols, DECK_TS):
        tm, mm, ts_, sm = runs[T]
        ax.plot(ts_, sm[:, 0], color=c, lw=0.9, alpha=0.8)
        ax.plot(tm, mm[:, 0], "--", color=c, lw=1.8, label=f"$T = {T}$")
        if T < 1:
            ax.plot(30.6, brentq(lambda m: m - np.tanh(m / T), 1e-9, 1.0), "<", color=c, ms=7, clip_on=False)
    ax.set_xlim(0, 31); ax.set_xlabel("time (sweeps)"); ax.set_ylabel("overlap with pattern 1, $m_1$")
    ax.set_title(f"the ball's path: Glauber, $N = {N}$ (solid) and mean-field descent (dashed); triangles: roots of $m = \\tanh(m/T)$")
    ax.legend(fontsize=8.5, ncol=3, loc="center right")
    ax = fig.add_subplot(gs[1, 2])
    Tt = np.linspace(0.05, 1.4, 300)
    ax.plot(Tt, [brentq(lambda m: m - np.tanh(m / T), 1e-9, 1.0) if T < 1 else 0 for T in Tt], color=K.INK, lw=2, label="valley position $m^*(T)$")
    ax.plot(DECK_TS, [runs[T][3][-40:, 0].mean() for T in DECK_TS], "o", color=K.ACC2, mec="k", label="where the Glauber ball settles")
    ax.set_xlabel("temperature $T$"); ax.set_ylabel("$m_1$ at rest"); ax.set_title("the valleys merge at $T = 1$")
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    K.save(fig, "ch04_landscape3d", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["landau", "hopfield"]
    for w in which:
        globals()[w]()
