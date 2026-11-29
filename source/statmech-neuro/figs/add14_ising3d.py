"""Addition 14 (SM ch02): mean field gets better as dimension grows -- Ising models in d = 2, 3, 4.

Wolff cluster Monte Carlo (Numba) on hypercubic L^d lattices with periodic boundaries, J = 1, k_B = 1.
The critical temperature of each d is located from the crossing of the Binder cumulant
    U_L(T) = 1 - <m^4> / (3 <m^2>^2)
for three sizes (it is size-independent at T_c, up to small corrections). Checks: d = 2 must give Onsager's
2/ln(1 + sqrt 2) = 2.2692; d = 3 is compared with the literature value 4.5115 only after it is measured.
Mean field predicts T_c = 2d (each spin has z = 2d neighbours); the Bethe approximation 2 / ln(z / (z - 2)).

A near-critical 3-D configuration (L = 48 at our T_c) is decomposed into Fortuin-Kasteleyn clusters (the clusters
Wolff flips; they are the critical objects) and the largest ones are rendered as voxels in Blender
(add14_ising3d_blender.py).

Run (project venv):
    flock /tmp/figkit-sm.lock .venv/bin/python scripts/statmech-neuro/figs/add14_ising3d.py [binder|config|figure|render_figure]
    ~/.local/bin/blender -b --python scripts/statmech-neuro/figs/add14_ising3d_blender.py -- <config.npz> <out.png>
"""
import sys
import os
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import numba as nb
import matplotlib.pyplot as plt
import figkit as K

SCRATCH = Path(os.environ.get("ADD_SCRATCH", "/tmp/claude-1000/-home-aiman-Documents-Jeevan-Claude-Manimation-Science/"
                              "7271c269-c555-4670-914e-dea27425785c/scratchpad/agentF"))
SCRATCH.mkdir(parents=True, exist_ok=True)
TC2 = 2 / np.log(1 + np.sqrt(2))
LIT = {3: 4.5115, 4: 6.680}             # literature (simple cubic; 4-D hypercubic), compared only at the end

GRIDS = {2: ([16, 32, 64, 128], np.linspace(2.23, 2.31, 9)),
         3: ([8, 16, 32], np.linspace(4.46, 4.56, 9)),
         4: ([6, 8, 10], np.linspace(6.60, 6.76, 9))}


def neighbours(L, d):
    N = L ** d
    idx = np.arange(N)
    coords = np.array(np.unravel_index(idx, (L,) * d)).T
    nb_ = np.empty((N, 2 * d), np.int64)
    for k in range(d):
        for s, sgn in enumerate((1, -1)):
            c = coords.copy(); c[:, k] = (c[:, k] + sgn) % L
            nb_[:, 2 * k + s] = np.ravel_multi_index(c.T, (L,) * d)
    return nb_


@nb.njit(cache=True)
def wolff_step(s, nbr, padd, stack, inc=0):
    N = s.shape[0]
    i = np.random.randint(N)
    s0 = s[i]
    s[i] = -s0
    stack[0] = i; top = 1; size = 1
    while top > 0:
        top -= 1
        j = stack[top]
        for k in range(nbr.shape[1]):
            q = nbr[j, k]
            if s[q] == s0 and np.random.random() < padd:
                s[q] = -s0
                stack[top] = q; top += 1; size += 1
    return size


@nb.njit(cache=True)
def run_T(nbr, T, nmeas, ntherm, seed):
    """Wolff updates; one measurement per ~N flipped spins. Returns |m| samples."""
    np.random.seed(seed)
    N = nbr.shape[0]
    s = np.ones(N, np.int8)
    for i in range(N):
        s[i] = 1 if np.random.random() < 0.5 else -1
    padd = 1.0 - np.exp(-2.0 / T)
    stack = np.empty(N, np.int64)
    inc = 0
    flipped = 0
    while flipped < ntherm * N:
        flipped += wolff_step(s, nbr, padd, stack, inc)
    ms = np.empty(nmeas)
    for k in range(nmeas):
        f = 0
        while f < N:
            f += wolff_step(s, nbr, padd, stack, inc)
        ms[k] = np.abs(np.sum(s.astype(np.int64))) / N
    return ms


@nb.njit(parallel=True, cache=True)
def run_grid(nbr, Ts, nmeas, ntherm, seed):
    out = np.empty((len(Ts), nmeas))
    for a in nb.prange(len(Ts)):
        out[a] = run_T(nbr, Ts[a], nmeas, ntherm, seed + 101 * a)
    return out


def binder(ms, nblock=20):
    """U from all samples, and per block (for error bars)"""
    m2, m4 = ms ** 2, ms ** 4
    U = 1 - m4.mean(-1) / (3 * m2.mean(-1) ** 2)
    b = ms.reshape(ms.shape[:-1] + (nblock, -1))
    Ub = 1 - (b ** 4).mean(-1) / (3 * ((b ** 2).mean(-1)) ** 2)
    return U, Ub


def crossing(Ts, Ua, Ub, deg=2):
    """crossing of two smooth fits U_a(T), U_b(T) inside the grid"""
    pa = np.polyfit(Ts, Ua, deg); pb = np.polyfit(Ts, Ub, deg)
    r = np.roots(pa - pb)
    r = r[np.isreal(r)].real
    r = r[(r >= Ts[0] - 0.02 * (Ts[-1] - Ts[0])) & (r <= Ts[-1] + 0.02 * (Ts[-1] - Ts[0]))]
    return r[0] if len(r) else np.nan


def binder_all():
    nmeas = int(os.environ.get("NMEAS", "40000"))
    res = {}
    dims = [int(x) for x in os.environ.get("DIMS", "2,3,4").split(",")]
    for d, (Ls, Ts) in GRIDS.items():
        if d not in dims:
            continue
        Us, Ubs = [], []
        for L in Ls:
            t0 = time.time()
            nbr = neighbours(L, d)
            ms = run_grid(nbr, Ts, nmeas, 200, 1000 * d + L)
            U, Ub = binder(ms)
            Us.append(U); Ubs.append(Ub)
            print(f"[d={d}] L = {L}: U = {np.round(U, 4)}  ({time.time()-t0:.0f} s)", flush=True)
        Us, Ubs = np.array(Us), np.array(Ubs)       # (nL, nT), (nL, nT, nblock)
        crosses = []
        for a, b in [(i, i + 1) for i in range(len(Ls) - 1)]:
            c = crossing(Ts, Us[a], Us[b])
            # jackknife over blocks
            nbk = Ubs.shape[-1]
            jk = []
            for k in range(nbk):
                keep = np.arange(nbk) != k
                ua = Ubs[a][:, keep].mean(-1); ub = Ubs[b][:, keep].mean(-1)
                jk.append(crossing(Ts, ua, ub))
            jk = np.array(jk)
            err = np.sqrt((nbk - 1) * np.nanvar(jk))
            crosses.append((c, err))
            print(f"[d={d}] crossing L = {Ls[a]} / {Ls[b]}: T = {c:.4f} +- {err:.4f}")
        res[d] = dict(Ls=np.array(Ls), Ts=Ts, U=Us, Uerr=Ubs.std(-1) / np.sqrt(Ubs.shape[-1] - 1),
                      cross=np.array(crosses))
    f = SCRATCH / "ising_binder.npz"
    old = dict(np.load(f)) if f.exists() else {}          # merge with dimensions run earlier
    old.update({f"d{d}_{k}": v for d, r in res.items() for k, v in r.items()})
    np.savez_compressed(f, **old)
    print(f"[check] Onsager 2-D T_c = {TC2:.4f}; literature 3-D {LIT[3]}, 4-D {LIT[4]}")


@nb.njit(cache=True)
def fk_labels(s, nbr, padd, seed):
    """Fortuin-Kasteleyn clusters: bond between equal neighbours with probability padd; union-find labels"""
    np.random.seed(seed)
    N = s.shape[0]
    par = np.arange(N)
    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]; a = par[a]
        return a
    for i in range(N):
        for k in range(0, nbr.shape[1], 2):          # each bond once (the + direction)
            q = nbr[i, k]
            if s[q] == s[i] and np.random.random() < padd:
                ra, rb = find(i), find(q)
                if ra != rb:
                    par[ra] = rb
    lab = np.empty(N, np.int64)
    for i in range(N):
        lab[i] = find(i)
    return lab


def config(T=None, L=48):
    T = T or float(np.load(SCRATCH / "ising_binder.npz")["d3_cross"][-1, 0])
    nbr = neighbours(L, 3)
    np.random.seed(0)
    s = np.ones(L ** 3, np.int8)
    padd = 1 - np.exp(-2 / T)
    stack = np.empty(L ** 3, np.int64)
    # equilibrate: Wolff from a random start
    s[:] = np.where(np.random.random(L ** 3) < 0.5, 1, -1)
    flipped = 0
    np.random.seed(3)
    while flipped < 400 * L ** 3:
        flipped += wolff_step(s, nbr, padd, stack, 0)
    lab = fk_labels(s, nbr, padd, 7)
    u, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    order = np.argsort(cnt)[::-1]
    rank = np.empty(len(u), np.int64); rank[order] = np.arange(len(u))
    r = rank[inv]
    print(f"[config] L = {L}, T = {T:.4f}: m = {s.mean():+.3f}; largest FK clusters: {cnt[order[:6]]} "
          f"(fraction of sites {cnt[order[0]]/L**3:.3f}); {len(u)} clusters")
    np.savez_compressed(SCRATCH / "ising_config.npz", s=s.reshape(L, L, L), rank=r.reshape(L, L, L),
                        sizes=cnt[order], T=T, L=L)


def figure():
    z = np.load(SCRATCH / "ising_binder.npz")
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    cols = [K.BLUE, K.ACC2, K.ORANGE, K.GREEN]
    for ax, d, true in [(axs[0], 2, TC2), (axs[1], 3, None)]:
        Ls, Ts, U, Ue, cr = z[f"d{d}_Ls"], z[f"d{d}_Ts"], z[f"d{d}_U"], z[f"d{d}_Uerr"], z[f"d{d}_cross"]
        tt = np.linspace(Ts[0], Ts[-1], 200)
        for L, u, ue, c in zip(Ls, U, Ue, cols):
            ax.errorbar(Ts, u, ue, fmt="o", ms=5, color=c, mec="k", mew=0.5, capsize=2, label=f"$L = {L}$")
            ax.plot(tt, np.polyval(np.polyfit(Ts, u, 2), tt), color=c, lw=1.4)
        Tc, e = cr[-1]
        ax.axvspan(Tc - e, Tc + e, color=K.GREY, alpha=0.25, lw=0)
        ax.axvline(Tc, color=K.INK, lw=1, ls="--")
        if true is not None:
            ax.axvline(true, color=K.ACC, lw=1.4, ls=":")
        ax.set_xlabel("temperature $T$"); ax.set_ylabel("Binder cumulant $U_L$")
        lab = "square lattice" if d == 2 else "simple cubic lattice"
        ax.set_title(f"{lab}: crossing at $T = {Tc:.3f} \\pm {e:.3f}$")
        ax.legend(fontsize=8.5, loc="lower left")
    axs[0].text(0.97, 0.95, f"dotted: Onsager {TC2:.4f}", transform=axs[0].transAxes, ha="right", va="top",
                fontsize=8.5, color=K.ACC, bbox=K.BOX)
    ax = axs[2]
    ds = np.array([2, 3, 4])
    meas = np.array([z[f"d{d}_cross"][-1, 0] for d in ds]); merr = np.array([z[f"d{d}_cross"][-1, 1] for d in ds])
    mf = 2 * ds; bethe = 2 / np.log(2 * ds / (2 * ds - 2))
    w = 0.26
    ax.bar(ds - w, meas / mf, w, color=K.ACC2, label="Monte Carlo $T_c$ (this figure)")
    ax.bar(ds, bethe / mf, w, color=K.ORANGE, label="Bethe approximation")
    ax.bar(ds + w, np.ones(3), w, color=K.GREY, label="mean field, $T_c = 2d$")
    for d, v, e in zip(ds, meas, merr):
        ax.text(d - w, v / (2 * d) + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, color=K.ACC2)
    ax.set_xticks(ds, [f"$d = {d}$\n$z = {2*d}$" for d in ds])
    ax.set_ylabel("$T_c \\,/\\, T_c^{\\rm MF}$"); ax.set_ylim(0, 1.32)
    ax.set_title("more neighbours: mean field gets closer")
    ax.legend(fontsize=8.3, loc="upper left", ncol=1)
    fig.tight_layout()
    K.savedata("ch02_ising3d", **{k: z[k] for k in z.files})
    K.save(fig, "ch02_ising3d", wide=True)
    print("[table] d, z, T_MF, T_Bethe, T_MC:")
    for d, v, e in zip(ds, meas, merr):
        print(f"   {d}  {2*d}  {2*d}  {2/np.log(d/(d-1)):.3f}  {v:.4f} +- {e:.4f}  ratio {v/(2*d):.3f}")


def render_figure(png=None):
    import matplotlib.image as mpimg
    png = png or str(SCRATCH / "ising_render.png")
    c = np.load(SCRATCH / "ising_config.npz")
    img = mpimg.imread(png)
    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    ax.imshow(img); ax.axis("off")
    sz = c["sizes"]
    L = int(c["L"])
    ax.set_title(f"$48^3$ spins at $T = {float(c['T']):.3f}$: the {6} largest Fortuin–Kasteleyn clusters "
                 f"({sz[0]:,}, {sz[1]:,}, {sz[2]:,}, ... sites)".replace(",", " "), fontsize=10.5)
    K.save(fig, "ch02_ising3d_render", wide=False, labels=False)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["binder_all"]:
        if w == "binder":
            binder_all()
        else:
            globals()[w]()
