"""Addition 13 (SM ch13; WC ch20): avalanches as objects in space-time -- 2+1-D bond directed percolation.

Bond DP on the square lattice: a site (x, y) is active at time t+1 if at least one of its four neighbours
(x +- 1, y), (x, y +- 1) was active at time t AND the bond from that neighbour is open (probability p, drawn afresh
for every bond and every time step). Each run starts from a single active seed ("spreading" simulation).
Measured over many runs: survival P(t), mean number of active sites N(t) (averaged over all runs, dead ones count 0),
and mean squared spread R^2(t) of the survivors' active sites about the seed.
At p_c:  P ~ t^-delta,  N ~ t^theta,  R^2 ~ t^(2/z).

Step 1 locates p_c from the local slopes delta_eff(t) = -ln[P(t)/P(t/m)] / ln m (flat in t only at p_c);
step 2 fits the exponents at our p_c; step 3 stores one critical cluster (x, y, t) for the Blender voxel render
(add13_dp3d_blender.py) and places the render in a figure.

Run (project venv, Numba):
    flock /tmp/figkit-sm.lock .venv/bin/python scripts/statmech-neuro/figs/add13_dp3d.py [scan|exponents|cluster|figure]
The Blender render is made by
    ~/.local/bin/blender -b --python scripts/statmech-neuro/figs/add13_dp3d_blender.py -- <cluster.npz> <out.png>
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

SCRATCH = Path(os.environ.get("ADD_SCRATCH", str(Path(__file__).resolve().parents[3] / "sim-runs" / "agents" / "agentF")))
SCRATCH.mkdir(parents=True, exist_ok=True)
LIT_PC, LIT_DELTA, LIT_THETA, LIT_2Z = 0.2873, 0.451, 0.230, 2 / 1.766   # literature, compared only at the end


@nb.njit(cache=True)
def _one_chunk(p, tmax, ntr, L, seed, S, N, R2):
    np.random.seed(seed)
    mark = np.full(L * L, -1, np.int32)
    cur = np.empty(L * L, np.int32)
    nxt = np.empty(L * L, np.int32)
    c0 = (L // 2) * L + L // 2
    for tr in range(ntr):
        cur[0] = c0; nc = 1
        for t in range(tmax):
            S[t] += 1.0
            N[t] += nc
            r2 = 0.0
            for k in range(nc):
                dx = cur[k] // L - L // 2; dy = cur[k] % L - L // 2
                r2 += dx * dx + dy * dy
            R2[t] += r2
            nn = 0
            stamp = tr * tmax + t          # unique per (trial, step) within this chunk
            for k in range(nc):
                s = cur[k]
                x = s // L; y = s % L
                for d in range(4):
                    if np.random.random() < p:
                        if d == 0:
                            q = ((x + 1) % L) * L + y
                        elif d == 1:
                            q = ((x - 1 + L) % L) * L + y
                        elif d == 2:
                            q = x * L + (y + 1) % L
                        else:
                            q = x * L + (y - 1 + L) % L
                        if mark[q] != stamp:
                            mark[q] = stamp
                            nxt[nn] = q; nn += 1
            if nn == 0:
                break
            for k in range(nn):
                cur[k] = nxt[k]
            nc = nn
    return 0


@nb.njit(parallel=True, cache=True)
def spreading(p, tmax, ntrials, L, seed, nchunks):
    S = np.zeros((nchunks, tmax)); N = np.zeros((nchunks, tmax)); R2 = np.zeros((nchunks, tmax))
    per = ntrials // nchunks
    for c in nb.prange(nchunks):
        _one_chunk(p, tmax, per, L, seed + 7919 * c, S[c], N[c], R2[c])
    return S.sum(0), N.sum(0), R2.sum(0), per * nchunks


@nb.njit(cache=True)
def cluster(p, tmax, L, seed, maxsites):
    """one run from a single seed; returns all active (x, y, t) up to tmax and the final time reached"""
    np.random.seed(seed)
    mark = np.full(L * L, -1, np.int32)
    cur = np.empty(L * L, np.int32); nxt = np.empty(L * L, np.int32)
    out = np.empty((maxsites, 3), np.int32); no = 0
    cur[0] = (L // 2) * L + L // 2; nc = 1
    t = 0
    for t in range(tmax):
        for k in range(nc):
            if no < maxsites:
                out[no, 0] = cur[k] // L; out[no, 1] = cur[k] % L; out[no, 2] = t; no += 1
        nn = 0
        for k in range(nc):
            s = cur[k]; x = s // L; y = s % L
            for d in range(4):
                if np.random.random() < p:
                    if d == 0:
                        q = ((x + 1) % L) * L + y
                    elif d == 1:
                        q = ((x - 1 + L) % L) * L + y
                    elif d == 2:
                        q = x * L + (y + 1) % L
                    else:
                        q = x * L + (y - 1 + L) % L
                    if mark[q] != t:
                        mark[q] = t; nxt[nn] = q; nn += 1
        if nn == 0:
            return out[:no], t
        for k in range(nn):
            cur[k] = nxt[k]
        nc = nn
    return out[:no], t


def local_slope(t, y, m=4):
    """-d ln y / d ln t estimated between t/m and t"""
    t = np.asarray(t); out = np.full(len(t), np.nan)
    for i, ti in enumerate(t):
        j = int(ti / m)
        if j >= 1 and y[i] > 0 and y[j - 1] > 0:
            out[i] = np.log(y[i] / y[j - 1]) / np.log(ti / t[j - 1])
    return out


def run_set(ps, tmax, ntrials, tag, L=1024):
    nch = nb.config.NUMBA_NUM_THREADS * 2
    res = {}
    for p in ps:
        t0 = time.time()
        S, N, R2, n = spreading(p, tmax, ntrials, L, 12345, nch)
        res[p] = (S / n, N / n, np.where(S > 0, R2 / np.maximum(N, 1), 0.0), n)
        print(f"[{tag}] p = {p:.5f}: {n} runs, P(tmax) = {S[-1]/n:.3e}, N(tmax) = {N[-1]/n:.3f}  ({time.time()-t0:.0f} s)", flush=True)
    return res


def scan():
    """coarse then fine scan; saves the raw curves"""
    coarse = run_set([0.280, 0.284, 0.288, 0.292], 400, 100_000, "coarse")
    fine = run_set([0.2864, 0.2868, 0.2872, 0.2876, 0.2880], 1000, 400_000, "fine")
    t = np.arange(1, 1001)
    out = {"t": t}
    for p, (P, N, R2, n) in fine.items():
        out[f"P_{p:.4f}"] = P; out[f"N_{p:.4f}"] = N; out[f"R2_{p:.4f}"] = R2
        d = -local_slope(t, P); th = local_slope(t, N)        # local_slope is d ln P / d ln t (negative for P)
        print(f"  p = {p:.4f}: delta_eff at t = 125, 250, 500, 1000: {d[124]:.3f}, {d[249]:.3f}, {d[499]:.3f}, {d[999]:.3f};"
              f" theta_eff: {th[124]:.3f}, {th[249]:.3f}, {th[499]:.3f}, {th[999]:.3f}", flush=True)
    for p, (P, N, R2, n) in coarse.items():
        out[f"cP_{p:.4f}"] = P; out[f"cN_{p:.4f}"] = N
    np.savez_compressed(SCRATCH / "dp_scan.npz", **out)


def exponents(pc):
    """long run at our estimate of p_c; fits over 50 <= t <= tmax"""
    tmax, ntr = 2000, 1_000_000
    r = run_set([pc], tmax, ntr, "pc")[pc]
    P, N, R2, n = r
    t = np.arange(1, tmax + 1)
    sel = (t >= 50)
    fit = lambda y: np.polyfit(np.log(t[sel]), np.log(y[sel]), 1)[0]
    d, th, z2 = -fit(P), fit(N), fit(R2)
    # errors: spread of the fit over the two halves of the fitting window (log-spaced)
    halves = [(t >= 50) & (t < 320), (t >= 320)]
    def fit_on(y, s):
        return np.polyfit(np.log(t[s]), np.log(y[s]), 1)[0]
    dd = [-fit_on(P, s) for s in halves]; tt = [fit_on(N, s) for s in halves]; zz = [fit_on(R2, s) for s in halves]
    print(f"[exponents] p = {pc}: delta = {d:.3f} (halves {dd[0]:.3f}, {dd[1]:.3f}), theta = {th:.3f} "
          f"(halves {tt[0]:.3f}, {tt[1]:.3f}), 2/z = {z2:.3f} (halves {zz[0]:.3f}, {zz[1]:.3f})")
    print(f"[literature] p_c = {LIT_PC}, delta = {LIT_DELTA}, theta = {LIT_THETA}, 2/z = {LIT_2Z:.3f}")
    np.savez_compressed(SCRATCH / "dp_pc.npz", t=t, P=P, N=N, R2=R2, n=n, pc=pc, delta=d, theta=th, z2=z2,
                        dd=dd, tt=tt, zz=zz)


def get_cluster(pc, tmin=500, tmax=500, seed0=1):
    for s in range(seed0, seed0 + 200000):
        pts, tend = cluster(pc, tmax, 1024, s, 400000)
        if tend >= tmin - 1 and len(pts) < 400000:
            print(f"[cluster] seed {s}: survived to t = {tend}, {len(pts)} active sites")
            np.savez_compressed(SCRATCH / "dp_cluster.npz", pts=pts, p=pc, seed=s)
            return pts
    raise RuntimeError("no surviving cluster found")


def figure():
    sc = np.load(SCRATCH / "dp_scan.npz"); ex = np.load(SCRATCH / "dp_pc.npz")
    t = sc["t"]
    fine = sorted(float(k[2:]) for k in sc.files if k.startswith("P_"))
    pc = float(ex["pc"])
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.2))
    cols = [K.BLUE, K.ACC, K.ACC2, K.ORANGE, K.GREEN]
    ax = axs[0]
    for p, c in zip(fine, cols):
        d = -local_slope(t, sc[f"P_{p:.4f}"])                  # delta_eff = -d ln P / d ln t
        sel = t >= 40
        ax.plot(1 / t[sel], d[sel], color=c, lw=1.8, label=f"$p = {p:.4f}$")
    ax.set_xscale("log"); ax.set_xlabel("$1/t$"); ax.set_ylabel("local slope $\\delta_{\\rm eff}(t)$")
    ax.axhline(0.451, color=K.GREY, lw=1, ls=":", label="literature $\\delta = 0.451$")
    ax.set_ylim(0.2, 0.75)
    ax.set_title("locating $p_c$: the local slope is flat only at $p_c$")
    ax.legend(fontsize=8.3, loc="lower right")
    ax = axs[1]
    te = ex["t"]
    ax.loglog(te, ex["P"], color=K.ACC2, lw=2, label=f"survival $P(t)$, slope $-{float(ex['delta']):.3f}$")
    ax.loglog(te, ex["N"], color=K.BLUE, lw=2, label=f"active sites $N(t)$, slope ${float(ex['theta']):.3f}$")
    ax.loglog(te, ex["R2"] / 10, color=K.ORANGE, lw=2, label=f"spread $R^2(t)/10$, slope ${float(ex['z2']):.3f}$")
    ax.set_xlabel("time $t$"); ax.set_title(f"power laws at $p = {pc:.4f}$"); ax.legend(fontsize=8.3, loc="lower left")
    ax.set_ylim(1e-3, 3e3)
    ax = axs[2]
    for p, c in [(0.280, K.BLUE), (0.284, K.ACC), (0.288, K.ACC2), (0.292, K.ORANGE)]:
        key = f"cP_{p:.4f}"
        ax.loglog(np.arange(1, len(sc[key]) + 1), sc[key], color=c, lw=1.8, label=f"$p = {p:.3f}$")
    ax.loglog(te, ex["P"], color=K.INK, lw=1.2, ls="--", label=f"$p = {pc:.4f}$")
    ax.set_xlabel("time $t$"); ax.set_ylabel("survival probability $P(t)$")
    ax.set_title("off $p_c$: die out or survive"); ax.legend(fontsize=8.3, loc="lower left")
    fig.tight_layout()
    K.savedata("ch13_dp3d", t=t, te=te, P=ex["P"], N=ex["N"], R2=ex["R2"], pc=pc, delta=ex["delta"], theta=ex["theta"],
               z2=ex["z2"], **{k: sc[k] for k in sc.files if k.startswith(("P_", "cP_"))})
    K.save(fig, "ch13_dp3d", wide=True)


def render_figure(png):
    import matplotlib.image as mpimg
    cl = np.load(SCRATCH / "dp_cluster.npz")
    pts = cl["pts"]
    img = mpimg.imread(png)
    fig = plt.figure(figsize=(12.6, 5.4))
    ax = fig.add_axes([0.0, 0.0, 0.70, 1.0]); ax.imshow(img); ax.axis("off")
    ax.set_title(f"one avalanche at $p = {float(cl['p']):.4f}$: {len(pts):,} active sites over {pts[:,2].max()+1} steps".replace(",", " "),
                 fontsize=11)
    ax2 = fig.add_axes([0.76, 0.14, 0.22, 0.72])
    n_t = np.bincount(pts[:, 2])
    ax2.plot(np.arange(len(n_t)), n_t, color=K.ACC2, lw=1.2)
    ax2.set_xlabel("time $t$"); ax2.set_ylabel("active sites in this avalanche")
    ax2.set_title("its activity, layer by layer")
    K.savedata("ch13_dp3d_cluster", pts=pts, p=cl["p"])
    K.save(fig, "ch13_dp3d_render", wide=True, labels=False)


if __name__ == "__main__":
    which = sys.argv[1:] or ["scan"]
    for w in which:
        if w == "exponents":
            exponents(float(os.environ.get("PC", "0.2873")))
        elif w == "cluster":
            get_cluster(float(os.environ.get("PC", "0.2873")))
        elif w == "render_figure":
            render_figure(str(SCRATCH / "dp_render.png"))
        else:
            globals()[w]()
