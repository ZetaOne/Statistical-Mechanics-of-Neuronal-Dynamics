"""Chapter 13 figures: criticality and neuronal avalanches. Branching processes (s^{-3/2}, T^{-2}), avalanches in a
stochastic network, directed percolation (absorbing-state transition), and subsampling.
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch13_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

PC = 0.644700


def logbins(x, nb=30):
    edges = np.unique(np.logspace(0, np.log10(x.max() + 1), nb).astype(int))
    h, e = np.histogram(x, edges)
    w = np.diff(e)
    c = np.sqrt(e[:-1] * e[1:])
    ok = h > 0
    return c[ok], (h / w / len(x))[ok]


def branching():
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.2), gridspec_kw={"width_ratios": [1, 1.2, 1.2]})
    ax = axs[0]
    for sig, col in [(0.9, K.BLUE), (1.0, K.ACC2), (1.1, K.ORANGE)]:
        for seed in range(1000):                     # show a cascade that survives a while (most die at once)
            rng = np.random.default_rng(seed); gens = [1]
            for _ in range(30):
                gens.append(rng.poisson(sig * gens[-1]) if gens[-1] > 0 else 0)
            if gens[10] > 0:
                break
        ax.plot(gens, "o-", color=col, lw=1.6, ms=3.5, label=f"$\\sigma = {sig}$")
    ax.set_yscale("symlog", linthresh=1); ax.set_xlabel("generation"); ax.set_ylabel("active units")
    ax.set_title("one long cascade each"); ax.legend(fontsize=9)
    out = {}
    for sig, col in [(0.9, K.BLUE), (1.0, K.ACC2), (1.1, K.ORANGE)]:
        cap = 10 ** 6 if sig <= 1 else 3000          # supercritical avalanches can grow forever: cap them early
        s, d = S.branching_avalanches(sig, 400000 if sig <= 1 else 50000, cap, 3)
        keep = s < cap
        s, d = s[keep], d[keep]
        cs, ps = logbins(s); cd, pd = logbins(d)
        axs[1].loglog(cs, ps, "o", ms=4, color=col, label=f"$\\sigma = {sig}$")
        axs[2].loglog(cd, pd, "o", ms=4, color=col, label=f"$\\sigma = {sig}$")
        out[f"s{sig}"] = np.c_[cs, ps]; out[f"d{sig}"] = np.c_[cd, pd]
    xs = np.logspace(0, 5, 50); xd = np.logspace(0, 3, 50)
    axs[1].loglog(xs, 0.4 * xs ** -1.5, "k--", lw=1.4, label="$s^{-3/2}$")
    c1 = out["d1.0"]; a = np.median(c1[(c1[:, 0] > 20) & (c1[:, 0] < 300), 1] * c1[(c1[:, 0] > 20) & (c1[:, 0] < 300), 0] ** 2)
    xd = np.logspace(0.5, 3.5, 50)
    axs[2].loglog(xd, a * xd ** -2.0, "k--", lw=1.4, label="$T^{-2}$")
    axs[1].set_xlabel("avalanche size $s$"); axs[1].set_ylabel("$P(s)$"); axs[1].legend(fontsize=9); axs[1].set_title("sizes: a power law only at $\\sigma = 1$")
    axs[2].set_xlabel("duration $T$ (generations)"); axs[2].set_ylabel("$P(T)$"); axs[2].legend(fontsize=9); axs[2].set_title("durations")
    axs[1].set_ylim(1e-11, 1); axs[2].set_ylim(1e-8, 1)
    K.savedata("ch13_branching", **out)
    fig.tight_layout()
    K.save(fig, "ch13_branching", wide=True)


def network():
    fig, axs = plt.subplots(2, 3, figsize=(13.4, 6.2), gridspec_kw={"height_ratios": [1, 1.1]})
    out = {}
    for col, (sig, ttl) in enumerate([(0.8, "subcritical"), (1.0, "critical"), (1.05, "supercritical")]):
        c, r = S.network_activity(10000, 100, sig, {0.8: 200000, 1.0: 60000}.get(sig, 3000), 2e-6, 5)
        ax = axs[0, col]
        seg = slice(20000, 21500) if sig <= 1 else slice(1500, 3000)
        ax.plot(np.arange(1500), c[seg], color=K.ACC2 if sig == 1 else (K.BLUE if sig < 1 else K.ORANGE), lw=0.9)
        ax.set_title(f"$\\sigma = {sig}$: {ttl}"); ax.set_xlabel("time step"); ax.set_ylabel("active neurons")
        sz, du = S.avalanches_from_counts(c)
        out[f"c{sig}"] = c[seg]
        if len(sz) > 20:
            cs, ps = logbins(sz)
            axs[1, col].loglog(cs, ps, "o", ms=4, color=K.INK)
            xs = np.logspace(0, np.log10(max(sz.max(), 10)), 30)
            axs[1, col].loglog(xs, ps[0] * xs ** -1.5, "k--", lw=1.2, label="$s^{-3/2}$")
            axs[1, col].legend(fontsize=9)
        else:
            axs[1, col].text(0.5, 0.5, "activity never stops:\nno separate avalanches", transform=axs[1, col].transAxes, ha="center", va="center", fontsize=12)
            axs[1, col].axis("off"); continue
        axs[1, col].set_xlabel("avalanche size $s$"); axs[1, col].set_ylabel("$P(s)$")
    K.savedata("ch13_network", **out)
    fig.suptitle("a network of 10 000 stochastic neurons, each exciting 100 others with total branching ratio $\\sigma$", fontsize=12)
    fig.tight_layout()
    K.save(fig, "ch13_network", wide=True)


def percolation():
    fig, axs = plt.subplots(1, 4, figsize=(14.0, 4.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.4]})
    out = {}
    for ax, p, ttl in zip(axs[:3], [0.62, PC, 0.68], ["$p < p_c$: dies out", "$p = p_c$: fractal", "$p > p_c$: survives"]):
        dn, pic = S.directed_percolation_1d(400, p, 400, 7, init_all=False)
        ax.imshow(pic, cmap="Greys", aspect="auto", interpolation="nearest")
        ax.set_title(ttl); ax.set_xlabel("position"); ax.set_ylabel("time")
        out[f"p{p}"] = pic
    ax = axs[3]
    for p, col in [(0.62, K.BLUE), (PC, K.ACC2), (0.67, K.ORANGE)]:
        dn, _ = S.directed_percolation_1d(20000, p, 5000, 3)
        t = np.arange(1, len(dn) + 1)
        ax.loglog(t, dn, color=col, lw=1.8, label=f"$p = {p:.4f}$")
    tt = np.logspace(0.5, 3.7, 50)
    ax.loglog(tt, 0.85 * tt ** -0.1595, "k--", lw=1.4, label="$t^{-0.16}$ (DP exponent)")
    ax.set_ylim(1e-3, 1.1); ax.set_xlabel("time"); ax.set_ylabel("density of active sites"); ax.legend(fontsize=8.5)
    ax.set_title("absorbing-state transition")
    K.savedata("ch13_dp", **out)
    fig.tight_layout()
    K.save(fig, "ch13_percolation", wide=True)


def subsampling():
    c, _ = S.network_activity(10000, 100, 1.0, 60000, 2e-6, 9)
    # full: counts; subsampled: each active neuron recorded with probability f
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    out = {}
    for f, col in [(1.0, K.INK), (0.1, K.BLUE), (0.01, K.ORANGE)]:
        cs = rng.binomial(c, f)
        sz, _ = S.avalanches_from_counts(cs)
        x, y = logbins(sz)
        ax.loglog(x, y, "o-", ms=4, lw=1, color=col, label=f"record {int(f * 100)}% of neurons")
        out[f"f{f}"] = np.c_[x, y]
    xs = np.logspace(0, 4, 30)
    ax.loglog(xs, 0.3 * xs ** -1.5, "k--", lw=1.2, label="$s^{-3/2}$")
    ax.set_xlabel("observed avalanche size"); ax.set_ylabel("$P(s)$"); ax.legend(fontsize=9)
    ax.set_title("subsampling bends the distribution (Priesemann et al.)")
    K.savedata("ch13_subsampling", **out)
    K.save(fig, "ch13_subsampling")


if __name__ == "__main__":
    which = sys.argv[1:] or ["branching", "network", "percolation", "subsampling"]
    for w in which:
        globals()[w]()
