"""Chapter 4 figures: Hopfield networks as spin systems (energy, attractors, temperature).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch04_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

N = 1000


def patterns(P, seed=0):
    rng = np.random.default_rng(seed)
    return np.where(rng.random((P, N)) < 0.5, 1, -1).astype(np.int64)


def recall():
    xi = patterns(5); J = S.hebb(xi.astype(float))
    rng = np.random.default_rng(1)
    res = []
    for flip, col in [(0.15, K.BLUE), (0.3, K.ACC2), (0.42, K.ORANGE)]:
        s = xi[0].copy(); s[rng.random(N) < flip] *= -1
        ov, en = S.glauber(J, s, 1e9, 12, 2, xi)
        res.append((flip, col, ov, en))
    K.savedata("ch04_recall", **{f"ov{k}": r[2] for k, r in enumerate(res)}, **{f"en{k}": r[3] for k, r in enumerate(res)})
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    for flip, col, ov, en in res:
        axs[0].plot(ov[:, 0], "o-", color=col, ms=4, lw=2, label=f"{int(flip * 100)}% of bits flipped")
        axs[1].plot(en, "o-", color=col, ms=4, lw=2)
    axs[0].set_xlabel("sweeps (each neuron updated once per sweep on average)"); axs[0].set_ylabel("overlap $m_1$ with the stored pattern")
    axs[0].legend(fontsize=9); axs[0].set_title("a corrupted cue is completed")
    axs[1].set_xlabel("sweeps"); axs[1].set_ylabel("energy per neuron $E/N$"); axs[1].set_title("while the energy only goes down")
    fig.tight_layout()
    K.save(fig, "ch04_recall", wide=True)


def landscape():
    """Mean-field free energy over the overlaps (m1, m2) with two patterns:
    f = (m1^2 + m2^2)/2 - T < ln 2 cosh(beta (m1 xi1 + m2 xi2)) >, averaged over the 4 bit combinations."""
    g = np.linspace(-1.3, 1.3, 241)
    M1, M2 = np.meshgrid(g, g)
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.3))
    store = {}
    for ax, T in zip(axs, [0.2, 0.6, 1.1]):
        b = 1 / T
        avg = 0
        for x1 in (1, -1):
            for x2 in (1, -1):
                avg = avg + 0.25 * np.log(2 * np.cosh(b * (M1 * x1 + M2 * x2)))
        f = 0.5 * (M1 ** 2 + M2 ** 2) - T * avg
        f -= f.min()
        store[f"T{T}"] = f
        ax.contourf(g, g, f, levels=30, cmap="Blues_r")
        ax.contour(g, g, f, levels=30, colors="w", linewidths=0.3)
        ax.set_aspect("equal"); ax.set_xlabel("overlap with pattern 1, $m_1$"); ax.set_title(f"$T = {T}$")
    axs[0].set_ylabel("overlap with pattern 2, $m_2$")
    axs[0].text(0.95, 0.0, "1", color="w", fontsize=12, ha="center", va="center")
    axs[0].text(0.0, 0.95, "2", color="w", fontsize=12, ha="center", va="center")
    K.savedata("ch04_landscape", g=g, **store)
    fig.suptitle("free energy over the overlaps with two stored patterns: four memory valleys at low $T$ (pattern 1, pattern 2 and their reversals), one valley at high $T$", fontsize=12)
    fig.tight_layout()
    K.save(fig, "ch04_landscape", wide=True)


def melting():
    """Retrieval overlap against temperature: m = tanh(beta m) (one pattern, low load) vs Glauber simulation."""
    xi = patterns(3); J = S.hebb(xi.astype(float))
    Ts = np.linspace(0.1, 1.4, 14); sim = []
    for k, T in enumerate(Ts):
        s = xi[0].copy()
        ov, _ = S.glauber(J, s, 1 / T, 60, 10 + k, xi)
        sim.append(ov[20:, 0].mean())
    Tt = np.linspace(0.02, 1.5, 300)
    th = [max(S.mean_field_m(1 / T, J=1.0, z=1)) for T in Tt]
    K.savedata("ch04_melting", Ts=Ts, sim=np.array(sim), Tt=Tt, th=np.array(th))
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.plot(Tt, th, color=K.INK, lw=2.2, label="mean field: $m = \\tanh(m/T)$")
    ax.plot(Ts, sim, "o", color=K.ACC2, ms=8, mec="k", label=f"Glauber simulation, $N = {N}$, 3 patterns")
    ax.set_xlabel("temperature (noise) $T$"); ax.set_ylabel("retrieval overlap $m_1$")
    ax.set_title("memories melt at $T = 1$"); ax.legend(fontsize=9)
    K.save(fig, "ch04_melting")


def basins():
    """Fraction of runs that retrieve the pattern against the initial overlap, for several loads P/N."""
    m0s = np.linspace(0.0, 0.8, 17)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    out = {}
    for P, col in [(10, K.BLUE), (60, K.ACC2), (120, K.ORANGE)]:
        xi = patterns(P, seed=P); J = S.hebb(xi.astype(float))
        rng = np.random.default_rng(P)
        succ = []
        for m0 in m0s:
            ok = 0
            for r in range(12):
                s = xi[0].copy(); s[rng.random(N) < (1 - m0) / 2] *= -1
                ov, _ = S.glauber(J, s, 1e9, 15, 100 * r + 1, xi[:1])
                ok += ov[-1, 0] > 0.9
            succ.append(ok / 12)
        out[f"P{P}"] = np.array(succ)
        ax.plot(m0s, succ, "o-", color=col, lw=2, ms=5, label=f"$P/N = {P / N:.2f}$")
    K.savedata("ch04_basins", m0s=m0s, **out)
    ax.set_xlabel("initial overlap $m_1(0)$"); ax.set_ylabel("fraction of runs ending at $m_1 > 0.9$")
    ax.set_title("basins shrink as more patterns are stored"); ax.legend(fontsize=9)
    K.save(fig, "ch04_basins")


if __name__ == "__main__":
    which = sys.argv[1:] or ["recall", "landscape", "melting", "basins"]
    for w in which:
        globals()[w]()
