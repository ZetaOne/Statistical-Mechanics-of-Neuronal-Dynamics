"""Chapter 2 figures: probability, entropy, the Boltzmann distribution and the Ising model.
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch02_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

TC = 2 / np.log(1 + np.sqrt(2))          # Onsager's critical temperature (J = 1, k_B = 1): 2.269


def boltzmann():
    E = np.arange(0, 8)
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    ax = axs[0]
    for T, col in [(0.3, K.BLUE), (1.0, K.ACC2), (3.0, K.ORANGE), (30.0, K.GREY)]:
        p = np.exp(-E / T); p /= p.sum()
        ax.plot(E, p, "o-", color=col, lw=2, ms=6, label=f"$T = {T:g}$")
    ax.set_xlabel("energy level $E$"); ax.set_ylabel("probability $p(E) \\propto e^{-E/T}$"); ax.legend(fontsize=9)
    ax.set_title("cold: the lowest state wins; hot: all states equal")
    ax = axs[1]
    Ts = np.logspace(-1.3, 1.6, 200)
    Em, Sm = [], []
    for T in Ts:
        p = np.exp(-E / T); p /= p.sum()
        Em.append((p * E).sum()); Sm.append(-(p * np.log(p + 1e-300)).sum())
    ax.semilogx(Ts, Sm, color=K.ACC2, lw=2.2, label="entropy $S$")
    ax.semilogx(Ts, np.array(Em) / E.max() * np.log(len(E)), color=K.BLUE, lw=2.2, ls="--", label="mean energy (scaled)")
    ax.axhline(np.log(len(E)), color=K.GREY, lw=0.8, ls=":")
    ax.text(0.06, np.log(len(E)) + 0.05, "$\\ln 8$: all states equally likely", fontsize=9, color=K.GREY)
    ax.set_xlabel("temperature $T$"); ax.legend(fontsize=9, loc="center right"); ax.set_title("raising $T$ trades energy for entropy")
    fig.tight_layout()
    K.save(fig, "ch02_boltzmann", wide=True)


def mean_field():
    """Mean-field Ising: m = tanh(beta z J m), the pitchfork, and the 2-D lattice (Monte Carlo) vs Onsager."""
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    ax = axs[0]
    m = np.linspace(-1.2, 1.2, 400)
    ax.plot(m, m, "k--", lw=1.2, label="$m$")
    for bz, col in [(0.6, K.BLUE), (1.0, K.ORANGE), (1.8, K.ACC2)]:
        ax.plot(m, np.tanh(bz * m), color=col, lw=2.2, label=f"$\\tanh({bz}\\,m)$")
        for r in S.mean_field_m(bz / 4, J=1, z=4):
            st = (bz * (1 - np.tanh(bz * r) ** 2) < 1)
            ax.plot(r, r, "o", ms=8, mfc=col if st else "white", mec=col, zorder=5)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_xlabel("$m$"); ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("self-consistency: crossings are solutions")
    ax = axs[1]
    Tmf = np.linspace(0.2, 6, 400)
    mp = [max(S.mean_field_m(1 / T, J=1, z=4)) for T in Tmf]
    ax.plot(Tmf, mp, color=K.ACC2, lw=2.2, label="mean field ($T_c = 4$)")
    ax.plot(Tmf, -np.array(mp), color=K.ACC2, lw=2.2)
    ax.plot(Tmf[Tmf < 4], 0 * Tmf[Tmf < 4], "--", color=K.ACC2, lw=1.2)
    To = np.linspace(0.2, TC - 1e-4, 300)
    mo = (1 - np.sinh(2 / To) ** -4) ** 0.125
    ax.plot(To, mo, color=K.INK, lw=2.2, label="exact 2-D lattice ($T_c = 2.27$)")
    ax.plot([TC, 6], [0, 0], color=K.INK, lw=2.2)
    # Monte Carlo on a 48x48 lattice
    L = 48; Ts = np.linspace(1.0, 4.0, 16); mc, chi = [], []
    for k, T in enumerate(Ts):
        s = np.ones((L, L), np.int8)
        mags = S.ising2d_metropolis(s, 1 / T, 1.0, 0.0, 3000, 11 + k)[500:]
        mc.append(np.abs(mags).mean()); chi.append(L * L * (np.mean(mags ** 2) - np.abs(mags).mean() ** 2) / T)
    ax.plot(Ts, mc, "o", color=K.BLUE, ms=6, mec="k", label="Monte Carlo, $48^2$ spins")
    ax.set_xlabel("temperature $T$"); ax.set_ylabel("magnetisation $|m|$"); ax.legend(fontsize=8.5)
    ax.set_title("order below $T_c$, disorder above"); ax.set_ylim(-1.05, 1.05)
    ax = axs[2]
    ax.plot(Ts, chi, "o-", color=K.ORANGE, ms=6, mec="k", lw=1.6)
    ax.axvline(TC, color=K.GREY, ls="--", lw=1)
    ax.set_xlabel("temperature $T$"); ax.set_ylabel("susceptibility $\\chi = N\\,\\mathrm{Var}(m)/T$")
    ax.set_title("response peaks at the critical point")
    K.savedata("ch02_mf", Ts=Ts, mc=np.array(mc), chi=np.array(chi))
    fig.tight_layout()
    K.save(fig, "ch02_meanfield", wide=True)


def snapshots():
    L = 160
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.4))
    snaps = {}
    for ax, T, ttl in zip(axs, [1.6, TC, 3.5], ["$T = 1.6$: ordered, small islands", "$T = T_c = 2.27$: clusters of all sizes",
                                             "$T = 3.5$: disordered"]):
        rng = np.random.default_rng(3)
        s = np.where(rng.random((L, L)) < 0.5, 1, -1).astype(np.int8) if T > 2 else np.ones((L, L), np.int8)
        S.ising2d_metropolis(s, 1 / T, 1.0, 0.0, 2500, 5)
        snaps[f"T{T:.2f}"] = s.copy()
        ax.imshow(s, cmap="Greys", interpolation="nearest"); ax.set_title(ttl); ax.axis("off")
    K.savedata("ch02_snaps", **snaps)
    fig.tight_layout()
    K.save(fig, "ch02_snapshots", wide=True)


def noisy_neuron():
    """Glauber dynamics: a spin (neuron) in local field h flips to +1 with probability 1/(1+exp(-2 beta h)).
    Temperature turns a hard threshold into a sigmoid gain function."""
    h = np.linspace(-3, 3, 400)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.plot(h, (h > 0).astype(float), color=K.INK, lw=2.4, label="$T = 0$: a hard threshold")
    for T, col in [(0.3, K.BLUE), (1.0, K.ACC2), (3.0, K.ORANGE)]:
        ax.plot(h, 1 / (1 + np.exp(-2 * h / T)), color=col, lw=2.2, label=f"$T = {T:g}$")
    ax.set_xlabel("input to the neuron (local field $h$)"); ax.set_ylabel("probability of being active")
    ax.set_title("noise (temperature) turns a threshold into a sigmoid"); ax.legend(fontsize=9)
    K.save(fig, "ch02_noisyneuron")


if __name__ == "__main__":
    which = sys.argv[1:] or ["boltzmann", "mean_field", "snapshots", "noisy_neuron"]
    for w in which:
        globals()[w]()
