"""Chapter 0 (primer) figures: free-energy landscapes (Landau / mean field), fluctuation-response (heat capacity
from energy fluctuations), and correlation functions near a critical point. 2-D Ising model by Metropolis (Numba).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch00_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

TC = 2 / np.log(1 + np.sqrt(2))


def landau():
    """Mean-field free energy per spin f(m) = -z J m^2/2 - h m - T s(m),  s(m) = entropy of mixing."""
    m = np.linspace(-0.999, 0.999, 800)
    s = -((1 + m) / 2 * np.log((1 + m) / 2) + (1 - m) / 2 * np.log((1 - m) / 2))
    z = 4
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 4.2))
    ax = axs[0]
    for T, col in [(5.0, K.BLUE), (4.0, K.ORANGE), (3.2, K.ACC2)]:
        f = -z * m ** 2 / 2 - T * s
        ax.plot(m, f - f.min(), color=col, lw=2.2, label=f"$T = {T:g}$" + ("  ($T_c$)" if T == 4 else ""))
    ax.set_ylim(-0.05, 0.6); ax.set_xlabel("order parameter $m$"); ax.set_ylabel("$f(m) - f_{\\min}$")
    ax.set_title("one valley above $T_c$, two below"); ax.legend(fontsize=9)
    ax = axs[1]
    T = 3.2
    for h, col in [(0.0, K.ACC2), (0.05, K.BLUE), (0.15, K.ORANGE)]:
        f = -z * m ** 2 / 2 - h * m - T * s
        ax.plot(m, f - f.min(), color=col, lw=2.2, label=f"$h = {h:g}$")
    ax.set_ylim(-0.05, 0.6); ax.set_xlabel("$m$"); ax.set_title("a field tilts the landscape"); ax.legend(fontsize=9)
    ax = axs[2]
    # Landau form with a negative quartic and a sixth-order term: a first-order transition
    for a, col, lab in [(0.55, K.BLUE, "$a = 0.55$: $m = 0$ wins"), (5 / 12, K.ORANGE, "$a = 5/12$: equal depths"), (0.3, K.ACC2, "$a = 0.3$: $m \\neq 0$ wins")]:
        f = a * m ** 2 - 1.0 * m ** 4 + 0.6 * m ** 6
        ax.plot(m, f, color=col, lw=2.2, label=lab)
    ax.axhline(0, color=K.GREY, lw=0.8)
    ax.set_xlabel("$m$"); ax.set_ylim(-0.06, 0.12); ax.set_title("first order: the order parameter jumps")
    ax.legend(fontsize=9)
    fig.tight_layout()
    K.save(fig, "ch00_landau", wide=True)


def fluctuation_response():
    """Heat capacity two ways: c = Var(E) N / T^2  and  c = d<E>/dT (numerical), 2-D Ising, L = 32."""
    L = 32
    Ts = np.linspace(1.4, 3.6, 23)
    Em, cfl = [], []
    for k, T in enumerate(Ts):
        s = np.ones((L, L), np.int8) if T < TC else np.where(np.random.default_rng(k).random((L, L)) < .5, 1, -1).astype(np.int8)
        mg, en = S.ising2d_metropolis_E(s, 1 / T, 1.0, 0.0, 6000, 30 + k)
        en = en[1000:]
        Em.append(en.mean()); cfl.append(L * L * en.var() / T ** 2)
    Em = np.array(Em); cfl = np.array(cfl)
    cder = np.gradient(Em, Ts)
    K.savedata("ch00_fdt", Ts=Ts, E=Em, c_fluct=cfl, c_deriv=cder)
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    axs[0].plot(Ts, Em, "o-", color=K.INK, ms=5, lw=1.6)
    axs[0].axvline(TC, color=K.GREY, ls="--", lw=1)
    axs[0].set_xlabel("temperature $T$"); axs[0].set_ylabel("mean energy per spin $\\langle E\\rangle/N$")
    axs[0].set_title("energy rises steeply near $T_c$")
    axs[1].plot(Ts, cfl, "o", color=K.ACC2, ms=7, mec="k", label="from fluctuations: $N\\,\\mathrm{Var}(E/N)/T^2$")
    axs[1].plot(Ts, cder, "-", color=K.BLUE, lw=2, label="from the response: $d\\langle E\\rangle/dT$")
    axs[1].axvline(TC, color=K.GREY, ls="--", lw=1)
    axs[1].set_xlabel("temperature $T$"); axs[1].set_ylabel("heat capacity per spin")
    axs[1].set_title("fluctuations = response"); axs[1].legend(fontsize=9)
    fig.tight_layout()
    K.save(fig, "ch00_fdt", wide=True)


def correlations():
    L = 128
    rmax = 40
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    out = {}
    for T, col in [(3.5, K.BLUE), (2.6, K.ORANGE), (TC, K.ACC2)]:
        Cs = []
        s = np.where(np.random.default_rng(1).random((L, L)) < .5, 1, -1).astype(np.int8)
        S.ising2d_metropolis(s, 1 / T, 1.0, 0.0, 1500, 4)
        for rep in range(25):
            S.ising2d_metropolis(s, 1 / T, 1.0, 0.0, 40, 10 + rep)
            Cs.append(S.correlation_function(s.astype(float), rmax))
        C = np.mean(Cs, 0); C /= C[0]
        out[f"T{T:.3f}"] = C
        r = np.arange(rmax)
        lab = f"$T = {T:.2f}$" + (" ($T_c$)" if abs(T - TC) < 1e-6 else "")
        ok = np.r_[True, np.cumprod(C[1:] > 5e-3).astype(bool)]      # stop at the noise floor
        rr, CC = r[ok][1:], C[ok][1:]
        axs[0].semilogy(rr, CC, "o-", color=col, ms=4, lw=1.4, label=lab)
        axs[1].loglog(rr, CC, "o-", color=col, ms=4, lw=1.4, label=lab)
    r = np.arange(1, rmax)
    axs[1].loglog(r, 0.9 * r ** (-0.25), "k--", lw=1.4, label="$r^{-1/4}$ (exact exponent)")
    axs[0].set_xlabel("distance $r$"); axs[0].set_ylabel("correlation $C(r)/C(0)$"); axs[0].legend(fontsize=9)
    axs[0].set_title("away from $T_c$: exponential decay (straight on log-lin)")
    axs[1].set_xlabel("distance $r$"); axs[1].legend(fontsize=9)
    axs[1].set_title("at $T_c$: a power law (straight on log-log)")
    K.savedata("ch00_corr", **out)
    fig.tight_layout()
    K.save(fig, "ch00_corr", wide=True)


if __name__ == "__main__":
    which = sys.argv[1:] or ["landau", "fluctuation_response", "correlations"]
    for w in which:
        globals()[w]()
