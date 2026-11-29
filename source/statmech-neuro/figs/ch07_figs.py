"""Chapter 7 figures: population density for leaky integrate-and-fire neurons, transfer functions,
self-consistent mean field, and asynchronous vs oscillatory inhibitory networks (after Brunel & Hakim 1999).
Units: membrane time constant tau = 1 (think 20 ms), threshold 1, reset 0.
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch07_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
import sm_lib as S
import figkit as K

AI = dict(J=0.005, mu=1.0, sigma=0.5)
SI = dict(J=0.1, mu=6.0, sigma=0.2)
NET = dict(N=2000, C=200, tau=1.0, vth=1.0, vr=0.0, tref=0.1, delay=0.1)


def density():
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    V = np.linspace(-1.0, 1.0, 300)
    out = {}
    for ax, (mu, sig) in zip(axs, [(0.8, 0.3), (1.3, 0.2)]):
        counts, Vf = S.lif_population(20000, mu, sig, 1.0, 1.0, 0.0, 8.0, 0.001, 3)
        P, nu = S.lif_density(V, mu, sig)
        rate_sim = counts[3000:].sum() / (20000 * 5.0)
        ax.hist(Vf, bins=60, range=(-1, 1), density=True, color=K.BLUE, alpha=0.45, label="20 000 neurons (simulation)")
        ax.plot(V, P, color=K.INK, lw=2.2, label="Fokker–Planck stationary density")
        ax.axvline(1, color=K.ORANGE, ls="--", lw=1.2); ax.axvline(0, color=K.GREY, ls=":", lw=1)
        ax.set_xlabel("membrane potential $V$"); ax.set_ylabel("density $P(V)$")
        regime = "noise-driven" if mu < 1 else "mean-driven"
        ax.set_title(f"$\\mu = {mu}$, $\\sigma = {sig}$ ({regime}): rate {nu:.3f} (theory), {rate_sim:.3f} (sim.)", fontsize=10.5)
        ax.legend(fontsize=8.5, loc="upper left")
        out[f"mu{mu}"] = P
    K.savedata("ch07_density", V=V, **out)
    fig.tight_layout()
    K.save(fig, "ch07_density", wide=True)


def transfer():
    mus = np.linspace(0.2, 2.0, 80)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    store = {}
    ax.plot(mus, np.where(mus > 1, 1 / np.log(np.maximum(mus, 1 + 1e-9) / np.maximum(mus - 1, 1e-12)), 0), color=K.INK, lw=2.2,
            label="no noise: $1/\\ln\\frac{\\mu}{\\mu-1}$")
    for sig, col in [(0.1, K.BLUE), (0.3, K.ACC2), (0.6, K.ORANGE)]:
        r = [S.siegert(m, sig) for m in mus]
        store[f"s{sig}"] = np.array(r)
        ax.plot(mus, r, color=col, lw=2, label=f"$\\sigma = {sig}$ (Siegert)")
        ms = mus[::10]
        sim = [S.lif_population(4000, m, sig, 1.0, 1.0, 0.0, 6.0, 0.001, 9)[0][1000:].sum() / (4000 * 5.0) for m in ms]
        ax.plot(ms, sim, "o", color=col, mec="k", ms=6)
    ax.axvline(1, color=K.GREY, ls=":", lw=1)
    ax.set_xlabel("mean input $\\mu$ (threshold at 1)"); ax.set_ylabel("firing rate (per membrane time constant)")
    ax.set_title("noise turns the threshold into a smooth gain"); ax.legend(fontsize=8.5)
    K.savedata("ch07_transfer", mus=mus, **store)
    K.save(fig, "ch07_transfer")


def self_consistent(J, mu, sigma, C=NET["C"], tref=NET["tref"]):
    """Mean field for the inhibitory network: nu = phi(mu - C J nu, sqrt(sigma^2 + C J^2 nu))  (tau = 1)."""
    f = lambda nu: S.siegert(mu - C * J * nu, np.sqrt(sigma ** 2 + C * J ** 2 * nu), tref=tref) - nu
    return brentq(f, 1e-6, 1 / tref - 1e-3)


def network():
    res = {}
    for name, p in [("AI", AI), ("SI", SI)]:
        st, si, r = S.lif_inhibitory_network(NET["N"], NET["C"], p["J"], p["mu"], p["sigma"], NET["tau"], NET["vth"], NET["vr"],
                                             NET["tref"], NET["delay"], 12.0, 0.005, 2)
        res[name] = (st, si, r)
    nu_mf = self_consistent(**AI)
    K.savedata("ch07_network", **{f"{k}_t": v[0] for k, v in res.items()}, **{f"{k}_i": v[1] for k, v in res.items()},
               **{f"{k}_r": v[2] for k, v in res.items()}, nu_mf=nu_mf)
    fig, axs = plt.subplots(2, 2, figsize=(12.0, 6.2), gridspec_kw={"height_ratios": [1.4, 1]}, sharex=True)
    for col, (name, ttl) in enumerate([("AI", "weak coupling, strong noise: asynchronous"), ("SI", "strong inhibition with delay: fast oscillation")]):
        st, si, r = res[name]
        sel = (st > 8) & (st < 10) & (si < 400)
        axs[0, col].plot(st[sel], si[sel], "|", ms=2, color=K.INK, mew=0.6)
        axs[0, col].set_ylabel("neuron"); axs[0, col].set_title(ttl)
        t = np.arange(len(r)) * 0.005
        b = r.reshape(-1, 4).mean(1); tb = t.reshape(-1, 4).mean(1)
        s2 = (tb > 8) & (tb < 10)
        axs[1, col].plot(tb[s2], b[s2], color=K.ACC2, lw=1.2)
        axs[1, col].set_xlabel("time (membrane time constants)"); axs[1, col].set_ylabel("population rate")
        mean_rate = r[400:].mean()
        axs[1, col].axhline(mean_rate, color=K.GREY, ls="--", lw=1)
        print(name, "mean rate", mean_rate)
    axs[1, 0].text(8.05, axs[1, 0].get_ylim()[1] * 0.9, f"mean field: {nu_mf:.3f}", fontsize=9, color=K.INK)
    fig.tight_layout()
    K.save(fig, "ch07_network", wide=True)
    print("self-consistent mean-field rate (AI):", nu_mf)


if __name__ == "__main__":
    which = sys.argv[1:] or ["density", "transfer", "network"]
    for w in which:
        globals()[w]()
