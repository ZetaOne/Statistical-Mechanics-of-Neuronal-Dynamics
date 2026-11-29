"""Chapter 3 figures: random processes (master equation, Langevin / Ornstein-Uhlenbeck, Fokker-Planck,
noisy integrate-and-fire neuron).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch03_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

A, B = 1.0, 2.0          # two-state neuron: off -> on at rate A, on -> off at rate B


def master():
    T, dt = 6.0, 0.01
    t = np.arange(int(T / dt)) * dt
    runs = np.array([S.gillespie_two_state(1, A, B, T, 0, dt, s) for s in range(2000)])
    exact = A / (A + B) * (1 - np.exp(-(A + B) * t))
    K.savedata("ch03_master", t=t, runs=runs[:6], mean=runs.mean(0), exact=exact)
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axs[0]
    for k, col in enumerate([K.BLUE, K.ACC2, K.ORANGE, K.INK]):
        ax.step(t, runs[k] + 1.4 * k, where="post", color=col, lw=1.4)
    ax.set_yticks([0.5 + 1.4 * k for k in range(4)]); ax.set_yticklabels([f"neuron {k + 1}" for k in range(4)])
    ax.set_xlabel("time"); ax.set_title("single neurons: random switching (on = up)")
    ax = axs[1]
    ax.plot(t, runs.mean(0), color=K.ACC2, lw=2, label="fraction on, 2000 neurons (Gillespie)")
    ax.plot(t, exact, "k--", lw=1.6, label="master equation (exact)")
    ax.set_xlabel("time"); ax.set_ylabel("$P_{\\rm on}(t)$"); ax.legend(fontsize=8.5, loc="lower right")
    ax.set_title("the probability obeys a smooth equation"); ax.set_ylim(0, 0.45)
    fig.tight_layout()
    K.save(fig, "ch03_master", wide=True)


def ou():
    """Ornstein-Uhlenbeck in XPPAUT: trajectories, and histograms against the Fokker-Planck Gaussian."""
    k, D, x0 = 1.0, 0.5, 2.0
    m = S.load("ou", k=k, d=D)
    paths = []
    for seed in range(400):
        m.set(x=x0)
        m.set(**{"seed": seed}) if False else None
        tr = m.run(total=8, dt=0.005)
        paths.append(np.asarray(tr["x"]))
    t = np.asarray(tr.t)
    P = np.array(paths)
    K.savedata("ch03_ou", t=t[::10], paths=P[:, ::10])
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    for p in P[:25]:
        ax.plot(t, p, color=K.GREY, lw=0.6, alpha=0.7)
    mean = x0 * np.exp(-k * t); sd = np.sqrt(D / (2 * k) * (1 - np.exp(-2 * k * t)))
    ax.plot(t, mean, color=K.ACC2, lw=2.4, label="mean $x_0e^{-kt}$")
    ax.fill_between(t, mean - 2 * sd, mean + 2 * sd, color=K.ACC2, alpha=0.15, label="$\\pm 2$ s.d. (Fokker–Planck)")
    ax.set_xlabel("time"); ax.set_ylabel("$x$"); ax.legend(fontsize=9); ax.set_title("drift pulls in, noise spreads out")
    ax = axs[1]
    for tt, col in [(0.25, K.BLUE), (1.0, K.ORANGE), (6.0, K.ACC2)]:
        j = np.searchsorted(t, tt)
        ax.hist(P[:, j], bins=30, density=True, color=col, alpha=0.35)
        xs = np.linspace(-2, 3.5, 300)
        mu, s2 = x0 * np.exp(-k * tt), D / (2 * k) * (1 - np.exp(-2 * k * tt))
        ax.plot(xs, np.exp(-(xs - mu) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2), color=col, lw=2, label=f"$t = {tt:g}$")
    ax.set_xlabel("$x$"); ax.set_ylabel("density $p(x, t)$"); ax.legend(fontsize=9)
    ax.set_title("400 runs (XPPAUT) vs the Gaussian")
    fig.tight_layout()
    K.save(fig, "ch03_ou", wide=True)
    print("var at t=6:", P[:, np.searchsorted(t, 6)].var(), "theory", D / (2 * k))


def fp_gif():
    k, D, x0 = 1.0, 0.5, 2.0
    xs = np.linspace(-2, 3.5, 400)
    ts = np.r_[np.linspace(0.02, 3, 60), np.full(10, 3)]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ln, = ax.plot([], [], color=K.ACC2, lw=2.4)
    fill = [ax.fill_between(xs, 0, 0 * xs, color=K.ACC2, alpha=0.2)]
    lab = ax.text(0.03, 0.95, "", transform=ax.transAxes, va="top", fontsize=11, bbox=K.BOX)
    ax.axvline(0, color=K.GREY, lw=0.8, ls=":")
    ax.set_xlim(-2, 3.5); ax.set_ylim(0, 2.2); ax.set_xlabel("$x$"); ax.set_ylabel("$p(x, t)$")
    ax.set_title("the Fokker–Planck equation moves and spreads the density")

    def upd(f):
        tt = ts[f]
        mu, s2 = x0 * np.exp(-k * tt), D / (2 * k) * (1 - np.exp(-2 * k * tt))
        y = np.exp(-(xs - mu) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
        ln.set_data(xs, y)
        fill[0].remove(); fill[0] = ax.fill_between(xs, 0, y, color=K.ACC2, alpha=0.2)
        lab.set_text(f"$t = {tt:.2f}$")
    K.save_gif(fig, upd, len(ts), "ch03_fpgif", fps=12)


def lif():
    """Noisy leaky integrate-and-fire neuron (XPPAUT): voltage trace, interspike intervals, voltage density."""
    m = S.load("lif_noise", extra="@ maxstor=2100000\n", mu=0.8, sigma=0.3)
    tr = m.run(total=2000, dt=0.001)
    t = np.asarray(tr.t); v = np.asarray(tr["v"])
    resets = np.where(np.diff(v) < -0.5)[0]
    isi = np.diff(t[resets])
    K.savedata("ch03_lif", t=t[:20000:5], v=v[:20000:5], isi=isi)
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.9), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axs[0]
    sel = t < 20
    ax.plot(t[sel], v[sel], color=K.INK, lw=0.9)
    ax.axhline(1, color=K.ORANGE, ls="--", lw=1.2); ax.text(0.2, 1.03, "threshold", color=K.ORANGE, fontsize=9)
    ax.axhline(0.8, color=K.GREY, ls=":", lw=1); ax.text(0.2, 0.83, "mean input $\\mu$ (below threshold)", color=K.GREY, fontsize=9)
    ax.set_xlabel("time (membrane time constants)"); ax.set_ylabel("$V$"); ax.set_title("noise drives a sub-threshold neuron to fire")
    ax = axs[1]
    ax.hist(isi, bins=40, density=True, color=K.ACC2, alpha=0.6)
    ax.set_xlabel("interspike interval"); ax.set_ylabel("density"); ax.set_title(f"irregular: CV = {isi.std() / isi.mean():.2f}")
    ax = axs[2]
    ax.hist(v, bins=60, density=True, color=K.BLUE, alpha=0.6, orientation="horizontal")
    ax.axhline(1, color=K.ORANGE, ls="--", lw=1.2)
    ax.set_ylabel("$V$"); ax.set_xlabel("density"); ax.set_title("voltage density vanishes at threshold")
    fig.tight_layout()
    K.save(fig, "ch03_lif", wide=True)
    print("rate", 1 / isi.mean(), "CV", isi.std() / isi.mean(), "spikes", len(isi))


if __name__ == "__main__":
    which = sys.argv[1:] or ["master", "ou", "fp_gif", "lif"]
    for w in which:
        globals()[w]()
