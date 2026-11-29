"""Chapter 10 figures: synchrony. Kuramoto oscillators (phases on a circle, order parameter), the Ott-Antonsen
reduction, and the exact Montbrio-Pazo-Roxin firing-rate equations (XPPAUT) against a brian2 QIF network
(data from ch10_brian2_qif.py).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch10_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
import sm_lib as S
import figkit as K

DELTA_W = 0.5            # Lorentzian half-width of natural frequencies -> K_c = 2 * DELTA_W = 1


def omegas(N, seed=0):
    u = (np.arange(N) + 0.5) / N
    w = DELTA_W * np.tan(np.pi * (u - 0.5))
    return np.random.default_rng(seed).permutation(np.clip(w, -200, 200))


@njit(cache=True)
def kuramoto(theta, w, Kc, T, dt):
    n = int(T / dt)
    rs = np.empty(n)
    for k in range(n):
        zr = np.cos(theta).mean(); zi = np.sin(theta).mean()
        r = np.sqrt(zr * zr + zi * zi); psi = np.arctan2(zi, zr)
        theta += dt * (w + Kc * r * np.sin(psi - theta))
        rs[k] = r
    return rs, theta


def circle():
    N = 2000
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 4.4))
    out = {}
    for ax, Kc in zip(axs, [0.6, 1.5, 3.0]):
        th = np.random.default_rng(1).uniform(-np.pi, np.pi, N)
        rs, th = kuramoto(th, omegas(N), Kc, 150.0, 0.02)
        out[f"K{Kc}"] = th[:300]
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=K.GREY, lw=1))
        ax.plot(np.cos(th[:400]), np.sin(th[:400]), "o", ms=3, color=K.BLUE, alpha=0.55)
        zr, zi = np.cos(th).mean(), np.sin(th).mean()
        ax.annotate("", (zr, zi), (0, 0), arrowprops=dict(arrowstyle="-|>", lw=2.6, color=K.ACC2))
        ax.set_aspect("equal"); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.axis("off")
        ax.set_title(f"$K = {Kc}$: $r = {np.hypot(zr, zi):.2f}$" + (" (incoherent)" if Kc < 1 else ""))
    K.savedata("ch10_circle", **out)
    fig.suptitle("oscillators as points on a circle; the arrow is the order parameter $r e^{i\\psi} = \\frac{1}{N}\\sum_j e^{i\\theta_j}$", fontsize=12)
    fig.tight_layout()
    K.save(fig, "ch10_circle", wide=True)


OA_ODE = """# Ott-Antonsen reduction of the Kuramoto model with Lorentzian frequencies
r'=-d*r+kc/2*r*(1-r^2)
par d=0.5,kc=1.5
init r=0.02
@ meth=cvode,tol=1e-9,atol=1e-9,dt=0.05,total=60
done
"""


def order_parameter():
    N = 4000
    Ks = np.linspace(0.2, 3.0, 15)
    rsim = []
    for k, Kc in enumerate(Ks):
        th = np.random.default_rng(k).uniform(-np.pi, np.pi, N)
        rs, _ = kuramoto(th, omegas(N, k), Kc, 150.0, 0.02)
        rsim.append(rs[-2500:].mean())
    KK = np.linspace(0.01, 3.0, 300)
    roa = np.sqrt(np.clip(1 - 2 * DELTA_W / KK, 0, None))
    # time course: Kuramoto vs the OA equation in XPPAUT
    m = S.load_text(OA_ODE)
    th = np.random.default_rng(9).uniform(-np.pi, np.pi, N)
    th = th * 0.0 + np.random.default_rng(9).normal(0, 2.5, N)        # partly clustered start
    zr0 = np.hypot(np.cos(th).mean(), np.sin(th).mean())
    rs, _ = kuramoto(th, omegas(N, 9), 1.5, 60.0, 0.02)
    m.set(r=float(zr0), kc=1.5, d=DELTA_W)
    tr = m.run(total=60, dt=0.05)
    K.savedata("ch10_order", Ks=Ks, rsim=np.array(rsim), KK=KK, roa=roa, t=np.arange(len(rs)) * 0.02, rs=rs,
               toa=np.asarray(tr.t), roa_t=np.asarray(tr["r"]))
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    axs[0].plot(KK, roa, color=K.INK, lw=2.2, label="Ott–Antonsen: $r = \\sqrt{1 - 2\\Delta/K}$")
    axs[0].plot(Ks, rsim, "o", color=K.ACC2, mec="k", ms=7, label=f"simulation, $N = {N}$")
    axs[0].axvline(2 * DELTA_W, color=K.GREY, ls="--", lw=1)
    axs[0].set_xlabel("coupling $K$"); axs[0].set_ylabel("order parameter $r$"); axs[0].legend(fontsize=9)
    axs[0].set_title("synchrony switches on at $K_c = 2\\Delta$")
    axs[1].plot(np.arange(len(rs)) * 0.02, rs, color=K.ACC2, lw=1.6, alpha=0.8, label=f"{N} oscillators")
    axs[1].plot(tr.t, tr["r"], "k--", lw=1.8, label="OA equation (XPPAUT)")
    axs[1].set_xlabel("time"); axs[1].set_ylabel("$r(t)$"); axs[1].legend(fontsize=9)
    axs[1].set_title("$K = 1.5$: one ODE describes $N$ oscillators")
    fig.tight_layout()
    K.save(fig, "ch10_order", wide=True)


MPR_ODE = """# Montbrio-Pazo-Roxin exact firing-rate equations (dimensionless time)
r'=d/pi+2*r*v
v'=v^2+eta0+jj*r+amp*heav(t-ton)*heav(toff-t)-(pi*r)^2
par d=1,eta0=-5,jj=15,amp=3,ton=10,toff=20
init r=0.08,v=-2
@ meth=rk4,dt=0.002,total=40,maxstor=100000
done
"""


def mpr_vs_network():
    q = K.loaddata("ch10_qif")
    # settle on the low state without input. NB: the model uses fixed-step RK4 - started exactly at a fixed point,
    # CVODE takes huge steps and jumps over the input window (t = 10-20).
    m = S.load_text(MPR_ODE)
    m.set(amp=0.0); s0 = m.run(total=60, dt=0.01)
    r0, v0 = float(np.asarray(s0["r"])[-1]), float(np.asarray(s0["v"])[-1])
    m.set(amp=3.0, r=r0, v=v0)
    tr = m.run(total=40, dt=0.01)
    t, r, v = np.asarray(tr.t), np.asarray(tr["r"]), np.asarray(tr["v"])
    K.savedata("ch10_mpr", t=t, r=r, v=v)
    # nullclines of the MPR system (I = 0): r' = 0 -> v = -d/(2 pi r); v' = 0 -> v = +-sqrt(pi^2 r^2 - J r - eta0)
    rr = np.linspace(0.005, 2.0, 600)
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    w = 5
    rq = np.convolve(q["r"], np.ones(w) / w, mode="same")
    ax.plot(q["t"], rq, color=K.ACC2, lw=1.4, alpha=0.8, label=f"{int(q['N'])} QIF neurons (brian2)")
    ax.plot(t, r, "k--", lw=1.8, label="exact firing-rate equations (XPPAUT)")
    ax.axvspan(10, 20, color=K.ORANGE, alpha=0.12, label="input step")
    ax.set_xlabel("time (membrane time constants)"); ax.set_ylabel("population rate $r$"); ax.legend(fontsize=9)
    ax.set_title("a brief input switches the network on, and it stays on")
    ax = axs[1]
    ax.plot(rr, -1 / (2 * np.pi * rr), color=K.BLUE, lw=2, label="$\\dot r = 0$")
    disc = np.pi ** 2 * rr ** 2 - 15 * rr + 5
    ok = disc >= 0
    sq = np.where(ok, np.sqrt(np.clip(disc, 0, None)), np.nan)      # gaps where the v-nullcline does not exist
    ax.plot(rr, sq, color=K.ORANGE, lw=2, label="$\\dot v = 0$")
    ax.plot(rr, -sq, color=K.ORANGE, lw=2)
    ax.plot(r[t < 10][-1], v[t < 10][-1], "o", ms=9, color=K.INK, label="low state")
    ax.plot(r[-1], v[-1], "s", ms=9, color=K.ACC2, mec="k", label="high state")
    ax.set_xlim(0, 2); ax.set_ylim(-3, 2); ax.set_xlabel("rate $r$"); ax.set_ylabel("mean voltage $v$"); ax.legend(fontsize=8.5)
    ax.set_title("two stable states: nullclines cross three times")
    fig.tight_layout()
    K.save(fig, "ch10_mpr", wide=True)
    print("MPR low", r[(t > 5) & (t < 10)].mean(), "high after", r[t > 30].mean(), "| network", q["r"][(q["t"] > 5) & (q["t"] < 10)].mean(), q["r"][q["t"] > 30].mean())


if __name__ == "__main__":
    which = sys.argv[1:] or ["circle", "order_parameter", "mpr_vs_network"]
    for w in which:
        globals()[w]()
