"""Chapter 12 figures: field theory made concrete. Propagator (response function) and correlation of the
Ornstein-Uhlenbeck process, a one-loop correction checked by simulation, diagram building blocks, and the most
probable (saddle-point) escape path in a double well. Langevin simulations in XPPAUT (wiener variables).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch12_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K


def ou_many(k, D, x0, T, dt, runs, extra_rhs="0", kick=None):
    """Run `runs` independent Langevin paths in one XPP model (array of N copies)."""
    N = runs
    kick_term = f"+kk*exp(-((t-tk)/0.01)^2)/(0.01*sqrt(pi))" if kick else ""
    txt = f"""# {N} independent copies of dx = (-k x + {extra_rhs}) dt + sqrt(D) dW
wiener w[0..{N - 1}]
x[0..{N - 1}]'=-k*x[j]+({extra_rhs.replace('x', 'x[j]')})+sqrt(d)*w[j]{kick_term}
par k={k},d={D},kk={kick or 0},tk=1
init x[0..{N - 1}]={x0}
@ meth=euler,dt={dt},total={T},maxstor=200000,bound=1e6,nout=10
done
"""
    m = S.load_text(txt)
    tr = m.run(total=T, dt=dt)
    t = np.asarray(tr.t)
    X = np.array([np.asarray(tr[f"x{j}"]) for j in range(N)])
    return t, X


def propagator():
    k, D = 1.0, 0.5
    # response: kick of size 0.5 at t = 1 to 200 copies; average difference against unkicked copies with same noise is not
    # available in XPP, so compare the kicked ensemble mean with the theory 0.5 e^{-(t-1)} (unkicked mean is zero)
    t, Xk = ou_many(k, D, 0.0, 6.0, 0.002, 200, kick=0.5)
    resp = Xk.mean(0) / 0.5
    # correlation: one long path
    t2, X2 = ou_many(k, D, 0.0, 400.0, 0.005, 4)
    x = X2[:, 200:]                                   # discard transient (nout=10 -> sample every 0.05)
    lags = np.arange(0, 120)
    ac = np.array([np.mean(x[:, : x.shape[1] - L] * x[:, L:]) for L in lags])
    tl = lags * 0.05
    K.savedata("ch12_prop", t=t, resp=resp, tl=tl, ac=ac)
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2))
    tt = np.linspace(0, 6, 400)
    axs[0].plot(t, resp, color=K.ACC2, lw=1.6, alpha=0.8, label="kick at $t = 1$: mean of 200 noisy paths")
    axs[0].plot(tt, np.where(tt > 1, np.exp(-(tt - 1)), 0), "k--", lw=1.8, label="propagator $\\Delta(t - t') = e^{-k(t - t')}\\Theta(t - t')$")
    axs[0].set_xlabel("time"); axs[0].set_ylabel("response per unit kick"); axs[0].legend(fontsize=8.5)
    axs[0].set_title("the propagator is the response to a kick")
    axs[1].plot(tl, ac, "o", ms=4, color=K.BLUE, label="simulation")
    axs[1].plot(tl, D / (2 * k) * np.exp(-k * tl), "k--", lw=1.8, label="$\\frac{D}{2k}e^{-k|\\tau|}$ = propagator $\\star$ noise $\\star$ propagator")
    axs[1].set_xlabel("lag $\\tau$"); axs[1].set_ylabel("$\\langle x(t)x(t+\\tau)\\rangle$"); axs[1].legend(fontsize=8.5)
    axs[1].set_title("correlations = two propagators joined by noise")
    fig.tight_layout()
    K.save(fig, "ch12_propagator", wide=True)


def one_loop():
    """dx = (-k x + a x^2) dt + sqrt(D) dW: mean field says <x> = 0; the one-loop (tadpole) correction gives
    <x> = a D / (2 k^2) + O(D^2)."""
    k, a = 1.0, 0.3
    Ds = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4])
    means, errs = [], []
    for D in Ds:
        t, X = ou_many(k, D, 0.0, 400.0, 0.005, 20, extra_rhs=f"{a}*x^2")
        x = X[:, 400:]
        means.append(x.mean()); errs.append(x.mean(1).std() / np.sqrt(x.shape[0]))
    DD = np.linspace(0, 0.45, 100)
    K.savedata("ch12_loop", Ds=Ds, means=np.array(means), errs=np.array(errs))
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.errorbar(Ds, means, yerr=errs, fmt="o", color=K.ACC2, mec="k", ms=7, capsize=3, label="Langevin simulation (XPPAUT)")
    ax.plot(DD, a * DD / (2 * k ** 2), "k--", lw=1.8, label="one loop: $aD/2k^2$")
    ax.axhline(0, color=K.BLUE, lw=1.4, label="mean field (tree level): 0")
    ax.set_xlabel("noise strength $D$"); ax.set_ylabel("mean $\\langle x\\rangle$")
    ax.set_title("noise shifts the mean through the nonlinearity"); ax.legend(fontsize=9)
    K.save(fig, "ch12_loop")
    print("means", np.round(means, 4), "theory", np.round(a * Ds / 2, 4))


def diagrams():
    fig, axs = plt.subplots(1, 4, figsize=(13.4, 3.3))
    def arrow(ax, p, q, col=K.INK):
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", lw=2, color=col, shrinkA=0, shrinkB=0))
    ax = axs[0]; arrow(ax, (0, 0), (2, 0)); ax.text(1, 0.3, "propagator $\\Delta$\n(response)", ha="center", fontsize=11)
    ax = axs[1]; arrow(ax, (1, 0), (0, 0)); arrow(ax, (1, 0), (2, 0)); ax.plot(1, 0, "x", ms=14, mew=3, color=K.BLUE)
    ax.text(1, 0.35, "noise vertex $D$\n(creates a correlated pair)", ha="center", fontsize=11)
    ax = axs[2]; arrow(ax, (0, 0.5), (1, 0)); arrow(ax, (0, -0.5), (1, 0)); arrow(ax, (1, 0), (2, 0)); ax.plot(1, 0, "o", ms=11, color=K.ACC2)
    ax.text(1, 0.55, "interaction vertex $a$\n(the nonlinearity $ax^2$)", ha="center", fontsize=11)
    ax = axs[3]
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(1 + 0.45 * np.cos(th), 0.55 + 0.45 * np.sin(th), color=K.INK, lw=2)
    ax.plot(1, 1.0, "x", ms=12, mew=3, color=K.BLUE); ax.plot(1, 0.1, "o", ms=10, color=K.ACC2)
    arrow(ax, (1, 0.1), (2, 0.1))
    ax.text(1.0, -0.45, "tadpole (one loop): noise feeds the\nnonlinearity, shifting the mean by $aD/2k^2$", ha="center", fontsize=10.5)
    for ax in axs:
        ax.set_xlim(-0.3, 2.3); ax.set_ylim(-0.9, 1.4); ax.axis("off")
    fig.tight_layout()
    K.save(fig, "ch12_diagrams", wide=True)


def escape():
    """Double well V(x) = x^4/4 - x^2/2: the most probable escape path from -1 to the barrier at 0 is the time
    reverse of the noiseless relaxation from 0 to -1 (saddle point of the path-integral action)."""
    D = 0.12
    N = 60
    txt = f"""# double well, {N} copies
wiener w[0..{N - 1}]
x[0..{N - 1}]'=x[j]-x[j]^3+sqrt(d)*w[j]
par d={D}
init x[0..{N - 1}]=-1
@ meth=euler,dt=0.005,total=3000,maxstor=700000,bound=1e6,nout=4
done
"""
    m = S.load_text(txt)
    tr = m.run(total=3000, dt=0.005)
    t = np.asarray(tr.t); dtt = t[1] - t[0]
    X = np.array([np.asarray(tr[f"x{j}"]) for j in range(N)])
    # align escapes where they first cross xc on the way up (the barrier top itself is approached infinitely slowly)
    xc = -0.25
    W = int(6 / dtt); segs = []
    for xr_ in X:
        idx = np.where((xr_[:-1] < xc) & (xr_[1:] >= xc))[0]
        for i in idx:
            if i > W and xr_[i - W] < -0.7 and np.all(xr_[i - W:i] < xc):
                segs.append(xr_[i - W:i + 1]); break
    segs = np.array(segs)
    ts = (np.arange(segs.shape[1]) - (segs.shape[1] - 1)) * dtt
    # noiseless relaxation from xc down to the well, then time-reversed (the most probable uphill path)
    xr, tt = [xc], [0.0]
    while xr[-1] > -0.995 and tt[-1] < 20:
        xr.append(xr[-1] + 0.001 * (xr[-1] - xr[-1] ** 3)); tt.append(tt[-1] + 0.001)
    xr = np.array(xr); tt = -np.array(tt)
    K.savedata("ch12_escape", ts=ts, segs=segs, tt=tt, xr=xr)
    fig, axs = plt.subplots(1, 2, figsize=(11.4, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    xx = np.linspace(-1.6, 1.6, 300)
    axs[0].plot(xx, xx ** 4 / 4 - xx ** 2 / 2, color=K.INK, lw=2.2)
    axs[0].annotate("", (-0.05, 0.0), (-1, -0.25), arrowprops=dict(arrowstyle="-|>", color=K.ACC2, lw=2, connectionstyle="arc3,rad=-0.3"))
    axs[0].text(-1.55, 0.12, "rare escape\nuphill", color=K.ACC2, fontsize=10)
    axs[0].set_xlabel("$x$"); axs[0].set_ylabel("$V(x)$"); axs[0].set_title("a double well")
    ax = axs[1]
    for sgm in segs[:25]:
        ax.plot(ts, sgm, color=K.GREY, lw=0.6, alpha=0.6)
    ax.plot(ts, segs.mean(0), color=K.ACC2, lw=2.6, label=f"average of {len(segs)} escapes (aligned at $x = -0.25$)")
    ax.plot(tt, xr, "k--", lw=1.8, label="time-reversed relaxation (most probable path)")
    ax.set_xlim(ts[0], 0.1); ax.set_xlabel("time before crossing $x = -0.25$"); ax.set_ylabel("$x$"); ax.legend(fontsize=8.5, loc="upper left")
    ax.set_title("escapes follow the saddle-point path of the action")
    fig.tight_layout()
    K.save(fig, "ch12_escape", wide=True)
    print("escapes collected", len(segs))


if __name__ == "__main__":
    which = sys.argv[1:] or ["propagator", "one_loop", "diagrams", "escape"]
    for w in which:
        globals()[w]()
