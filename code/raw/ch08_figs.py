"""Chapter 8 figures: balanced excitatory-inhibitory networks (van Vreeswijk & Sompolinsky scaling J ~ 1/sqrt(K)).
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch08_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

j, g, NE, NI = 0.5, 8.0, 8000, 2000


def run(Kin, x, T=6.0, seed=1):
    J = j / np.sqrt(Kin); mu0 = np.sqrt(Kin) * j * x
    rE, rI, st, si, iE, iI = S.lif_ei_network(NE, NI, Kin, Kin // 4, J, g, mu0, 0.1, 0.05, 0.05, T, 0.005, seed, 7)
    return dict(rE=rE, rI=rI, st=st, si=si, iE=iE, iI=iI, mu0=mu0)


def currents():
    Ks = [100, 400, 1600]
    res = {k: run(k, 0.3) for k in Ks}
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 4.2), gridspec_kw={"width_ratios": [1.6, 1, 1]})
    ax = axs[0]
    r = res[1600]; t = np.arange(len(r["iE"])) * 0.005
    w = 10
    sm = lambda y: np.convolve(y, np.ones(w) / w, mode="same")
    sel = (t > 3) & (t < 4)
    ax.plot(t[sel], r["mu0"] + sm(r["iE"])[sel], color=K.ACC2, lw=1.4, label="external + excitatory")
    ax.plot(t[sel], -sm(r["iI"])[sel], color=K.BLUE, lw=1.4, label="inhibitory")
    ax.plot(t[sel], (r["mu0"] + sm(r["iE"]) - sm(r["iI"]))[sel], color=K.INK, lw=1.8, label="net input")
    ax.axhline(0, color=K.GREY, lw=0.8)
    ax.set_xlabel("time (membrane time constants)"); ax.set_ylabel("input to one neuron"); ax.legend(fontsize=8.5, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    ax.set_ylim(None, ax.get_ylim()[1] + 8)
    ax.set_title("$K = 1600$: huge excitation, huge inhibition, small net")
    ax = axs[1]
    ex = [res[k]["mu0"] + res[k]["iE"][400:].mean() for k in Ks]
    inh = [res[k]["iI"][400:].mean() for k in Ks]
    net = [a - b for a, b in zip(ex, inh)]
    xk = np.arange(len(Ks))
    ax.bar(xk - 0.25, ex, 0.25, color=K.ACC2, label="external + E")
    ax.bar(xk, inh, 0.25, color=K.BLUE, label="I (magnitude)")
    ax.bar(xk + 0.25, net, 0.25, color=K.INK, label="net")
    ax.set_xticks(xk); ax.set_xticklabels([f"K={k}" for k in Ks]); ax.legend(fontsize=8.5)
    ax.set_ylabel("mean input"); ax.set_title("E and I grow like $\\sqrt{K}$; the net does not")
    ax = axs[2]
    long = run(1600, 0.3, T=60.0, seed=5)
    st, si = long["st"], long["si"]
    isi_cv = []
    for i in range(400):
        tt = st[si == i]
        if len(tt) > 4:
            d = np.diff(tt); isi_cv.append(d.std() / d.mean())
    ax.hist(isi_cv, bins=25, color=K.ORANGE, alpha=0.7)
    ax.axvline(1, color=K.INK, ls="--", lw=1); ax.text(1.02, ax.get_ylim()[1] * 0.85, "Poisson", fontsize=9)
    ax.set_xlabel("CV of interspike intervals"); ax.set_ylabel("neurons"); ax.set_title("irregular firing")
    K.savedata("ch08_currents", Ks=np.array(Ks), ex=np.array(ex), inh=np.array(inh), net=np.array(net), cv=np.array(isi_cv),
               t=t[sel], ie=sm(r["iE"])[sel], ii=sm(r["iI"])[sel], mu0=r["mu0"])
    fig.tight_layout()
    K.save(fig, "ch08_currents", wide=True)
    print("mean inputs", ex, inh, net, "median CV", np.median(isi_cv))


def linear():
    xs = np.linspace(0.1, 0.6, 6)
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    out = {}
    for Kin, col in [(100, K.ORANGE), (400, K.BLUE), (1600, K.ACC2)]:
        rates = [run(Kin, x, T=4.0, seed=3)["rE"][300:].mean() for x in xs]
        out[f"K{Kin}"] = np.array(rates)
        ax.plot(xs, rates, "o-", color=col, lw=1.8, ms=6, label=f"$K = {Kin}$")
    ax.plot(xs, xs, "k--", lw=1.6, label="balance equations: $\\nu = x$")
    ax.set_xlabel("external drive $x$ (in units of $\\sqrt{K}\\,j$)"); ax.set_ylabel("excitatory rate $\\nu_E$")
    ax.set_title("balance makes the network linear"); ax.legend(fontsize=9)
    K.savedata("ch08_linear", xs=xs, **out)
    K.save(fig, "ch08_linear")


if __name__ == "__main__":
    which = sys.argv[1:] or ["currents", "linear"]
    for w in which:
        globals()[w]()
