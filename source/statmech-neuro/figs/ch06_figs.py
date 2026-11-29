"""Chapter 6 figures: maximum-entropy (pairwise Ising) models of spike patterns.
'Data': 10 theta-neurons with a shared fluctuating input (XPPAUT via pyauto-xpp), binned into binary words.
Models: independent (rates only) and pairwise maximum entropy (rates + pairwise correlations), fitted exactly
by enumerating all 2^10 patterns.
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch06_figs.py [name ...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import itertools
import numpy as np
import matplotlib.pyplot as plt
import sm_lib as S
import figkit as K

NN = 10


def make_data(T=6000.0, dt=0.01, binw=1.0, seed=3):
    rng = np.random.default_rng(seed)
    etas = rng.uniform(-0.15, 0.05, NN)
    lines = ["# 10 theta-neurons with a shared Ornstein-Uhlenbeck input", "wiener w", "par c=0.6,tc=5,sig=0.25"]
    lines += [f"par eta{k + 1}={etas[k]:.6f}" for k in range(NN)]
    lines.append(f"th[1..{NN}]'=1-cos(th[j])+(1+cos(th[j]))*(eta[j]+c*x)")
    lines.append("x'=-x/tc+sig*sqrt(2/tc)*w")
    lines += [f"init th{k + 1}={rng.uniform(-3, 3):.4f}" for k in range(NN)]
    lines.append("init x=0")
    lines.append(f"@ meth=euler,dt={dt},total={T},maxstor=700000,bound=1e9,nout=10")
    lines.append("done")
    m = S.load_text("\n".join(lines))
    tr = m.run(total=T, dt=dt)
    t = np.asarray(tr.t)
    th = np.column_stack([np.asarray(tr[f"th{k}"]) for k in range(1, NN + 1)])
    k = np.floor((th + np.pi) / (2 * np.pi))
    nb = int(t[-1] / binw)
    words = np.zeros((nb, NN), np.int8)
    for j in range(NN):
        sp = t[1:][np.diff(k[:, j]) > 0]
        b = (sp / binw).astype(int); b = b[b < nb]
        words[b, j] = 1
    return t, th, words


STATES = np.array(list(itertools.product([0, 1], repeat=NN)), np.int8)


def fit_pairwise(words, iters=4000, lr=0.5):
    """Boltzmann learning: match <s_i> and <s_i s_j> exactly (p(s) ~ exp(h.s + 1/2 s.J.s), s in {0,1})."""
    m = words.mean(0); C = (words.T @ words) / len(words)
    h = np.log(m / (1 - m)); J = np.zeros((NN, NN))
    X = STATES.astype(float)
    for it in range(iters):
        E = X @ h + 0.5 * np.einsum("si,ij,sj->s", X, J, X)
        p = np.exp(E - E.max()); p /= p.sum()
        pm = p @ X; pC = (X * p[:, None]).T @ X
        h += lr * (m - pm)
        dJ = lr * (C - pC); np.fill_diagonal(dJ, 0); J += dJ
    return h, J, p


def model_probs(words, h, J):
    X = STATES.astype(float)
    E = X @ h + 0.5 * np.einsum("si,ij,sj->s", X, J, X)
    p2 = np.exp(E - E.max()); p2 /= p2.sum()
    m = words.mean(0)
    p1 = np.prod(np.where(STATES == 1, m, 1 - m), axis=1)
    idx = STATES @ (1 << np.arange(NN)[::-1])
    widx = words @ (1 << np.arange(NN)[::-1])
    obs = np.bincount(widx, minlength=2 ** NN) / len(words)
    order = np.argsort(idx)
    return obs, p1[order], p2[order]


def all_figs():
    t, th, words = make_data()
    m = words.mean(0)
    Cc = np.corrcoef(words.T)
    h, J, _ = fit_pairwise(words)
    obs, p1, p2 = model_probs(words, h, J)
    Kobs = np.bincount(words.sum(1), minlength=NN + 1) / len(words)
    Ks = STATES[np.argsort(STATES @ (1 << np.arange(NN)[::-1]))].sum(1)
    K1 = np.bincount(Ks, weights=p1, minlength=NN + 1); K2 = np.bincount(Ks, weights=p2, minlength=NN + 1)
    K.savedata("ch06_maxent", words=words[:2000], m=m, C=Cc, h=h, J=J, obs=obs, p1=p1, p2=p2, Kobs=Kobs, K1=K1, K2=K2)
    off = Cc[np.triu_indices(NN, 1)]
    print("bins", len(words), "rates per bin", m.round(3), "mean pair corr", off.mean().round(3))
    # figure 1: data
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0), gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axs[0]
    for j in range(NN):
        bins = np.where(words[:300, j])[0]
        ax.plot(bins, np.full(len(bins), j + 1), "|", color=K.INK, ms=8)
    ax.set_xlabel("time bin"); ax.set_ylabel("neuron"); ax.set_title("binary words: who fired in each bin")
    ax = axs[1]
    im = ax.imshow(np.where(np.eye(NN), np.nan, Cc), cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    fig.colorbar(im, ax=ax, label="correlation coefficient")
    ax.set_title(f"pairwise correlations (mean {off.mean():.2f})"); ax.set_xlabel("neuron"); ax.set_ylabel("neuron")
    fig.tight_layout()
    K.save(fig, "ch06_data", wide=True)
    # figure 2: model tests
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.3))
    ax = axs[0]
    sel = obs > 0
    ax.loglog(obs[sel], p1[sel], "o", ms=3.5, color=K.BLUE, alpha=0.6, label="independent model")
    ax.loglog(obs[sel], p2[sel], "o", ms=3.5, color=K.ACC2, alpha=0.7, label="pairwise maximum entropy")
    lim = [obs[sel].min() / 2, 1]
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel("observed probability of a pattern"); ax.set_ylabel("predicted probability")
    ax.legend(fontsize=9); ax.set_title(f"all {2 ** NN} spike patterns")
    ax = axs[1]
    ks = np.arange(NN + 1)
    ax.semilogy(ks, Kobs, "o", color=K.INK, ms=7, label="data")
    ax.semilogy(ks, K1, "s-", color=K.BLUE, ms=5, lw=1.4, label="independent")
    ax.semilogy(ks, K2, "^-", color=K.ACC2, ms=5, lw=1.4, label="pairwise")
    ax.set_xlabel("number of neurons firing together, $K$"); ax.set_ylabel("$P(K)$"); ax.legend(fontsize=9)
    ax.set_title("synchronous events: independence fails badly")
    fig.tight_layout()
    K.save(fig, "ch06_fit", wide=True)
    # figure 3: inferred parameters
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.0))
    axs[0].bar(range(1, NN + 1), h, color=K.BLUE, alpha=0.7)
    axs[0].set_xlabel("neuron"); axs[0].set_ylabel("field $h_i$"); axs[0].set_title("fields: mostly negative (neurons are usually silent)")
    im = axs[1].imshow(np.where(np.eye(NN), np.nan, J), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
    fig.colorbar(im, ax=axs[1], label="coupling $J_{ij}$")
    axs[1].set_title("couplings: mostly positive (shared input)"); axs[1].set_xlabel("neuron"); axs[1].set_ylabel("neuron")
    fig.tight_layout()
    K.save(fig, "ch06_params", wide=True)
    i = np.argmax(STATES.sum(1) >= 0)
    print("P(K>=5) data", Kobs[5:].sum(), "indep", K1[5:].sum(), "pairwise", K2[5:].sum())
    # Jensen-Shannon style summary: fraction of multi-information captured
    def H(p):
        p = p[p > 0]; return -(p * np.log2(p)).sum()
    I_N = H(p1) - H(obs); I_2 = H(p1) - H(p2)
    print("multi-information captured by pairwise model:", I_2 / I_N)


if __name__ == "__main__":
    all_figs()
