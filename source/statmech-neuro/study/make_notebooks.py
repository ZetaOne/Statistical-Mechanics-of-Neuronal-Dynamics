"""Build the study kit of 'Statistical Mechanics of Neuronal Dynamics': copy the .ode files and write + execute
five notebooks. Output: rendered-anims/statmech-neuro/study/{ode/*.ode, *.ipynb, *.py}
Run:  .venv/bin/python scripts/statmech-neuro/study/make_notebooks.py"""
import shutil
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "rendered-anims" / "statmech-neuro" / "study"
(OUT / "ode").mkdir(parents=True, exist_ok=True)
for f in (HERE / "ode").glob("*.ode"):
    shutil.copy(f, OUT / "ode" / f.name)

SETUP = """import numpy as np, matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({"figure.figsize": (7, 4.2), "axes.spines.top": False, "axes.spines.right": False})"""

NB = {}
NB["01_ising_mean_field"] = [
    ("md", """# 1. The Ising model and mean field (Chapters 0 and 2)
**Picture first:** mean field is a crossing of $\\tanh(\\beta z J m)$ with the diagonal $m$; a pitchfork at $T_c = zJ$. The real 2-D lattice orders at $T_c = 2.27$."""),
    ("code", SETUP),
    ("code", """m = np.linspace(-1.2, 1.2, 400)
for T in [5, 4, 3]:
    plt.plot(m, np.tanh(4 * m / T), label=f'T = {T}')
plt.plot(m, m, 'k--'); plt.xlabel('m'); plt.legend(); plt.title('self-consistency m = tanh(4m/T)');"""),
    ("code", """@njit
def metropolis(s, beta, sweeps, seed):
    np.random.seed(seed); L = s.shape[0]; out = np.empty(sweeps)
    for sw in range(sweeps):
        for _ in range(L * L):
            i = np.random.randint(L); j = np.random.randint(L)
            nb = s[(i+1)%L, j] + s[(i-1)%L, j] + s[i, (j+1)%L] + s[i, (j-1)%L]
            dE = 2 * s[i, j] * nb
            if dE <= 0 or np.random.random() < np.exp(-beta * dE):
                s[i, j] = -s[i, j]
        out[sw] = s.mean()
    return out
Ts = np.linspace(1.2, 3.6, 13); mags = []
for k, T in enumerate(Ts):
    s = np.ones((32, 32), np.int64); mags.append(np.abs(metropolis(s, 1/T, 2000, k)[300:]).mean())
To = np.linspace(1.0, 2.269, 200)
plt.plot(Ts, mags, 'o', label='Monte Carlo 32x32'); plt.plot(To, (1 - np.sinh(2/To)**-4)**0.125, 'k', label='Onsager exact')
plt.xlabel('T'); plt.ylabel('|m|'); plt.legend();"""),
    ("md", "**Try:** add a small field $h$ to the energy change (`dE = 2*s*(nb + h)`) and watch the transition smear out."),
]
NB["02_hopfield_memory"] = [
    ("md", """# 2. Hopfield memory (Chapters 4 and 5)
**Picture first:** memories are valleys of the energy $E = -\\frac N2\\sum_\\mu m_\\mu^2$; recall rolls downhill. Too many patterns ($P/N > 0.138$) and recall collapses."""),
    ("code", SETUP),
    ("code", """@njit
def recall(J, s, sweeps, seed):
    np.random.seed(seed); N = len(s); h = J @ s.astype(np.float64)
    for _ in range(sweeps * N):
        i = np.random.randint(N); new = 1 if h[i] >= 0 else -1
        if new != s[i]:
            h += J[:, i] * (new - s[i]); s[i] = new
    return s
N = 1000; rng = np.random.default_rng(0)
alphas = [0.05, 0.1, 0.13, 0.16, 0.2]; final = []
for a in alphas:
    P = int(a * N); xi = np.where(rng.random((P, N)) < .5, 1, -1)
    J = xi.T @ xi / N; np.fill_diagonal(J, 0)
    s = recall(J, xi[0].copy(), 20, 1); final.append((s * xi[0]).mean())
plt.plot(alphas, final, 'o-'); plt.axvline(0.138, color='grey', ls='--')
plt.xlabel('load P/N'); plt.ylabel('final overlap'); plt.title('starting at a stored pattern');"""),
    ("md", "**Try:** start from a pattern with 30% of bits flipped and map the basin size against load."),
]
NB["03_langevin_integrate_and_fire"] = [
    ("md", """# 3. Langevin, Fokker–Planck and the noisy integrate-and-fire neuron (Chapters 3 and 7)
**Picture first:** a cloud of points drifts and spreads; with a threshold it leaks out at the top, and that flux is the firing rate. Simulations: XPPAUT via pyauto-xpp."""),
    ("code", SETUP + "\nimport pyxpp\nload = lambda name: pyxpp.load(text=open(f'ode/{name}.ode').read())"),
    ("code", """m = load('ornstein_uhlenbeck'); finals = []
for k in range(300):
    m.set(x=2.0); tr = m.run(total=1.0); finals.append(tr['x'][-1])
xs = np.linspace(-1.5, 3, 200); mu, s2 = 2*np.exp(-1), 0.25*(1-np.exp(-2))
plt.hist(finals, bins=30, density=True, alpha=.5); plt.plot(xs, np.exp(-(xs-mu)**2/(2*s2))/np.sqrt(2*np.pi*s2), 'k')
plt.title('Ornstein-Uhlenbeck at t = 1: 300 runs vs Fokker-Planck');"""),
    ("code", """from scipy.integrate import quad
from scipy.special import erfcx
siegert = lambda mu, sig: 1 / (np.sqrt(np.pi) * quad(lambda u: erfcx(-u), -mu/sig, (1-mu)/sig)[0])
m = load('lif_noise'); m.set(mu=0.8, sigma=0.3); tr = m.run(total=50)
v = np.asarray(tr['v']); n = (np.diff(v) < -0.5).sum()
print('spikes per membrane time constant: simulation', n / 50, ' Siegert', round(siegert(0.8, 0.3), 3))
plt.plot(tr.t[:20000], v[:20000]); plt.axhline(1, color='C1', ls='--'); plt.xlabel('time'); plt.ylabel('V');"""),
    ("md", "**Try:** sweep `mu` from 0.4 to 1.6 at `sigma` = 0.1, 0.3, 0.6 and compare the rates with Siegert's formula (Figure 7.2)."),
]
NB["04_chaos_random_networks"] = [
    ("md", """# 4. Chaos in random networks (Chapter 9)
**Picture first:** the eigenvalues of $J$ fill a disc of radius $g$; the quiet state loses stability when the disc crosses $\\mathrm{Re}\\,\\lambda = 1$, at $g = 1$."""),
    ("code", SETUP),
    ("code", """N = 500
def run(g, T=60, dt=0.05, seed=1):
    rng = np.random.default_rng(seed); J = rng.normal(0, g/np.sqrt(N), (N, N)); x = rng.normal(0, 1, N); X = []
    for _ in range(int(T/dt)):
        x = x + dt * (-x + J @ np.tanh(x)); X.append(x[:5].copy())
    return np.array(X)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, g in zip(axs, [0.8, 1.5, 3.0]):
    ax.plot(np.arange(1200)*0.05, run(g)); ax.set_title(f'g = {g}')"""),
    ("md", "**Try:** measure the variance of $x$ after transients for $g$ from 0.5 to 3 and compare with Figure 9.4b."),
]
NB["05_avalanches"] = [
    ("md", """# 5. Branching processes and avalanches (Chapter 13)
**Picture first:** each active unit triggers $\\sigma$ more on average. At $\\sigma = 1$ cascades have no typical size: $P(s) \\propto s^{-3/2}$."""),
    ("code", SETUP),
    ("code", """@njit
def avalanches(sigma, n, cap, seed):
    np.random.seed(seed); out = np.empty(n, np.int64)
    for a in range(n):
        act = 1; size = 1
        while act > 0 and size < cap:
            new = 0
            for _ in range(act):
                new += np.random.poisson(sigma)
            act = new; size += new
        out[a] = size
    return out
for sig in [0.9, 1.0]:
    s = avalanches(sig, 200000, 10**5, 1); s = s[s < 10**5]
    edges = np.unique(np.logspace(0, 5, 30).astype(int)); h, e = np.histogram(s, edges)
    c = np.sqrt(e[:-1]*e[1:]); ok = h > 0
    plt.loglog(c[ok], (h/np.diff(e)/len(s))[ok], 'o', label=f'sigma = {sig}')
x = np.logspace(0, 5, 20); plt.loglog(x, 0.4*x**-1.5, 'k--', label='s^-3/2')
plt.xlabel('avalanche size'); plt.ylabel('P(s)'); plt.legend();"""),
    ("md", "**Try:** record only a random 10% of the activations in each avalanche and see the power law bend (Figure 13.4)."),
]

for name, cells in NB.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src) for kind, src in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(OUT)}}).execute()
    nbf.write(nb, OUT / f"{name}.ipynb")
    (OUT / f"{name}.py").write_text("\n\n".join(src if k == "code" else "# " + src.replace("\n", "\n# ") for k, src in cells) + "\n")
    print("wrote", name)
