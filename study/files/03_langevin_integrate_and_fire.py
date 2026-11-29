# # 3. Langevin, Fokker–Planck and the noisy integrate-and-fire neuron (Chapters 3 and 7)
# **Picture first:** a cloud of points drifts and spreads; with a threshold it leaks out at the top, and that flux is the firing rate. Simulations: XPPAUT via pyauto-xpp.

import numpy as np, matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({"figure.figsize": (7, 4.2), "axes.spines.top": False, "axes.spines.right": False})
import pyxpp
load = lambda name: pyxpp.load(text=open(f'ode/{name}.ode').read())

m = load('ornstein_uhlenbeck'); finals = []
for k in range(300):
    m.set(x=2.0); tr = m.run(total=1.0); finals.append(tr['x'][-1])
xs = np.linspace(-1.5, 3, 200); mu, s2 = 2*np.exp(-1), 0.25*(1-np.exp(-2))
plt.hist(finals, bins=30, density=True, alpha=.5); plt.plot(xs, np.exp(-(xs-mu)**2/(2*s2))/np.sqrt(2*np.pi*s2), 'k')
plt.title('Ornstein-Uhlenbeck at t = 1: 300 runs vs Fokker-Planck');

from scipy.integrate import quad
from scipy.special import erfcx
siegert = lambda mu, sig: 1 / (np.sqrt(np.pi) * quad(lambda u: erfcx(-u), -mu/sig, (1-mu)/sig)[0])
m = load('lif_noise'); m.set(mu=0.8, sigma=0.3); tr = m.run(total=50)
v = np.asarray(tr['v']); n = (np.diff(v) < -0.5).sum()
print('spikes per membrane time constant: simulation', n / 50, ' Siegert', round(siegert(0.8, 0.3), 3))
plt.plot(tr.t[:20000], v[:20000]); plt.axhline(1, color='C1', ls='--'); plt.xlabel('time'); plt.ylabel('V');

# **Try:** sweep `mu` from 0.4 to 1.6 at `sigma` = 0.1, 0.3, 0.6 and compare the rates with Siegert's formula (Figure 7.2).
