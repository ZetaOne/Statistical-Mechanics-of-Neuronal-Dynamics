# # 5. Branching processes and avalanches (Chapter 13)
# **Picture first:** each active unit triggers $\sigma$ more on average. At $\sigma = 1$ cascades have no typical size: $P(s) \propto s^{-3/2}$.

import numpy as np, matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({"figure.figsize": (7, 4.2), "axes.spines.top": False, "axes.spines.right": False})

@njit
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
plt.xlabel('avalanche size'); plt.ylabel('P(s)'); plt.legend();

# **Try:** record only a random 10% of the activations in each avalanche and see the power law bend (Figure 13.4).
