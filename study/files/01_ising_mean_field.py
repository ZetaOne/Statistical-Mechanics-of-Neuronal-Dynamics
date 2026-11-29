# # 1. The Ising model and mean field (Chapters 0 and 2)
# **Picture first:** mean field is a crossing of $\tanh(\beta z J m)$ with the diagonal $m$; a pitchfork at $T_c = zJ$. The real 2-D lattice orders at $T_c = 2.27$.

import numpy as np, matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({"figure.figsize": (7, 4.2), "axes.spines.top": False, "axes.spines.right": False})

m = np.linspace(-1.2, 1.2, 400)
for T in [5, 4, 3]:
    plt.plot(m, np.tanh(4 * m / T), label=f'T = {T}')
plt.plot(m, m, 'k--'); plt.xlabel('m'); plt.legend(); plt.title('self-consistency m = tanh(4m/T)');

@njit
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
plt.xlabel('T'); plt.ylabel('|m|'); plt.legend();

# **Try:** add a small field $h$ to the energy change (`dE = 2*s*(nb + h)`) and watch the transition smear out.
