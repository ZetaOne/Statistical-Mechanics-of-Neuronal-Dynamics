# # 4. Chaos in random networks (Chapter 9)
# **Picture first:** the eigenvalues of $J$ fill a disc of radius $g$; the quiet state loses stability when the disc crosses $\mathrm{Re}\,\lambda = 1$, at $g = 1$.

import numpy as np, matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({"figure.figsize": (7, 4.2), "axes.spines.top": False, "axes.spines.right": False})

N = 500
def run(g, T=60, dt=0.05, seed=1):
    rng = np.random.default_rng(seed); J = rng.normal(0, g/np.sqrt(N), (N, N)); x = rng.normal(0, 1, N); X = []
    for _ in range(int(T/dt)):
        x = x + dt * (-x + J @ np.tanh(x)); X.append(x[:5].copy())
    return np.array(X)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
for ax, g in zip(axs, [0.8, 1.5, 3.0]):
    ax.plot(np.arange(1200)*0.05, run(g)); ax.set_title(f'g = {g}')

# **Try:** measure the variance of $x$ after transients for $g$ from 0.5 to 3 and compare with Figure 9.4b.
