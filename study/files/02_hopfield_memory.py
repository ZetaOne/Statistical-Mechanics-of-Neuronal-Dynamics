# # 2. Hopfield memory (Chapters 4 and 5)
# **Picture first:** memories are valleys of the energy $E = -\frac N2\sum_\mu m_\mu^2$; recall rolls downhill. Too many patterns ($P/N > 0.138$) and recall collapses.

import numpy as np, matplotlib.pyplot as plt
from numba import njit
plt.rcParams.update({"figure.figsize": (7, 4.2), "axes.spines.top": False, "axes.spines.right": False})

@njit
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
plt.xlabel('load P/N'); plt.ylabel('final overlap'); plt.title('starting at a stored pattern');

# **Try:** start from a pattern with 30% of bits flipped and map the basin size against load.
