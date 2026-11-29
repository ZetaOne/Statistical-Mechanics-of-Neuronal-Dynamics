# %% [markdown]
# # K4 · The mean exit time as a PDE
#
# A Langevin simulation gives one exit time per run. The **backward Kolmogorov equation** gives the mean exit time
# $T(\vec x)$ from *every* starting point at once:
# $$\vec F\cdot\nabla T + \tfrac{D}{2}\,\nabla^2T = -1, \qquad T = 0 \text{ on the absorbing boundary},
# \qquad \partial_nT = 0 \text{ on reflecting edges}.$$
#
# **Why it works.** Start at $\vec x$ and wait a short time $\delta t$. You have used up $\delta t$ and moved to
# $\vec x + \vec F\delta t + $ noise, so $T(\vec x) = \delta t + \langle T(\vec x + \delta\vec x)\rangle$.
# Expand to first order in $\delta t$ (Itô: the noise contributes $\frac D2\nabla^2T\,\delta t$) and the equation
# above drops out.
#
# Convention, as in *Statistical Mechanics* (12.1): $\dot{\vec x} = \vec F + \sqrt D\,\vec\xi$, noise variance $D$
# per unit time. Many texts write $\sqrt{2\varepsilon}$ instead; then $\varepsilon = D/2$.
#
# Run with `~/anaconda3/envs/simmcp/bin/python kit4_mean_exit_time.py` (dolfinx 0.9).

# %%
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid
from mpi4py import MPI
import ufl
from dolfinx import fem, mesh

D = 0.12
x0, x1, y0, y1 = -2.2, 1.0, -1.6, 1.6
V_ = lambda x, y: x ** 4 / 4 - x ** 2 / 2 + y ** 2 / 2       # double well in x, harmonic in y

# %% [markdown]
# ## The gradient test case
# $\vec F = -\nabla V$ with $V = x^4/4 - x^2/2 + y^2/2$: minima at $(\pm1, 0)$, a saddle at the origin, barrier
# $\Delta V = 1/4$. We absorb on the line $x = 1$ through the right-hand minimum.

# %%
msh = mesh.create_rectangle(MPI.COMM_SELF, [np.array([x0, y0]), np.array([x1, y1])], [160, 160], mesh.CellType.triangle)
Vh = fem.functionspace(msh, ("Lagrange", 1))
X = ufl.SpatialCoordinate(msh)
F = ufl.as_vector([X[0] - X[0] ** 3, -X[1]])
T_, v = ufl.TrialFunction(Vh), ufl.TestFunction(Vh)
# weak form: int (F.grad T) v - (D/2) grad T . grad v = - int v     (natural BC = reflecting)
a = (ufl.inner(F, ufl.grad(T_)) * v - D / 2 * ufl.inner(ufl.grad(T_), ufl.grad(v))) * ufl.dx
Bm = fem.assemble_matrix(fem.form(a)).to_scipy().tocsr()
rhs = -fem.assemble_vector(fem.form(v * ufl.dx)).array.copy()
xy = Vh.tabulate_dof_coordinates()[:, :2]

# %% [markdown]
# **Discrete maximum principle.** $T$ must be positive. A Galerkin matrix with drift can have negative off-diagonal
# entries (here: positive entries of $-B$), which break that guarantee. As in K3 we add the minimal symmetric
# artificial diffusion between offending node pairs; then $-B$ is an M-matrix with zero row sums, and with the
# Dirichlet rows it is invertible with a non-negative inverse: $T \ge 0$.

# %%
Bo = Bm.tocoo(); off = Bo.row != Bo.col
O = sp.coo_matrix((Bo.data[off], (Bo.row[off], Bo.col[off])), shape=Bm.shape).tocsr()
Dm = (-O).maximum(-O.T); Dm.data = np.maximum(Dm.data, 0); Dm.eliminate_zeros()      # offending pairs
Blow = (Bm + Dm - sp.diags(np.asarray(Dm.sum(axis=1)).ravel())).tolil()
print("corrected pairs:", Dm.nnz // 2)
absorb = np.where(np.abs(xy[:, 0] - x1) < 1e-9)[0]
for i in absorb:
    Blow.rows[i] = [i]; Blow.data[i] = [1.0]
rhs[absorb] = 0
Tlow = spla.spsolve(Blow.tocsc(), rhs)
Bg = Bm.tolil()
for i in absorb:
    Bg.rows[i] = [i]; Bg.data[i] = [1.0]
T = spla.spsolve(Bg.tocsc(), rhs)          # plain Galerkin: fine here, the cell Peclet number |F| h / D is below 1
print("min T: Galerkin", T.min(), " corrected", Tlow.min())

# %% [markdown]
# ## Three checks
# 1. **Exact.** Because $V$ separates and the $y$-edges reflect, $T$ depends on $x$ only and obeys a 1-D equation
#    with the classical solution $T(x) = \frac2D\int_x^1 e^{2V(z)/D}\int_{x_0}^z e^{-2V(w)/D}\,dw\,dz$.
# 2. **Eyring–Kramers** (this noise convention):
#    $T \approx \frac{2\pi}{|\lambda_s|}\sqrt{\frac{|\det H_s|}{\det H_a}}\;e^{2\Delta V/D}$, with $H$ the Hessian of $V$
#    at the saddle ($s$) and the minimum ($a$), $\lambda_s$ its negative eigenvalue at the saddle. Here
#    $|\lambda_s| = 1$, $\det H_s = -1$, $\det H_a = 2$.
# 3. **Langevin.** 400 Euler–Maruyama runs from the left minimum.

# %%
z = np.linspace(x0, x1, 200001)
inner = cumulative_trapezoid(np.exp(-2 * V_(z, 0) / D), z, initial=0)
G = cumulative_trapezoid(np.exp(2 * V_(z, 0) / D) * inner, z, initial=0)
Tex = lambda x: (2 / D) * (G[-1] - np.interp(x, z, G))
Tek = 2 * np.pi * np.sqrt(1 / 2) * np.exp(2 * 0.25 / D)
k = np.argmin(np.hypot(xy[:, 0] + 1, xy[:, 1]))

rng = np.random.default_rng(0)
n, dt = 400, 0.005
x = np.full(n, -1.0); y = np.zeros(n); te = np.full(n, np.nan); alive = np.ones(n, bool); t = 0.0
while alive.any():
    i = np.where(alive)[0]
    x[i] += (x[i] - x[i] ** 3) * dt + np.sqrt(D * dt) * rng.standard_normal(len(i))
    y[i] += -y[i] * dt + np.sqrt(D * dt) * rng.standard_normal(len(i))
    t += dt
    h = i[x[i] >= 1]; te[h] = t; alive[h] = False
print(f"T(-1, 0): FEM {T[k]:.1f}   exact {Tex(-1.0):.1f}   Eyring–Kramers {Tek:.1f}   "
      f"Langevin {te.mean():.1f} ± {te.std() / np.sqrt(n):.1f}")
print("largest |FEM - exact| / T: Galerkin", np.abs(T - Tex(xy[:, 0])).max() / Tex(-1.0),
      " corrected", np.abs(Tlow - Tex(xy[:, 0])).max() / Tex(-1.0))

# %% [markdown]
# The flux correction is not free: on this structured mesh of right-angled triangles the diagonal edges carry no
# diffusive coupling, so *every* drift term along them is "offending", and the added diffusion costs several per
# cent. Use it where the cell Péclet number exceeds 1 (the book figures use Delaunay meshes from gmsh, where it is
# almost inactive); here plain Galerkin is already positive.
#
# Eyring–Kramers is an asymptotic formula for $D \to 0$; at $D = 0.12$ it is about 12 % low (the exact value includes
# the next-order corrections). Repeat at $D = 0.08$ and watch the gap shrink.

# %%
import matplotlib.tri as mtri
tri = mtri.Triangulation(xy[:, 0], xy[:, 1], Vh.dofmap.list)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
c = ax[0].tricontourf(tri, T, levels=30); fig.colorbar(c, ax=ax[0], label="$T$")
ax[0].set_xlabel("$x$"); ax[0].set_ylabel("$y$"); ax[0].set_title("a plateau over the well, a cliff at the saddle")
xs = np.linspace(x0, x1, 300); sel = np.abs(xy[:, 1]) < 1e-9
ax[1].plot(xy[sel, 0], T[sel], ".", ms=3, label="FEM, $y = 0$"); ax[1].plot(xs, Tex(xs), "k-", lw=1, label="exact")
ax[1].axhline(Tek, ls=":", color="m", label="Eyring–Kramers"); ax[1].legend(); ax[1].set_xlabel("start $x$")
fig.tight_layout(); plt.show()

# %% [markdown]
# ## Exercises
# 1. Show that $T$ at the saddle is about half of $T$ at the minimum. Why half? (From the saddle a path goes either
#    way with equal probability.)
# 2. Make the problem non-separable: add a coupling $\gamma xy$ to $V$. Recompute the Hessians for Eyring–Kramers.
# 3. **Non-gradient.** Replace $\vec F$ by the Wilson–Cowan pair of *Wilson–Cowan* ch06 Figure 4 (see
#    `scripts/wilson-cowan/figs/add07_wcexit.py`), absorb on a small disc around the active state, and plot
#    $\log T(\text{rest})$ against $1/D$. The slope is a barrier, but of which landscape? Compare with
#    $-D\log p$ from a stationary Fokker–Planck solve (K3).
# 4. Why must the reflecting edges be far from the minimum compared with $\sqrt{D}$?
