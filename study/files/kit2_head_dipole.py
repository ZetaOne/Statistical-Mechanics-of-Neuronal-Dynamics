# %% [markdown]
# # K2. A dipole in a four-shell head: FEM against the series solution
#
# Companion to the Wilson–Cowan book, Chapter 17, "What an electrode records".
#
# **Picture it.** A patch of cortex with synchronised synaptic currents is a small current dipole: current
# leaves the tissue at one end and comes back at the other. The potential it sets up spreads through the brain,
# the cerebrospinal fluid (CSF), the skull and the scalp. Because the skull conducts about 80 times worse than
# the brain, the current spreads sideways under it, and the scalp sees a smeared copy of the source.
#
# In this notebook you
# 1. solve $\nabla\cdot(\sigma\nabla\phi) = -\sum_k I_k\,\delta(\vec x - \vec x_k)$ for a head made of four
#    concentric spheres, in two independent ways: a Legendre series and a finite-element (FEM) solve;
# 2. check the series against a closed form for one homogeneous sphere;
# 3. check the FEM against the series, and watch the error fall as the mesh is refined;
# 4. compute the head's **spatial transfer function**: how much of a cortical pattern of spherical-harmonic
#    degree $\ell$ reaches the scalp.
#
# Environment: the conda env `simmcp` (dolfinx 0.9, gmsh, petsc4py). Run cell by cell, or as a script:
# `~/anaconda3/envs/simmcp/bin/python scripts/simmcp/additions/kit2_head_dipole.py` (about 2 minutes with the
# default coarse mesh). Units are SI throughout.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import eval_legendre

RADII = [0.080, 0.082, 0.087, 0.092]     # brain, CSF, skull, scalp outer radii (m)  -- assumptions
SIGMA = [0.33, 1.79, 0.0042, 0.33]       # conductivities (S/m)                       -- assumptions

# %% [markdown]
# ## 1. The series solution
#
# Put a point current source $I$ on the $z$-axis at radius $r_0$ inside the brain. By symmetry the potential
# depends only on $r$ and the angle $\theta$ from the axis, and we expand it in Legendre polynomials,
# $\phi = \sum_\ell \phi_\ell(r) P_\ell(\cos\theta)$. In any shell where there is no source, Laplace's equation
# forces $\phi_\ell(r) = A r^\ell + B r^{-(\ell+1)}$: one growing and one decaying solution.
# Inside the brain (for $r > r_0$) the source adds its own known term, from the expansion
# $$\frac{1}{|\vec r - \vec r_0|} = \sum_\ell \frac{r_0^\ell}{r^{\ell+1}} P_\ell(\cos\theta),
# \qquad \phi_\ell^{\text{source}} = \frac{I}{4\pi\sigma_1}\frac{r_0^\ell}{r^{\ell+1}} .$$
# The coefficients follow from the physics at the boundaries:
# * at each interface, $\phi$ is continuous (no voltage jump) and $\sigma\,\partial_r\phi$ is continuous
#   (current that leaves one shell enters the next);
# * at the scalp, $\partial_r\phi = 0$ (no current flows into the air).
#
# That is $2N - 1$ linear equations for $2N - 1$ unknowns, for every $\ell$ separately. The $\ell = 0$ term
# carries net current and is dropped: any real source (a dipole) has none.
# Scaling the radial functions as $(r/R_i)^\ell$ and $(R_{i-1}/r)^{\ell+1}$ keeps every number between 0 and 1,
# so the solve is stable up to large $\ell$.

# %%
def sphere_coeffs(radii, sigmas, r0, lmax, r_eval, I=1.0):
    """Legendre coefficients c_l of the potential at radius r_eval from a point source I at r0 (innermost shell)."""
    R = np.asarray(radii, float); s = np.asarray(sigmas, float); N = len(R)
    S = I / (4 * np.pi * s[0])
    inner = np.r_[r0, R[:-1]]
    lay = min(int(np.searchsorted(R, r_eval * (1 - 1e-12))), N - 1)
    c = np.zeros(lmax + 1)
    for l in range(1, lmax + 1):
        def basis(i, w, r):                     # value and r * d/dr of basis w ('a' growing, 'b' decaying)
            f = (r / R[i]) ** l if w == "a" else (inner[i] / r) ** (l + 1)
            return f, (l if w == "a" else -(l + 1)) * f
        unknown = {(0, "a"): 0}
        for i in range(1, N):
            unknown[(i, "a")] = 2 * i - 1; unknown[(i, "b")] = 2 * i
        A = np.zeros((2 * N - 1, 2 * N - 1)); rhs = np.zeros(2 * N - 1)
        def add(row, i, w, r, sign, use_sigma):
            f, rf = basis(i, w, r)
            val = sign * (s[i] * rf if use_sigma else f)
            if (i, w) in unknown:
                A[row, unknown[(i, w)]] += val
            else:                                # the known source term in the brain
                rhs[row] -= (S / r0) * val
        for k in range(N - 1):                   # interface k | k+1
            for i, sign in ((k, 1), (k + 1, -1)):
                for w in "ab":
                    add(2 * k, i, w, R[k], sign, False)
                    add(2 * k + 1, i, w, R[k], sign, True)
        for w in "ab":                           # no current into the air
            add(2 * N - 2, N - 1, w, R[-1], 1, True)
        x = np.linalg.solve(A, rhs)
        c[l] = sum(((S / r0) if (lay, w) not in unknown else x[unknown[(lay, w)]]) * basis(lay, w, r_eval)[0] for w in "ab")
    return c


def potential(c, pts, src):
    """sum_l c_l P_l(cos gamma), gamma = angle between each point and the source."""
    cg = (pts @ src) / (np.linalg.norm(pts, axis=1) * np.linalg.norm(src))
    return sum(c[l] * eval_legendre(l, cg) for l in range(1, len(c)))

# %% [markdown]
# ## 2. Check the series: one homogeneous sphere
#
# With all four conductivities equal, the head is one sphere, and the series can be summed in closed form.
# On the surface, the source term plus the correction that cancels the radial current give
# $\phi_\ell = \frac{I}{4\pi\sigma}\frac{2\ell + 1}{\ell}\frac{t^\ell}{R}$, $t = r_0/R$. Using
# $\sum_\ell t^\ell P_\ell(x) = (1 - 2xt + t^2)^{-1/2}$ and its integral
# $\sum_{\ell\ge1} t^\ell P_\ell(x)/\ell = \ln\!\big[2/(1 - xt + \sqrt{1 - 2xt + t^2})\big]$,
# $$\phi = \frac{I}{4\pi\sigma}\Big[\frac{2}{d} - \frac{2}{R} + \frac1R\ln\frac{2}{1 - t\cos\gamma + d/R}\Big],
# \qquad d = |\vec r - \vec r_0| .$$
# The $2/d$ is the source doubled by the insulating boundary, the rest is the curvature correction.
# The two methods share nothing but the physics, so agreement to rounding error tests the linear algebra.

# %%
def homog_closed_form(R, sigma, src, pts, I=1.0):
    t = np.linalg.norm(src) / R
    d = np.linalg.norm(pts - src, axis=1)
    cg = (pts @ src) / (np.linalg.norm(pts, axis=1) * np.linalg.norm(src))
    return I / (4 * np.pi * sigma) * (2 / d - 2 / R + np.log(2 / (1 - t * cg + d / R)) / R)

R = RADII[-1]
th = np.linspace(0.01, np.pi, 300)
pts = R * np.c_[np.sin(th), 0 * th, np.cos(th)]
src = np.array([0, 0, 0.075])
cf = homog_closed_form(R, 0.33, src, pts)
ser = potential(sphere_coeffs(RADII, [0.33] * 4, 0.075, 300, R), pts, src)
print(f"series (4 equal shells) vs closed form: max error / peak = {np.max(abs(ser - cf)) / np.max(abs(cf)):.1e}")
# expected: about 1e-15

# %% [markdown]
# ## 3. The FEM solve
#
# The mesh: four nested gmsh spheres, fragmented so the interfaces are shared faces, with the two poles of a
# dipole (sources $\pm I$ 2 mm apart, 5 mm below the brain surface) embedded as mesh vertices. A point source at a
# vertex is then assembled exactly: put $I$ on that vertex's entry of the load vector (the vertex basis function
# is 1 there and all the others are 0, for P1 and for P2).
#
# The weak form is $\int \sigma\,\nabla\phi\cdot\nabla v\,dx = \sum_k I_k v(\vec x_k)$; the outer boundary needs
# nothing, because "no current into the air" is the natural (Neumann) condition. The potential is then only
# defined up to a constant, so we tell the solver about the constant null space and compare after removing the mean
# (the series has no $\ell = 0$ term, so its mean over the sphere is zero).

# %%
H_SURF, DEGREE = 6e-3, 1        # try 4e-3 and DEGREE = 2: the error falls from ~1.5% to ~0.1% (several minutes)

def build_mesh(src_pts, h):
    import gmsh
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    balls = [occ.addSphere(0, 0, 0, r) for r in RADII]
    occ.fragment([(3, b) for b in balls[1:]], [(3, balls[0])])
    pts = [occ.addPoint(*p) for p in src_pts]
    occ.synchronize()
    vols = sorted([t for _, t in gmsh.model.getEntities(3)], key=lambda t: gmsh.model.getBoundingBox(3, t)[3])
    for i, v in enumerate(vols):
        gmsh.model.addPhysicalGroup(3, [v], i + 1)        # 1 brain, 2 CSF, 3 skull, 4 scalp
    outer = [t for _, t in gmsh.model.getEntities(2) if abs(gmsh.model.getBoundingBox(2, t)[3] - RADII[-1]) < 1e-6]
    gmsh.model.addPhysicalGroup(2, outer, 1)
    gmsh.model.mesh.embed(0, pts, 3, vols[0])
    f = gmsh.model.mesh.field                             # fine near the sources, h in the shells, coarser deep down
    f.add("Distance", 1); f.setNumbers(1, "PointsList", pts)
    f.add("Threshold", 2)
    for k, v in dict(InField=1, SizeMin=0.5e-3, SizeMax=2.5 * h, DistMin=1.5e-3, DistMax=12e-3).items():
        f.setNumber(2, k, v)
    f.add("MathEval", 3)
    f.setString(3, "F", f"{h} + ({2.5 * h}-{h})*min(1, max(0, ({RADII[0] - 6e-3} - sqrt(x*x+y*y+z*z))/0.02))")
    f.add("Min", 4); f.setNumbers(4, "FieldsList", [2, 3]); f.setAsBackgroundMesh(4)
    for opt in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints", "MeshSizeFromCurvature"):
        gmsh.option.setNumber("Mesh." + opt, 0)
    gmsh.model.mesh.generate(3)
    return gmsh


def fem_head(sources, h=H_SURF, degree=DEGREE):
    from mpi4py import MPI
    from petsc4py import PETSc
    import ufl
    from dolfinx import fem
    from dolfinx.io import gmshio
    from dolfinx.fem.petsc import assemble_matrix
    gmsh = build_mesh([p for p, _ in sources], h)
    mesh, ct, ft = gmshio.model_to_mesh(gmsh.model, MPI.COMM_SELF, 0, gdim=3)[:3]
    gmsh.finalize()
    sig = fem.Function(fem.functionspace(mesh, ("DG", 0)))
    for tag, s in enumerate(SIGMA, start=1):
        sig.x.array[ct.find(tag)] = s
    V = fem.functionspace(mesh, ("Lagrange", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    A = assemble_matrix(fem.form(sig * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)); A.assemble()
    ns = PETSc.NullSpace().create(constant=True, comm=MPI.COMM_SELF); A.setNullSpace(ns)
    b = A.createVecLeft(); b.set(0.0)
    X = V.tabulate_dof_coordinates()
    for p, I in sources:
        b.setValue(int(np.argmin(np.linalg.norm(X - p, axis=1))), I, addv=True)
    b.assemble(); ns.remove(b)
    ksp = PETSc.KSP().create(MPI.COMM_SELF); ksp.setOperators(A); ksp.setType("cg")
    ksp.getPC().setType("hypre"); ksp.setTolerances(rtol=1e-11)
    phi = fem.Function(V); ksp.solve(b, phi.x.petsc_vec)
    mesh.topology.create_connectivity(2, 3)
    dofs = fem.locate_dofs_topological(V, 2, ft.find(1))            # scalp dofs
    print(f"FEM: {mesh.topology.index_map(3).size_local} cells, {V.dofmap.index_map.size_local} dofs, "
          f"{ksp.getIterationNumber()} CG iterations")
    return X[dofs], phi.x.array[dofs]

r0, dd = 0.075, 2e-3
radial = [(np.array([0, 0, r0 + dd / 2]), 1.0), (np.array([0, 0, r0 - dd / 2]), -1.0)]
Xs, v = fem_head(radial)
ser = sum(I * potential(sphere_coeffs(RADII, SIGMA, np.linalg.norm(p), 300, R), Xs, p) for p, I in radial)
v = v - np.mean(v - ser)
err = np.sqrt(np.mean((v - ser) ** 2) / np.mean(ser ** 2))
print(f"FEM vs series on the scalp: relative L2 error {100 * err:.2f}%")
# reference values (book figure ch17_eeg): P1 h=6 mm 1.5%, 4 mm 0.91%, 3 mm 0.85%; P2 h=6 mm 0.24%, 4 mm 0.10%

# %%
ang = np.degrees(np.arctan2(np.hypot(Xs[:, 0], Xs[:, 1]), Xs[:, 2]))
o = np.argsort(ang)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(ang[o], 1e-3 * ser[o] / dd, "-", label="series")
ax.plot(ang[o][::5], 1e-3 * v[o][::5] / dd, "o", ms=2.5, mfc="none", label=f"FEM P{DEGREE}")
ax.set_xlabel("angle from the dipole (degrees)"); ax.set_ylabel("µV per nA·m"); ax.legend()
ax.set_title("radial dipole, scalp potential")
plt.show()

# %% [markdown]
# **Why P1 stalls near 0.9%.** The error now comes from the region round the point sources, where the potential
# is singular and P1 cannot follow it (we kept the element size there fixed at 0.5 mm). P2 elements, or a finer
# mesh at the sources, remove it. Refining the shells alone does not.
#
# ## 4. The spatial transfer function
#
# Now a whole sheet of radial dipoles at radius $r_0$ (2 mm under the brain surface), with moment density
# $m(\Omega) = Y_\ell^m(\Omega)$. A radial dipole is the derivative of a point source with respect to $r_0$, and
# the coefficients scale as $r_0^\ell$, so the radial-dipole coefficient is $k_\ell = (\ell/r_0)\,c_\ell$.
# Adding up the sheet with the Funk–Hecke formula gives the scalp potential per unit pattern,
# $$H_\ell = \frac{4\pi r_0^2}{2\ell + 1}\,k_\ell .$$
# Plot $H_\ell/H_1$: the fraction of a pattern of degree $\ell$ that survives, relative to the broadest pattern.
# On the cortex, degree $\ell$ means a wavelength of about $2\pi r_0/\sqrt{\ell(\ell+1)}$.

# %%
r0s, L = 0.078, 120
l = np.arange(L + 1)
def H(sig, r_eval):
    c = sphere_coeffs(RADII, sig, r0s, L, r_eval)
    return 4 * np.pi * r0s ** 2 * (l / r0s) * c / (2 * l + 1)
curves = {"brain surface": H(SIGMA, RADII[0]), "homogeneous sphere, scalp": H([0.33] * 4, R),
          "4 shells, scalp": H(SIGMA, R)}
fig, ax = plt.subplots(figsize=(7, 4))
for k, h in curves.items():
    ax.semilogy(l[1:], h[1:] / h[1], label=k)
    print(f"{k}: H_l/H_1 falls below 1/2 at l = {np.argmax(h[1:] / h[1] < 0.5) + 1}, "
          f"below 1/10 at l = {np.argmax(h[1:] / h[1] < 0.1) + 1}")
ax.set_xlabel("degree $\\ell$"); ax.set_ylabel("$H_\\ell / H_1$"); ax.set_ylim(1e-7, 2); ax.legend()
plt.show()
# expected: four shells: 1/2 at l = 3, 1/10 at l = 6 (wavelength about 8 cm); brain surface: l = 9 and 39

# %% [markdown]
# ## Exercises
# 1. Sweep the skull conductivity from 0.0042 to 0.0165 S/m (a ratio brain:skull from 80 down to 20). How do the
#    scalp peak of a radial dipole and the $\ell$ at which $H_\ell/H_1 = 1/10$ change?
# 2. Replace the radial pair by a tangential one (poles at the same depth, 2 mm apart sideways) and compare the
#    peak scalp potential with the radial case. (Book value at 5 mm depth: radial 0.24, tangential 0.10 µV per nA·m.)
# 3. Move the dipole deeper ($r_0 = 6$ cm). Which falls faster with depth, the radial or the tangential scalp peak?
# 4. Set `DEGREE = 2` and `H_SURF = 4e-3`, and check that the error falls to about 0.1%. Then keep P1, make the
#    mesh finer only near the sources (`SizeMin`), and see which change helps more.
