"""Addition 18 (SM ch07, stretch): LIF with a filtered (coloured) synaptic current -- a 2-D population density.

Model (time in membrane time constants, threshold 1, reset 0, no refractory period, as in SM (7.1)):
    dV/dt = -V + mu + I,      tau_s dI/dt = -I + sigma xi(t)
As tau_s -> 0, I -> sigma xi and this becomes SM (7.1). The density P(V, I) obeys
    dP/dt = -d_V[(-V + mu + I) P] + d_I[(I / tau_s) P] + (sigma^2 / 2 tau_s^2) d_I^2 P,
with NO diffusion in V. The threshold V = 1 absorbs only where the drift there is positive (I > 1 - mu); the flux leaving
at (1, I) re-enters at (0, I) (the current is not reset).

Solver: finite volumes (not FEniCSx: for a pure-advection direction an upwind finite-volume scheme is the natural,
conservative and positive choice). Upwind fluxes in V; Scharfetter-Gummel fluxes in I; stationary state from a sparse
direct solve with one row replaced by the normalisation. Two V grids are used and Richardson-extrapolated (upwinding is
first order).

Comparisons: (i) Monte Carlo (Numba) of the same neurons; (ii) Siegert's white-noise rate SM (7.3);
(iii) the Brunel-Sergi (1998) / Fourcaud-Brunel (2002) small-tau_s result: the white-noise rate with threshold and reset
both shifted up by  sigma * |zeta(1/2)| / sqrt(2) * sqrt(tau_s / tau_m)  (zeta = Riemann zeta). The prefactor is tested,
not assumed: the simulations decide.

Run (project venv):  flock /tmp/figkit-sm.lock .venv/bin/python scripts/statmech-neuro/figs/add18_lif2d.py
"""
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import numba as nb
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.special import erfcx, zeta
from scipy.integrate import quad
import matplotlib.pyplot as plt
import figkit as K

MU, SIG = 0.8, 0.3
ALPHA2 = abs(zeta(0.5)) / np.sqrt(2)          # 1.0326...
KS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.4]


def siegert(mu, sig, vth=1.0, vr=0.0):
    """SM (7.3) with tau_ref = 0; e^{u^2}(1 + erf u) = erfcx(-u) for numerical stability"""
    val, _ = quad(lambda u: erfcx(-u), (vr - mu) / sig, (vth - mu) / sig, limit=200)
    return 1.0 / (np.sqrt(np.pi) * val)


def bern(x):
    """Bernoulli function x / (e^x - 1)"""
    x = np.asarray(x, float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-8
    out[nz] = x[nz] / np.expm1(x[nz])
    return out


def fv_stationary(mu, sig, ts, nV=400, nI=160, Vmin=None, nsd=5.5):
    sI = sig / np.sqrt(2 * ts)                      # stationary std of I
    Vmin = Vmin if Vmin is not None else min(-0.6, mu - 6 * sig / np.sqrt(2))
    Ie = np.linspace(-nsd * sI, nsd * sI, nI + 1); Ic = 0.5 * (Ie[1:] + Ie[:-1]); hI = Ie[1] - Ie[0]
    Ve = np.linspace(Vmin, 1.0, nV + 1); Vc = 0.5 * (Ve[1:] + Ve[:-1]); hV = Ve[1] - Ve[0]
    D = sig ** 2 / (2 * ts ** 2)
    idx = lambda i, j: i * nI + j                   # i: V cell, j: I cell
    rows, cols, vals = [], [], []

    def add(r, c, v):
        rows.append(r); cols.append(c); vals.append(v)
    # V direction (upwind), interior faces i+1/2 for i = 0..nV-2
    for i in range(nV - 1):
        a = -Ve[i + 1] + mu + Ic                    # drift at the face, per I row
        ap, am = np.maximum(a, 0), np.minimum(a, 0)
        for j in range(nI):
            L, R = idx(i, j), idx(i + 1, j)
            # flux F = ap P_L + am P_R from L to R
            add(L, L, -ap[j] / hV); add(L, R, -am[j] / hV)
            add(R, L, ap[j] / hV); add(R, R, am[j] / hV)
    # threshold face: outflow where a > 0, re-injected into the cell containing V = 0 (same I)
    a1 = np.maximum(-1.0 + mu + Ic, 0)
    i0 = int(np.searchsorted(Ve, 0.0) - 1)
    for j in range(nI):
        L = idx(nV - 1, j)
        add(L, L, -a1[j] / hV)
        add(idx(i0, j), L, a1[j] / hV)
    # I direction: Scharfetter-Gummel, drift b = -I / ts at the face, zero flux at the outer faces
    for j in range(nI - 1):
        b = -Ie[j + 1] / ts
        Pe = b * hI / D
        cL, cR = D / hI * bern(-Pe), D / hI * bern(Pe)   # F = cL P_j - cR P_{j+1}
        for i in range(nV):
            L, R = idx(i, j), idx(i, j + 1)
            add(L, L, -cL / hI); add(L, R, cR / hI)
            add(R, L, cL / hI); add(R, R, -cR / hI)
    n = nV * nI
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    # normalisation replaces one (redundant) balance equation
    A = sp.vstack([sp.csr_matrix(np.full((1, n), hV * hI)), A[1:]]).tocsc()
    rhs = np.zeros(n); rhs[0] = 1.0
    P = sla.spsolve(A.tocsc(), rhs).reshape(nV, nI)
    rate = np.sum(a1 * P[-1]) * hI
    return dict(P=P, Vc=Vc, Ic=Ic, rate=rate, hV=hV, hI=hI, minP=P.min())


@nb.njit(parallel=True, cache=True)
def simulate(mu, sig, ts, n, T, dt, seed, nbins, Vlo):
    """exact OU update for I; V integrated exactly over each step with I held at its midpoint value"""
    spikes = np.zeros(n)
    hist = np.zeros((n, nbins))
    eI = np.exp(-dt / ts); sdI = sig / np.sqrt(2 * ts) * np.sqrt(1 - eI ** 2)
    eV = np.exp(-dt)
    nsteps = int(T / dt); ntherm = int(5.0 / dt)
    for k in nb.prange(n):
        np.random.seed(seed + k)
        V = 0.0; I = sig / np.sqrt(2 * ts) * np.random.standard_normal()
        for s in range(nsteps):
            I1 = I * eI + sdI * np.random.standard_normal()
            Im = 0.5 * (I + I1)
            V = (mu + Im) + (V - mu - Im) * eV
            I = I1
            if V >= 1.0:
                V = 0.0
                if s >= ntherm:
                    spikes[k] += 1
            if s >= ntherm and s % 50 == 0:
                b = int((V - Vlo) / (1.0 - Vlo) * nbins)
                if 0 <= b < nbins:
                    hist[k, b] += 1
    return spikes.sum() / (n * (T - 5.0)), hist.sum(0)


def main():
    t0 = time.time()
    nu_w = siegert(MU, SIG)
    print(f"white noise (Siegert): nu = {nu_w:.5f};  shift coefficient |zeta(1/2)|/sqrt2 = {ALPHA2:.5f}")
    rows = []
    store = {}
    for k in KS:
        r1 = fv_stationary(MU, SIG, k, nV=300, nI=140)
        r2 = fv_stationary(MU, SIG, k, nV=600, nI=140)
        r_ex = 2 * r2["rate"] - r1["rate"]           # Richardson (first order in hV)
        dt = min(k / 25, 2e-3)
        nus, hst = simulate(MU, SIG, k, 20000, 45.0, dt, 17, 120, -0.6)
        shift = SIG * ALPHA2 * np.sqrt(k)
        nu_bs = siegert(MU, SIG, 1 + shift, shift)
        rows.append((k, r1["rate"], r2["rate"], r_ex, nus, nu_bs))
        print(f"tau_s = {k:5.2f}: FV {r1['rate']:.5f} (nV=300), {r2['rate']:.5f} (nV=600), extrap. {r_ex:.5f}; "
              f"sim {nus:.5f}; Brunel-Sergi {nu_bs:.5f}; min P = {r2['minP']:.1e}  ({time.time()-t0:.0f} s)", flush=True)
        store[k] = (r2, hst)
    rows = np.array(rows)
    # stochastic error of the simulated rate: Poisson-like count error (an upper-ish estimate for these regular trains)
    nspk = rows[:, 4] * 20000 * 40.0
    err = rows[:, 4] / np.sqrt(nspk)
    print("relative sampling error of simulated rates ~", np.round(err / rows[:, 4], 4))

    K.savedata("ch07_coloured", ks=rows[:, 0], fv300=rows[:, 1], fv600=rows[:, 2], fv=rows[:, 3], sim=rows[:, 4],
               bs=rows[:, 5], nu_white=nu_w, P=store[0.1][0]["P"], Vc=store[0.1][0]["Vc"], Ic=store[0.1][0]["Ic"])

    # ---------------- figure
    fig, axs = plt.subplots(1, 3, figsize=(13.6, 4.2), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    r, hst = store[0.1]
    ax = axs[0]
    Vc, Ic, P = r["Vc"], r["Ic"], r["P"]
    sel = Vc > -0.45
    im = ax.pcolormesh(Vc[sel], Ic, P[sel].T, cmap="magma_r", shading="auto")
    ax.axvline(1, color=K.ORANGE, lw=1.4, ls="--"); ax.axvline(0, color=K.GREY, lw=1, ls=":")
    ax.axhline(1 - MU, color=K.ACC, lw=1.2)
    ax.annotate("threshold absorbs only\nwhere $I > 1 - \\mu$", xy=(1.0, 1.3), xytext=(0.12, 1.75), fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=K.INK, lw=0.8), color=K.INK, bbox=K.BOX)
    ax.text(0.05, -1.9, "re-injection at $V = 0$, same $I$", fontsize=8.5, color=K.INK, bbox=K.BOX)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("membrane potential $V$"); ax.set_ylabel("synaptic current $I$")
    ax.set_title("stationary density $P(V, I)$, $\\tau_s = 0.1\\,\\tau_m$")
    ax = axs[1]
    PV = P.sum(1) * r["hI"]
    edges = np.linspace(-0.6, 1.0, 121); cen = 0.5 * (edges[1:] + edges[:-1])
    hn = hst / (hst.sum() * (edges[1] - edges[0]))
    ax.bar(cen, hn, width=edges[1] - edges[0], color=K.BLUE, alpha=0.45, label="20 000 simulated neurons")
    ax.plot(Vc, PV, color=K.INK, lw=2.2, label="2-D density, integrated over $I$")
    from_white = None
    ax.axvline(1, color=K.ORANGE, lw=1.2, ls="--")
    ax.set_xlim(-0.6, 1.05); ax.set_xlabel("membrane potential $V$"); ax.set_ylabel("density $P(V)$")
    ax.set_title("the density no longer vanishes at threshold")
    ax.legend(fontsize=8.3, loc="upper left")
    ax = axs[2]
    sk = np.sqrt(rows[:, 0])
    ax.plot(sk, rows[:, 3], "s-", color=K.INK, ms=5, lw=1.6, label="2-D density (finite volumes)")
    ax.errorbar(sk, rows[:, 4], 2 * err, fmt="o", color=K.ACC2, ms=6, mec="k", mew=0.5, capsize=2, label="simulation")
    kk = np.linspace(0, np.sqrt(KS[-1]), 60)
    ax.plot(kk, [siegert(MU, SIG, 1 + SIG * ALPHA2 * x, SIG * ALPHA2 * x) for x in kk], color=K.ORANGE, lw=1.8, ls="--",
            label="white-noise rate, threshold shifted\nby $\\sigma\\,|\\zeta(1/2)|\\sqrt{\\tau_s/2\\tau_m}$")
    ax.plot([0], [nu_w], "*", color=K.ORANGE, ms=13, mec="k", label="white noise (Siegert)")
    ax.set_xlabel("$\\sqrt{\\tau_s / \\tau_m}$"); ax.set_ylabel("firing rate (per $\\tau_m$)")
    ax.set_title(f"filtering lowers the rate ($\\mu = {MU}$, $\\sigma = {SIG}$)")
    ax.legend(fontsize=8.0, loc="lower left")
    fig.tight_layout()
    K.save(fig, "ch07_coloured", wide=True)


if __name__ == "__main__":
    main()
