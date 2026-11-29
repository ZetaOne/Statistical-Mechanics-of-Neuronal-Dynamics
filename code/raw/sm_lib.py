"""Shared numerics for 'Statistical Mechanics of Neuronal Dynamics'.

Two kinds of tools:
  * models as XPP .ode text, run with XPPAUT through pyauto-xpp (ODEs, small networks, Langevin equations);
  * Numba kernels for large stochastic simulations that XPP is not built for (Ising lattices, Glauber dynamics,
    Gillespie runs, big spiking networks, branching processes).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "wilson-cowan"))      # the Wilson–Cowan library (theta networks, helpers)
import pyxpp  # noqa: E402

NUM = "@ meth=cvode,tol=1e-9,atol=1e-9,dt=0.02,total=100,maxstor=500000,bound=100000\n"

MODELS = {
    # Ornstein-Uhlenbeck process: the linear Langevin equation
    "ou": """# Ornstein-Uhlenbeck process  x' = -k x + sqrt(D) xi
wiener w
x'=-k*x+sqrt(d)*w
par k=1,d=0.5
init x=2
@ meth=euler,dt=0.005,total=10,maxstor=200000,bound=1000
""",
    # leaky integrate-and-fire with white-noise input (threshold/reset by a global flag)
    "lif_noise": """# leaky integrate-and-fire neuron with noisy input
wiener w
v'=(-v+mu+sigma*sqrt(tau)*w)/tau
global 1 v-vth {v=vr}
par tau=1,mu=0.8,sigma=0.3,vth=1,vr=0
init v=0
@ meth=euler,dt=0.001,total=50,maxstor=200000,bound=1000
""",
}


def load(name, extra="", **pars):
    m = pyxpp.load(text=MODELS[name] + extra + "done\n")
    if pars:
        m.set(**pars)
    return m


def load_text(text, **pars):
    m = pyxpp.load(text=text)
    if pars:
        m.set(**pars)
    return m


# --------------------------------------------------------------------------------------------------
# Ising model
@njit(cache=True)
def ising2d_metropolis(s, beta, J, h, sweeps, seed):
    """Metropolis sweeps of a periodic L x L Ising lattice of +-1 spins (in place). Returns magnetisation per sweep."""
    np.random.seed(seed)
    L = s.shape[0]
    mags = np.empty(sweeps)
    for sw in range(sweeps):
        for _ in range(L * L):
            i = np.random.randint(L); j = np.random.randint(L)
            nb = s[(i + 1) % L, j] + s[(i - 1) % L, j] + s[i, (j + 1) % L] + s[i, (j - 1) % L]
            dE = 2.0 * s[i, j] * (J * nb + h)
            if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                s[i, j] = -s[i, j]
        mags[sw] = s.mean()
    return mags


def mean_field_m(beta, J=1.0, h=0.0, z=4):
    """Solutions of the mean-field self-consistency m = tanh(beta (z J m + h)) (all roots in [-1, 1])."""
    m = np.linspace(-1, 1, 20001)
    g = np.tanh(beta * (z * J * m + h)) - m
    roots = []
    for k in np.where(np.diff(np.sign(g)) != 0)[0]:
        a, b = m[k], m[k + 1]
        for _ in range(60):
            c = 0.5 * (a + b)
            if np.sign(np.tanh(beta * (z * J * a + h)) - a) * np.sign(np.tanh(beta * (z * J * c + h)) - c) <= 0:
                b = c
            else:
                a = c
        roots.append(0.5 * (a + b))
    if abs(g[len(g) // 2]) < 1e-12:
        roots.append(0.0)
    return sorted(set(np.round(roots, 10)))


# --------------------------------------------------------------------------------------------------
# Independent binary neurons (law of large numbers)
@njit(cache=True)
def binary_population(N, p_on, p_off, steps, seed):
    """N independent two-state neurons (off->on with prob p_on, on->off with p_off per step). Returns fraction on."""
    np.random.seed(seed)
    s = np.zeros(N, np.int8)
    out = np.empty(steps)
    for t in range(steps):
        for i in range(N):
            if s[i] == 0:
                if np.random.random() < p_on:
                    s[i] = 1
            else:
                if np.random.random() < p_off:
                    s[i] = 0
        out[t] = s.mean()
    return out


@njit(cache=True)
def gillespie_two_state(N, a, b, T, n0, dt_out, seed):
    """Exact simulation of N independent two-state neurons: off->on at rate a, on->off at rate b.
    Returns the number on, sampled every dt_out."""
    np.random.seed(seed)
    nout = int(T / dt_out)
    out = np.empty(nout)
    n = n0; t = 0.0; k = 0
    while k < nout:
        up = a * (N - n); dn = b * n; tot = up + dn
        tau = -np.log(np.random.random()) / tot
        while k < nout and k * dt_out < t + tau:
            out[k] = n; k += 1
        t += tau
        if np.random.random() * tot < up:
            n += 1
        else:
            n -= 1
    return out


# --------------------------------------------------------------------------------------------------
# Hopfield networks (Hebbian couplings, Glauber dynamics)
def hebb(xi):
    """Hebbian couplings J = (1/N) sum_mu xi^mu xi^mu^T with zero diagonal; xi: (P, N) of +-1."""
    N = xi.shape[1]
    J = xi.T @ xi / N
    np.fill_diagonal(J, 0.0)
    return J


@njit(cache=True)
def glauber(J, s, beta, sweeps, seed, xi):
    """Asynchronous Glauber dynamics: random spin i set to +1 with prob 1/(1+exp(-2 beta h_i)).
    Returns overlaps with each pattern (sweeps+1, P) and energy per spin (sweeps+1)."""
    np.random.seed(seed)
    N = s.shape[0]; P = xi.shape[0]
    h = J @ s.astype(np.float64)
    ov = np.empty((sweeps + 1, P)); en = np.empty(sweeps + 1)
    for mu in range(P):
        ov[0, mu] = (xi[mu] * s).sum() / N
    en[0] = -0.5 * (s * h).sum() / N
    for sw in range(sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            if beta > 1e8:
                new = 1 if h[i] >= 0 else -1
            else:
                new = 1 if np.random.random() < 1.0 / (1.0 + np.exp(-2.0 * beta * h[i])) else -1
            if new != s[i]:
                d = new - s[i]
                s[i] = new
                for j in range(N):
                    h[j] += J[j, i] * d
        for mu in range(P):
            ov[sw + 1, mu] = (xi[mu] * s).sum() / N
        en[sw + 1] = -0.5 * (s * h).sum() / N
    return ov, en


# --------------------------------------------------------------------------------------------------
# Leaky integrate-and-fire: theory (Siegert, Brunel's stationary density) and simulations
def siegert(mu, sigma, tau=1.0, vth=1.0, vr=0.0, tref=0.0):
    """Stationary rate of tau V' = -V + mu + sigma sqrt(tau) xi with threshold vth, reset vr, refractory tref."""
    from scipy.integrate import quad
    from scipy.special import erfcx
    lo, hi = (vr - mu) / sigma, (vth - mu) / sigma
    # integrand e^{u^2}(1 + erf u) = erfcx(-u), numerically stable
    I = quad(lambda u: erfcx(-u), lo, hi, limit=200)[0]
    return 1.0 / (tref + tau * np.sqrt(np.pi) * I)


def lif_density(V, mu, sigma, tau=1.0, vth=1.0, vr=0.0, tref=0.0):
    """Brunel's stationary membrane-potential density (2000, eq. 22-type), normalised over V < vth."""
    from scipy.integrate import quad
    from scipy.special import erfcx
    nu = siegert(mu, sigma, tau, vth, vr, tref)
    out = np.zeros_like(V)
    yth, yr = (vth - mu) / sigma, (vr - mu) / sigma
    for k, v in enumerate(V):
        y = (v - mu) / sigma
        if y >= yth:
            continue
        lo = max(y, yr)
        # P(V) = 2 nu tau / sigma * exp(-y^2) * int_{lo}^{yth} exp(u^2) du
        I = quad(lambda u: np.exp(u * u - y * y), lo, yth, limit=200)[0]
        out[k] = 2 * nu * tau / sigma * I
    return out, nu


@njit(cache=True)
def lif_population(N, mu, sigma, tau, vth, vr, T, dt, seed):
    """N independent noisy LIF neurons (Euler-Maruyama). Returns spike count per step and final voltages."""
    np.random.seed(seed)
    V = np.random.random(N) * vth
    n = int(T / dt)
    counts = np.zeros(n)
    sq = sigma * np.sqrt(dt / tau)
    samples = np.empty(0)
    for k in range(n):
        for i in range(N):
            V[i] += dt / tau * (mu - V[i]) + sq * np.random.randn()
            if V[i] >= vth:
                V[i] = vr
                counts[k] += 1
    return counts, V


@njit(cache=True)
def lif_inhibitory_network(N, C, J, mu, sigma, tau, vth, vr, tref, delay, T, dt, seed):
    """Sparse inhibitory LIF network (after Brunel & Hakim 1999): each neuron receives C random inhibitory inputs
    of size J (voltage jump, J > 0 means inhibition), transmitted with a delay, plus Gaussian white external input
    with mean mu and noise sigma. Returns spike times and neuron ids (arrays) and the population rate per step."""
    np.random.seed(seed)
    pre = np.empty((N, C), np.int64)
    for i in range(N):
        for c in range(C):
            pre[i, c] = np.random.randint(N)
    # post-synaptic lists
    cnt = np.zeros(N, np.int64)
    for i in range(N):
        for c in range(C):
            cnt[pre[i, c]] += 1
    start = np.zeros(N + 1, np.int64)
    for j in range(N):
        start[j + 1] = start[j] + cnt[j]
    post = np.empty(start[N], np.int64)
    fill = start[:N].copy()
    for i in range(N):
        for c in range(C):
            j = pre[i, c]
            post[fill[j]] = i
            fill[j] += 1
    n = int(T / dt); dsteps = int(delay / dt); rsteps = int(tref / dt)
    buf = np.zeros((dsteps + 1, N))
    V = np.random.random(N) * vth
    refr = np.zeros(N, np.int64)
    rate = np.zeros(n)
    sp_t = np.empty(N * 200); sp_i = np.empty(N * 200, np.int64); ns = 0
    sq = sigma * np.sqrt(dt / tau)
    for k in range(n):
        slot = k % (dsteps + 1)
        for i in range(N):
            if refr[i] > 0:
                refr[i] -= 1
                buf[slot, i] = 0.0
                continue
            V[i] += dt / tau * (mu - V[i]) + sq * np.random.randn() - J * buf[slot, i]
            buf[slot, i] = 0.0
            if V[i] >= vth:
                V[i] = vr
                refr[i] = rsteps
                rate[k] += 1
                if ns < sp_t.shape[0]:
                    sp_t[ns] = k * dt; sp_i[ns] = i; ns += 1
                tgt = (k + dsteps) % (dsteps + 1)
                for q in range(start[i], start[i + 1]):
                    buf[tgt, post[q]] += 1.0
    return sp_t[:ns], sp_i[:ns], rate / (N * dt)


@njit(cache=True)
def lif_ei_network(NE, NI, KE, KI, J, g, mu0, sigma0, tref, delay, T, dt, seed, rec):
    """Excitatory-inhibitory LIF network with fixed in-degrees (KE excitatory, KI inhibitory inputs per neuron).
    E spikes kick +J, I spikes kick -g J (voltage jumps, after a delay). External input: mean mu0, noise sigma0.
    tau = 1, threshold 1, reset 0. Returns (rate_E, rate_I) per step, spike times/ids (first 400 E neurons),
    and the excitatory and inhibitory input (sum of kicks per step) received by neuron `rec`."""
    np.random.seed(seed)
    N = NE + NI
    preE = np.empty((N, KE), np.int64); preI = np.empty((N, KI), np.int64)
    for i in range(N):
        for c in range(KE):
            preE[i, c] = np.random.randint(NE)
        for c in range(KI):
            preI[i, c] = NE + np.random.randint(NI)
    # build outgoing lists
    cnt = np.zeros(N, np.int64)
    for i in range(N):
        for c in range(KE):
            cnt[preE[i, c]] += 1
        for c in range(KI):
            cnt[preI[i, c]] += 1
    start = np.zeros(N + 1, np.int64)
    for j in range(N):
        start[j + 1] = start[j] + cnt[j]
    post = np.empty(start[N], np.int64)
    fill = start[:N].copy()
    for i in range(N):
        for c in range(KE):
            j = preE[i, c]; post[fill[j]] = i; fill[j] += 1
        for c in range(KI):
            j = preI[i, c]; post[fill[j]] = i; fill[j] += 1
    n = int(T / dt); ds = int(delay / dt); rs = int(tref / dt)
    bufE = np.zeros((ds + 1, N)); bufI = np.zeros((ds + 1, N))
    V = np.random.random(N)
    refr = np.zeros(N, np.int64)
    rE = np.zeros(n); rI = np.zeros(n)
    inE = np.zeros(n); inI = np.zeros(n)
    sp_t = np.empty(400 * 400); sp_i = np.empty(400 * 400, np.int64); ns = 0
    sq = sigma0 * np.sqrt(dt)
    for k in range(n):
        slot = k % (ds + 1)
        inE[k] = bufE[slot, rec] * J; inI[k] = bufI[slot, rec] * g * J
        for i in range(N):
            e = bufE[slot, i]; q = bufI[slot, i]
            bufE[slot, i] = 0.0; bufI[slot, i] = 0.0
            if refr[i] > 0:
                refr[i] -= 1
                continue
            V[i] += dt * (mu0 - V[i]) + sq * np.random.randn() + J * e - g * J * q
            if V[i] >= 1.0:
                V[i] = 0.0; refr[i] = rs
                if i < NE:
                    rE[k] += 1
                    if i < 400 and ns < sp_t.shape[0]:
                        sp_t[ns] = k * dt; sp_i[ns] = i; ns += 1
                else:
                    rI[k] += 1
                tgt = (k + ds) % (ds + 1)
                for p in range(start[i], start[i + 1]):
                    if i < NE:
                        bufE[tgt, post[p]] += 1.0
                    else:
                        bufI[tgt, post[p]] += 1.0
    return rE / (NE * dt), rI / (NI * dt), sp_t[:ns], sp_i[:ns], inE / dt, inI / dt


@njit(cache=True)
def ising2d_metropolis_E(s, beta, J, h, sweeps, seed):
    """As ising2d_metropolis, but also returns the energy per spin after each sweep."""
    np.random.seed(seed)
    L = s.shape[0]
    mags = np.empty(sweeps); ens = np.empty(sweeps)
    for sw in range(sweeps):
        for _ in range(L * L):
            i = np.random.randint(L); j = np.random.randint(L)
            nb = s[(i + 1) % L, j] + s[(i - 1) % L, j] + s[i, (j + 1) % L] + s[i, (j - 1) % L]
            dE = 2.0 * s[i, j] * (J * nb + h)
            if dE <= 0.0 or np.random.random() < np.exp(-beta * dE):
                s[i, j] = -s[i, j]
        E = 0.0
        for i in range(L):
            for j in range(L):
                E -= J * s[i, j] * (s[(i + 1) % L, j] + s[i, (j + 1) % L]) + h * s[i, j]
        mags[sw] = s.mean(); ens[sw] = E / (L * L)
    return mags, ens


def correlation_function(s, rmax):
    """Connected spin-spin correlation C(r) along lattice axes (periodic), averaged over sites and both axes."""
    m = s.mean()
    C = np.empty(rmax)
    for r in range(rmax):
        C[r] = 0.5 * (np.mean(s * np.roll(s, r, 0)) + np.mean(s * np.roll(s, r, 1))) - m * m
    return C


# --------------------------------------------------------------------------------------------------
# Kinetic binary networks (0/1 neurons, Glauber dynamics): correlations
@njit(cache=True)
def glauber01(J, h, beta, T, sample_every, seed):
    """Asynchronous Glauber dynamics for 0/1 neurons: a random neuron i is set to 1 with probability
    1/(1 + exp(-beta (sum_j J_ij s_j + h_i))). N updates per unit time. Returns samples (n_samples, N)."""
    np.random.seed(seed)
    N = h.shape[0]
    s = np.zeros(N)
    u = J @ s + h
    n = int(T / sample_every)
    out = np.empty((n, N), np.int8)
    k = 0
    steps = int(T * N)
    per = int(sample_every * N)
    for step in range(steps):
        i = np.random.randint(N)
        new = 1.0 if np.random.random() < 1.0 / (1.0 + np.exp(-beta * u[i])) else 0.0
        if new != s[i]:
            d = new - s[i]; s[i] = new
            for j in range(N):
                u[j] += J[j, i] * d
        if (step + 1) % per == 0 and k < n:
            out[k] = s.astype(np.int8); k += 1
    return out


def binary_linear_response(J, h, beta=1.0, iters=2000):
    """Mean field m = phi(J m + h) and the linear-response covariance C solving A C + C A^T + D = 0,
    A = -I + diag(beta phi'(u)) J,  D = 2 diag(m (1 - m))  (Ginzburg & Sompolinsky 1994)."""
    from scipy.linalg import solve_continuous_lyapunov
    N = len(h); m = np.full(N, 0.5)
    for _ in range(iters):
        m = 0.5 * m + 0.5 / (1 + np.exp(-beta * (J @ m + h)))
    u = J @ m + h
    phi = 1 / (1 + np.exp(-beta * u)); dphi = beta * phi * (1 - phi)
    A = -np.eye(N) + dphi[:, None] * J
    D = np.diag(2 * m * (1 - m))
    C = solve_continuous_lyapunov(A, -D)
    return m, C, A, dphi


# --------------------------------------------------------------------------------------------------
# Criticality: branching processes, avalanches in networks, contact process (directed percolation)
@njit(cache=True)
def branching_avalanches(sigma, n_aval, smax, seed):
    """Galton-Watson process with Poisson(sigma) offspring, started from one active unit.
    Returns avalanche sizes (total activations) and durations (generations); capped at smax."""
    np.random.seed(seed)
    sizes = np.empty(n_aval, np.int64); durs = np.empty(n_aval, np.int64)
    for a in range(n_aval):
        active = 1; size = 1; dur = 1
        while active > 0 and size < smax:
            new = 0
            for _ in range(active):
                new += np.random.poisson(sigma)
            active = new; size += new
            if new > 0:
                dur += 1
        sizes[a] = size; durs[a] = dur
    return sizes, durs


@njit(cache=True)
def network_activity(N, K, sigma, T, p_ext, seed):
    """Stochastic network: each neuron has K random targets; an active neuron activates each target with
    probability sigma/K at the next step (one-step activity). Spontaneous activation with probability p_ext.
    Returns the number of active neurons per step and the activity of the first 300 neurons (raster)."""
    np.random.seed(seed)
    tgt = np.empty((N, K), np.int64)
    for i in range(N):
        for k in range(K):
            tgt[i, k] = np.random.randint(N)
    act = np.zeros(N, np.int8); nxt = np.zeros(N, np.int8)
    counts = np.zeros(T, np.int64)
    raster = np.zeros((T, 300), np.int8)
    p = sigma / K
    for t in range(T):
        nxt[:] = 0
        for i in range(N):
            if act[i]:
                for k in range(K):
                    if np.random.random() < p:
                        nxt[tgt[i, k]] = 1
            if np.random.random() < p_ext:
                nxt[i] = 1
        act[:] = nxt
        counts[t] = act.sum()
        raster[t] = act[:300]
    return counts, raster


@njit(cache=True)
def directed_percolation_1d(L, p, T, seed, init_all=True):
    """Directed bond percolation in 1+1 dimensions (the prototype of the directed-percolation class):
    site i is active at t+1 if a neighbour (i-1 or i+1, periodic) is active at t and the bond to it is open,
    each bond open with probability p. Critical point p_c = 0.644700... Returns density per step and the
    space-time picture (T x L)."""
    np.random.seed(seed)
    s = np.ones(L, np.int8) if init_all else np.zeros(L, np.int8)
    if not init_all:
        s[L // 2] = 1
    pic = np.zeros((T, L), np.int8)
    dens = np.zeros(T)
    for t in range(T):
        new = np.zeros(L, np.int8)
        for i in range(L):
            if (s[(i - 1) % L] and np.random.random() < p) or (s[(i + 1) % L] and np.random.random() < p):
                new[i] = 1
        s = new
        pic[t] = s
        dens[t] = s.mean()
    return dens, pic


def avalanches_from_counts(counts):
    """Avalanches = runs of consecutive non-empty time bins; returns sizes and durations."""
    sizes, durs = [], []
    cur, d = 0, 0
    for c in counts:
        if c > 0:
            cur += c; d += 1
        elif d > 0:
            sizes.append(cur); durs.append(d); cur, d = 0, 0
    return np.array(sizes), np.array(durs)
