"""Chapter 10 data: a network of quadratic integrate-and-fire neurons with Lorentzian excitabilities and global
coupling (Montbrio, Pazo & Roxin 2015, Fig. 2-type protocol), simulated with brian2.
Dimensionless time (membrane time constant tau = 1).
    v_i' = v_i^2 + eta_i + J r(t) + I(t),   spike when v reaches v_peak, reset to -v_peak
Run with an environment that has brian2 (CPU here: ~/anaconda3/envs/nrnbase/bin/python; GPU: brian2cuda):
    ~/anaconda3/envs/nrnbase/bin/python scripts/statmech-neuro/figs/ch10_brian2_qif.py [--cuda]
Writes rendered-anims/statmech-neuro/data/ch10_qif.npz"""
import sys
from pathlib import Path
import numpy as np
import brian2 as b2

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "rendered-anims" / "statmech-neuro" / "data" / "ch10_qif.npz"

if "--cuda" in sys.argv:
    import brian2cuda  # noqa: F401
    b2.set_device("cuda_standalone")
else:
    b2.prefs.codegen.target = "numpy"

N = 10000
ETA0, DELTA, J = -5.0, 1.0, 15.0
VP = 100.0
T1, T2, TEND = 10.0, 20.0, 40.0          # current step I = 3 between T1 and T2 (time in units of tau)
I0 = 3.0
ms = b2.ms
tau = 10 * ms                             # brian2 needs units: 1 dimensionless time unit = 10 ms

rng = np.random.default_rng(1)
u = (np.arange(N) + 0.5) / N
eta = ETA0 + DELTA * np.tan(np.pi * (u - 0.5))          # deterministic Lorentzian quantiles
eta = np.clip(eta, ETA0 - 500, ETA0 + 500)

eqs = """
dv/dt = (v**2 + eta + Iext(t) + Jr) / tau : 1 (unless refractory)
eta : 1
Jr : 1
"""
times = np.arange(0, TEND + 1, 0.01)
Ivals = np.where((times >= T1) & (times < T2), I0, 0.0)
Iext = b2.TimedArray(Ivals, dt=0.01 * tau)

G = b2.NeuronGroup(N, eqs, threshold="v >= vp", reset="v = -vp", refractory=(2.0 / VP) * tau, method="euler",
                   namespace={"vp": VP, "Iext": Iext, "tau": tau})
G.eta = eta
G.v = rng.uniform(-2, 2, N)
G.Jr = 0.0
mon = b2.PopulationRateMonitor(G)
# global coupling through the population rate, smoothed over a short window (mean-field coupling J r(t))
sm = 0.05 * tau


@b2.network_operation(dt=0.01 * tau)
def couple(t):
    pass


net = b2.Network(G, mon)
dt = 0.001 * tau
b2.defaultclock.dt = dt
spk = b2.SpikeMonitor(G)
net.add(spk)
# advance in short chunks; after each chunk set J r from the spikes of the last window
chunk = 0.01 * tau
nsteps = int(TEND / 0.01)
r_hist = np.zeros(nsteps)
last = 0
for k in range(nsteps):
    net.run(chunk)
    n_new = spk.num_spikes - last; last = spk.num_spikes
    r = n_new / (N * 0.01)                 # spikes per neuron per tau over the chunk
    r_hist[k] = r
    G.Jr = J * r
t = (np.arange(nsteps) + 1) * 0.01
np.savez_compressed(OUT, t=t, r=r_hist, I=np.where((t >= T1) & (t < T2), I0, 0.0), N=N, eta0=ETA0, delta=DELTA, J=J)
print("saved", OUT, "mean rate before step", r_hist[(t > 5) & (t < 10)].mean(), "during", r_hist[(t > 15) & (t < 20)].mean(),
      "after", r_hist[(t > 30)].mean())
