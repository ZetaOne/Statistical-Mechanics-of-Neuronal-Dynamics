Every number and figure in this book was computed by code you can read and run. Each figure caption has a **code ↗** link to the script that made it, as a highlighted page with a download link; the [code index](code/index.html) lists them all. The study kit on the landing page has ready-to-run XPP files and notebooks.

## The tools

- **pyauto-xpp** ([zetaone.github.io/pyauto-xpp](https://zetaone.github.io/pyauto-xpp/)): XPPAUT with its AUTO as a Python library. Used for every ODE model and moderate network: the Ornstein–Uhlenbeck and integrate-and-fire neurons, θ-neuron networks, the random rate network (with the coupling matrix through `mmult`), the Ott–Antonsen and Montbrió–Pazó–Roxin equations, and all Langevin simulations (`wiener` variables).
- **Numba** for large stochastic simulations that XPPAUT is not built for: Ising lattices (Metropolis), Glauber dynamics of Hopfield and binary networks, Gillespie runs, sparse integrate-and-fire networks with delays, Kuramoto oscillators, branching processes and directed percolation.
- **brian2** for the network of 10 000 quadratic integrate-and-fire neurons in Chapter 10 (on a CPU; the same script runs on a GPU with brian2cuda).
- **NumPy/SciPy** for theory: Siegert's formula and Brunel's stationary density, the replica equations of Chapter 5, dynamic mean field theory (Gauss–Hermite quadrature), Lyapunov equations, and maximum-entropy fitting by exact enumeration.
- **matplotlib** for the figures; **ManimGX** and Manim Slides for the chapter decks.

## The library: `sm_lib.py`

| function | what it does | chapters |
|---|---|---|
| `MODELS`, `load` | XPP models: Ornstein–Uhlenbeck, noisy integrate-and-fire | 3 |
| `ising2d_metropolis`, `ising2d_metropolis_E`, `mean_field_m`, `correlation_function` | 2-D Ising Monte Carlo; mean-field roots; spin correlations | 0, 2 |
| `binary_population`, `gillespie_two_state` | independent two-state neurons | 1, 3 |
| `hebb`, `glauber` | Hopfield couplings and Glauber dynamics with overlaps and energy | 4, 5 |
| `siegert`, `lif_density`, `lif_population` | integrate-and-fire theory and simulation | 3, 7 |
| `lif_inhibitory_network`, `lif_ei_network` | sparse inhibitory and balanced E–I networks with delays | 7, 8 |
| `glauber01`, `binary_linear_response` | kinetic binary networks; Lyapunov-equation covariances | 11 |
| `branching_avalanches`, `network_activity`, `directed_percolation_1d`, `avalanches_from_counts` | criticality | 13 |

## Checks against theory

- Fluctuations of independent neurons: exactly $\sqrt{p(1-p)/N}$ (Ch. 1).
- Ising Monte Carlo against Onsager's exact magnetisation; heat capacity from fluctuations against the slope of the energy; correlations $\propto r^{-1/4}$ at $T_c$ (Ch. 0, 2).
- Ornstein–Uhlenbeck histograms against the Fokker–Planck Gaussian; integrate-and-fire rate against Siegert (0.246 vs 0.257) and densities against Brunel's formula (Ch. 3, 7).
- Hopfield retrieval against $m = \tanh(\beta m)$; capacity against the replica result $\alpha_c = 0.138$ (Ch. 4, 5).
- Network rate against the self-consistent mean field (0.300 vs 0.312); fast oscillation near $1/4D$ (Ch. 7).
- Balanced rates approaching $\nu = x$ as $K$ grows (Ch. 8).
- Dynamic mean field variance and autocorrelation against a 2000-unit simulation (Ch. 9).
- Kuramoto order parameter against Ott–Antonsen; exact firing-rate equations against 10 000 brian2 neurons (Ch. 10).
- Linear-response covariances against simulation (correlation 0.97) (Ch. 11).
- Propagator, correlation and one-loop mean shift against Langevin simulations (Ch. 12).
- Critical branching $s^{-3/2}$, $T^{-2}$; directed-percolation decay $t^{-0.16}$ (Ch. 13).

## Reproducing everything

```sh
for f in scripts/statmech-neuro/figs/ch*_figs.py; do .venv/bin/python "$f"; done
~/anaconda3/envs/nrnbase/bin/python scripts/statmech-neuro/figs/ch10_brian2_qif.py      # needs brian2
.venv/bin/python scripts/statmech-neuro/book/build_code.py
node scripts/statmech-neuro/book/build.mjs --pdf
bash scripts/statmech-neuro/decks/render_all.sh
.venv/bin/python scripts/statmech-neuro/study/make_notebooks.py
.venv/bin/python scripts/statmech-neuro/site/build.py
```
