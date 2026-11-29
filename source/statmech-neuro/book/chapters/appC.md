## Notation

| symbol | meaning | first used |
|---|---|---|
| $N$ | number of neurons (or spins, oscillators) | 1 |
| $s_i$ | state of unit $i$: $\pm1$ (spins) or $0/1$ (neurons) | 2 |
| $T$, $\beta = 1/T$ | temperature (noise), inverse temperature ($k_B = 1$) | 0 |
| $E$, $Z$, $F = -T\ln Z$ | energy, partition function, free energy | 0 |
| $S = -\sum p\ln p$, $H(p)$ | entropy; binary entropy | 0, 1 |
| $m$, $m_\mu$ | magnetisation; overlap with pattern $\mu$ | 0, 4 |
| $J_{ij}$, $h_i$ | coupling (synaptic weight), field (input) | 2 |
| $\chi$, $C$ | susceptibility (response), heat capacity or covariance | 0, 11 |
| $\xi$, $\nu$, $\gamma$, $\beta$, $\eta$ | critical exponents; also: $\vec\xi^{\,\mu}$ stored patterns, $\nu$ firing rate, $\xi(t)$ white noise, $\eta$ excitability | 0 |
| $T_c$, $g_c$, $K_c$, $p_c$ | critical temperature, coupling, synchronisation coupling, percolation probability | 0, 9, 10, 13 |
| $P_n(t)$, $W_{m\to n}$ | probability of state $n$; transition rate | 3 |
| $D$ | noise strength (diffusion) | 3 |
| $\alpha = P/N$ | memory load | 5 |
| $\mu$, $\sigma$ | mean and noise of input to an integrate-and-fire neuron | 3, 7 |
| $\phi$, $\phi'$ | gain (transfer) function and its slope | 7, 9 |
| $K$, $J = j/\sqrt K$, $g$ | number of inputs; balanced scaling; inhibition ratio (Ch. 8) or coupling strength (Ch. 9) | 8, 9 |
| $\Delta(\tau)$, $\Delta_0$ | autocorrelation; variance (dynamic mean field) | 9 |
| $re^{i\psi}$ | Kuramoto order parameter | 10 |
| $r$, $v$ | population rate and mean voltage (exact firing-rate equations) | 10 |
| $A$, $D$ | linear-response matrix and noise matrix (Lyapunov equation) | 11 |
| $\tilde x$, $S[x, \tilde x]$, $\Delta(t - t')$ | response field, action, propagator | 12 |
| $\sigma$ (Ch. 13) | branching ratio | 13 |

## Glossary

- **Ensemble**: a probability distribution over microstates, used for averages.
- **Partition function**: the normalisation of the Boltzmann distribution; its logarithm generates averages and fluctuations.
- **Free energy**: $F = E - TS$, minimised at fixed temperature; its landscape over an order parameter shows the phases.
- **Order parameter**: a macroscopic quantity that vanishes in one phase and not in another.
- **Mean field**: replacing each unit's environment by its average, leading to a self-consistency equation.
- **Detailed balance**: pairwise balance of probability flows; implies a Boltzmann stationary distribution and fluctuation = response.
- **Fluctuation–response relation**: susceptibility equals variance divided by temperature (in equilibrium).
- **Critical point**: where correlations become long-ranged and power laws appear; exponents are universal.
- **Spin glass**: a magnet with random couplings of both signs; many metastable states.
- **Balanced state**: large excitation and inhibition cancelling dynamically, leaving irregular firing.
- **Dynamic mean field theory**: mean field for time-dependent correlations; one unit in a self-consistent Gaussian bath.
- **Ott–Antonsen manifold**: an invariant family of phase distributions on which oscillator populations reduce to few equations.
- **System-size expansion**: expansion of a master equation in $1/\sqrt N$.
- **Propagator**: the response of a system at time $t$ to a kick at $t'$.
- **Loop expansion**: the expansion of a path integral in powers of the noise (or $1/N$), organised by diagrams.
- **Directed percolation**: the universality class of transitions into an absorbing (inactive) state.
- **Neuronal avalanche**: a cascade of activity bounded by silence; at criticality its sizes follow a power law.

## Reading list

**Books** (in `resources/books/`)
- J. P. Sethna, *Entropy, Order Parameters, and Complexity* (2nd ed., 2021).
- N. G. van Kampen, *Stochastic Processes in Physics and Chemistry* (3rd ed., 2007).
- J. Hertz, A. Krogh and R. G. Palmer, *Introduction to the Theory of Neural Computation* (1991).
- D. J. Amit, *Modeling Brain Function: The World of Attractor Neural Networks* (1989).
- A. Engel and C. Van den Broeck, *Statistical Mechanics of Learning* (2001).
- P. Dayan and L. F. Abbott, *Theoretical Neuroscience* (2001).
- G. B. Ermentrout and D. H. Terman, *Mathematical Foundations of Neuroscience* (2010).
- E. M. Izhikevich, *Dynamical Systems in Neuroscience* (2007).

**Papers by chapter** (PDFs in `resources/StatMech-Neuro/refs/`)
- Ch. 2–6: Hopfield (1982, 1984); Amit, Gutfreund and Sompolinsky (1985, PRA and PRL); Gardner (1988); Schneidman et al. (2006); Roudi, Aurell and Hertz (2009); Tkačik et al. (2014); Coolen (2000, I and II).
- Ch. 7–8: Brunel and Hakim (1999); Brunel (2000); van Vreeswijk and Sompolinsky (1996; Les Houches lectures 2005).
- Ch. 9: Sompolinsky, Crisanti and Sommers (1988); Kadmon and Sompolinsky (2015); Crisanti and Sompolinsky (2018); Mastrogiuseppe and Ostojic (2018); Clark et al. (2023).
- Ch. 10: Strogatz (2000); Acebrón et al. (2005); Ott and Antonsen (2008); Montbrió, Pazó and Roxin (2015).
- Ch. 11–12: Ohira and Cowan (1993); Ginzburg and Sompolinsky (1994); Buice and Cowan (2007, 2009); Dahmen et al. (2016); Ocker et al. (2017); Chow and Buice (2015); Helias and Dahmen (2019).
- Ch. 13: Beggs and Plenz (2003); Hinrichsen (2000); Levina, Herrmann and Geisel (2007); Benayoun et al. (2010); Touboul and Destexhe (2010); Mora and Bialek (2011); Cowan et al. (2013, 2016); Priesemann et al. (2014); Muñoz (2018); Wilting and Priesemann (2018); Dahmen et al. (2019).
