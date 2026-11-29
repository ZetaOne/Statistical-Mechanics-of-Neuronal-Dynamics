This appendix collects the mathematics used in the book, each tool with the chapter that needs it.

## A.1 Gaussian integrals

For a scalar, $\int_{-\infty}^{\infty}e^{-x^2/2\sigma^2}\,\dd x = \sqrt{2\pi}\,\sigma$. For a vector $\vec x \in \mathbb R^n$ and a positive-definite symmetric matrix $A$,
$$
\int e^{-\frac12\vec x^{\mathsf T}A\vec x + \vec J\cdot\vec x}\,\dd^n x = \frac{(2\pi)^{n/2}}{\sqrt{\det A}}\;e^{\frac12\vec J^{\mathsf T}A^{-1}\vec J}. \tag{A.1}
$$
Differentiating with respect to $\vec J$ at $\vec J = 0$ gives the moments: $\langle x_ix_j\rangle = (A^{-1})_{ij}$. Used in Chapters 5, 9, 12.

**Wick's theorem.** For a zero-mean Gaussian, every moment is a sum over all ways of pairing the variables, each pair contributing its covariance: $\langle x_1x_2x_3x_4\rangle = C_{12}C_{34} + C_{13}C_{24} + C_{14}C_{23}$, and odd moments vanish. Used in Chapter 12.

**Gaussian expectations of functions.** For $z \sim \mathcal N(0, 1)$, $\mathbb E[f(z)]$ is computed accurately by Gauss–Hermite quadrature, as in the dynamic mean field theory of Chapter 9.

## A.2 Generating functions and cumulants

The moment generating function of a random variable $X$ is $Z(J) = \langle e^{JX}\rangle$; its logarithm $W(J) = \ln Z(J)$ generates the **cumulants**: $W'(0) = \langle X\rangle$, $W''(0) = \mathrm{Var}(X)$, and so on. For a Gaussian all cumulants beyond the second vanish. The partition function is a generating function in this sense (Chapter 0), and the path integral of Chapter 12 is a generating *functional*.

## A.3 Saddle-point (Laplace) method

For large $N$,
$$
\int e^{N f(x)}\,\dd x \approx e^{Nf(x^*)}\sqrt{\frac{2\pi}{N|f''(x^*)|}}, \qquad f'(x^*) = 0,\ f''(x^*) < 0 . \tag{A.2}
$$
The integral is dominated by the maximum of $f$; corrections are powers of $1/N$. This is why mean field theory becomes exact for large systems and why free-energy minima determine the state (Chapters 0, 4, 12).

## A.4 Stirling's formula and entropy

$\ln n! = n\ln n - n + \frac12\ln(2\pi n) + O(1/n)$. With it, $\frac1N\ln\binom N{k} \to -p\ln p - (1-p)\ln(1-p)$ with $p = k/N$ (Chapter 1).

## A.5 Random matrices

A large $N \times N$ matrix with independent entries of mean zero and variance $g^2/N$ has eigenvalues uniformly distributed in a disc of radius $g$ in the complex plane (the circular law). Symmetric matrices of the same kind have real eigenvalues following Wigner's semicircle on $[-2g, 2g]$. Used in Chapter 9.

## A.6 Linear stochastic systems

For $\dot{\vec x} = A\vec x + \vec\eta(t)$ with white noise of covariance $\langle\vec\eta(t)\vec\eta(t')^{\mathsf T}\rangle = D\,\delta(t - t')$ and $A$ stable, the stationary covariance $C$ solves the **Lyapunov equation** $AC + CA^{\mathsf T} + D = 0$, and the lagged covariance is $C(\tau) = e^{A\tau}C$ for $\tau > 0$. In one dimension, $C = D/2k$ for $A = -k$. Used in Chapters 3 and 11.

## A.7 Langevin and Fokker–Planck

The Langevin equation $\dot x = f(x) + \sqrt{D(x)}\,\xi(t)$ (Itô interpretation) and the Fokker–Planck equation
$$
\partial_tp = -\partial_x\big[f(x)p\big] + \tfrac12\partial_x^2\big[D(x)p\big] \tag{A.3}
$$
describe the same process. Euler–Maruyama integration: $x_{n+1} = x_n + f(x_n)\,\delta t + \sqrt{D(x_n)\,\delta t}\;z_n$, $z_n \sim \mathcal N(0, 1)$. XPPAUT implements it with `wiener` variables and `meth=euler`. A stationary density with zero probability current satisfies detailed balance. Used in Chapters 3, 7, 12.

## A.8 First passage and the integrate-and-fire rate

The mean time for a Langevin process to reach a threshold, and hence the firing rate of a noisy integrate-and-fire neuron, follows from the stationary Fokker–Planck equation with an absorbing boundary at threshold and re-injection at reset. For the leaky integrate-and-fire neuron this gives Siegert's formula (Chapter 7):
$$
\frac1\nu = \tau_{\rm ref} + \tau\sqrt\pi\int_{(V_r - \mu)/\sigma}^{(V_{\rm th} - \mu)/\sigma}e^{u^2}\big(1 + \operatorname{erf}u\big)\,\dd u . \tag{A.4}
$$

## A.9 Branching processes

In a Galton–Watson process each individual has a random number of offspring with mean $\sigma$. The population dies out with probability one if $\sigma \le 1$. At $\sigma = 1$ (critical), the total size $s$ of a process started from one individual has $P(s) \propto s^{-3/2}$ and the duration $T$ has $P(T) \propto T^{-2}$. Used in Chapter 13.
