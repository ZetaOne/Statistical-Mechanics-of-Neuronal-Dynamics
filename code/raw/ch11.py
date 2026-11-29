"""Deck for Chapter 11: Finite Size and Correlations."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck11(GeoDeck):
    chapter = "Chapter 11"
    title = "Finite Size and Correlations"
    subtitle = "Fluctuations around mean field, the Lyapunov equation, and the 1/√N law"

    def construct(self):
        self.title_card()
        self.lr_steps()
        self.ellipse()
        self.show_figure("ch11_cov", "Linear response predicts the covariances",
                         "80 stochastic binary neurons: simulated against predicted rates and covariances (correlation 0.97).")
        self.show_figure("ch11_scaling", "Correlations shrink like $1/\\sqrt N$",
                         "RMS pairwise correlation against network size: simulation, linear response, slope $-1/2$.")
        self.show_figure("ch11_fdt", "Fluctuation = response only for symmetric couplings",
                         "Symmetric $J$: points on the diagonal (0.99). Asymmetric $J$: scattered (0.69). No detailed balance, no equality.")
        self.recap(["Mean field gives the rates; linearising around it gives the fluctuations",
                    "Stationary covariance solves the Lyapunov equation $AC + CA^{\\mathsf T} + D = 0$",
                    "Pairwise correlations are $O(1/\\sqrt N)$, but many small correlations add up",
                    "Fluctuation–response equality needs detailed balance (symmetric $J$)"])

    def lr_steps(self):
        self.steps("Fluctuations around mean field", [
            (r"m_i = \phi\Big(\sum_j J_{ij}m_j + h_i\Big)", "mean field: the average activities"),
            (r"\frac{d}{dt}\delta\vec s = A\delta\vec s + \vec\eta, \quad A = -I + \mathrm{diag}(\phi')J", "small deviations obey a linear equation with noise"),
            (r"AC + CA^{\mathsf T} + D = 0", "stationary covariance: the Lyapunov equation"),
            (r"D_{ii} = 2m_i(1 - m_i)", "noise from the binary flips themselves"),
        ], eq_size=36)

    def ellipse(self):
        h = heading("Two coupled units: the cloud is an ellipse set by $A$")
        ax = plane((-2, 2, 1), (-2, 2, 1), width=5.2, height=5.2, at=pt(-3.0, -0.5), xlabel="\\delta s_1", ylabel="\\delta s_2", ticks=False)
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        rng = np.random.default_rng(4)
        c = m.ValueTracker(0.0)
        n = 250
        X = rng.normal(0, 0.5, (n, 2))
        dots = m.VGroup(*[m.Dot(ax.c2p(*x), radius=0.04, color=TEAL) for x in X])
        self.add(dots)
        def ell():
            A = np.array([[-1, c.get_value()], [c.get_value(), -1]]); C = solve_continuous_lyapunov(A, -0.5 * np.eye(2))
            w, V = np.linalg.eigh(C); ang = np.linspace(0, 2 * np.pi, 120)
            P = (V @ (2 * np.sqrt(w)[:, None] * np.vstack([np.cos(ang), np.sin(ang)]))).T
            return curve(ax, P, color=YELLOW, width=3)
        el = m.always_redraw(ell)
        lab = m.always_redraw(lambda: prose(f"coupling $J_{{12}} = J_{{21}} = {c.get_value():.2f}$", font_size=26).move_to(pt(3.5, 1.8)))
        self.add(el, lab)
        why = prose("dots: Langevin simulation\nyellow: 2σ ellipse from $AC + CA^{\\mathsf T} + D = 0$\n\nexcitatory coupling stretches the\ncloud along the diagonal:\nthe units become correlated", font_size=24, color=YELLOW).move_to(pt(3.5, -0.5))
        self.play(m.FadeIn(why))
        self.next_slide("uncoupled")
        dt = 0.02
        for step in range(200):
            c.set_value(min(0.8, step * 0.008))
            A = np.array([[-1, c.get_value()], [c.get_value(), -1]])
            for _ in range(3):
                X = X + dt * X @ A.T + np.sqrt(0.5 * dt) * rng.normal(size=X.shape)
            for d_, x in zip(dots, np.clip(X, -2, 2)):
                d_.move_to(ax.c2p(*x))
            self.wait(1 / 30)
        self.wait(HOLD)
        self.next_slide("coupled")
        self.clear()
