"""Deck for Chapter 12: Field Theory and the Loop Expansion."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck12(GeoDeck):
    chapter = "Chapter 12"
    title = "Field Theory and the Loop Expansion"
    subtitle = "The probability of a whole history, propagators, diagrams and escape paths"

    def construct(self):
        self.title_card()
        self.histories()
        self.action_steps()
        self.show_figure("ch12_propagator", "The building blocks: propagator and correlation",
                         "Average response to a kick, $e^{-kt}$, and the stationary correlation $\\frac{D}{2k}e^{-k|\\tau|}$, from Langevin runs.")
        self.show_figure("ch12_diagrams", "Diagrams organise the perturbation series",
                         "Propagators carry kicks forward; noise vertices create pairs; the nonlinearity joins lines. One loop = order $D$.")
        self.loop_steps()
        self.show_figure("ch12_loop", "The one-loop shift of the mean",
                         "$\\dot x = -x + 0.3x^2 + \\sqrt D\\xi$: noise moves the mean to $aD/2k^2$, as the tadpole diagram predicts.")
        self.escape()
        self.show_figure("ch12_exittime", "Mean exit time from every start: a plateau and a cliff",
                         "$\\vec F\\cdot\\nabla T + \\frac D2\\nabla^2 T = -1$; FEM = exact quadrature; Kramers' slope $2\\Delta V = 0.5$.")
        self.show_figure("ch12_escape", "Escapes follow the most probable path",
                         "60 escapes over a barrier, aligned in time: they cluster around the time-reversed relaxation path.")
        self.recap(["Gaussian noise makes every history $x(t)$ have a probability: $e^{-\\frac{1}{2D}\\int(\\dot x - f)^2dt}$",
                    "Response field $\\tilde x$ linearises the action (MSRJD); propagator = response to a kick",
                    "Expanding in noise strength = counting loops in diagrams",
                    "Weak noise: rare events follow the most probable path, the minimum of the action"])

    def histories(self):
        h = heading("Every noisy history has a probability")
        ax = plane((0, 4, 1), (-1.5, 2.5, 1), width=7.0, height=4.4, at=pt(-2.2, -0.4), xlabel="t", ylabel="x", ticks=False)
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        rng = np.random.default_rng(3)
        t = np.linspace(0, 4, 200); dt = t[1] - t[0]
        det = 2 * np.exp(-t)
        self.play(m.Create(curve(ax, np.c_[t, det], color=INK, width=4)))
        for j, col in enumerate([TEAL, BLUE, ORANGE]):
            x = [2.0]
            for _ in t[1:]:
                x.append(x[-1] - x[-1] * dt + np.sqrt(0.3 * dt) * rng.normal() * (1 + j))
            x = np.clip(np.array(x), -1.5, 2.5)
            cost = 0.5 / 0.3 * np.sum((np.diff(x) / dt + x[:-1]) ** 2) * dt
            self.play(m.Create(curve(ax, np.c_[t, x], color=col, width=2.5)), run_time=1.2)
            self.add(prose(f"action $\\approx {cost:.0f}$", font_size=22, color=col).move_to(pt(4.4, 1.2 - 0.6 * j)))
        why = prose("white: the noiseless path (zero cost)\nthe more a path departs from $\\dot x = f(x)$,\nthe more noise it needs, and the less likely:\n$P[x] \\propto e^{-S[x]}$", font_size=22, color=YELLOW, width=4.6).move_to(pt(4.4, -1.6))
        self.play(m.FadeIn(why))
        self.wait(HOLD)
        self.next_slide("histories")
        self.clear()

    def action_steps(self):
        self.steps("From noise to an action", [
            (r"\dot x = f(x) + \sqrt{D}\xi(t)", "Langevin, Gaussian white noise"),
            (r"P[\xi] \propto e^{-\frac{1}{2}\int \xi^2 dt}", "each noise history is Gaussian"),
            (r"P[x] \propto e^{-\frac{1}{2D}\int(\dot x - f(x))^2 dt}", "change variables: $\\xi = (\\dot x - f)/\\sqrt D$"),
            (r"P[x] \propto \int\mathcal D\tilde x\; e^{-\int[\tilde x(\dot x - f) - \frac{D}{2}\tilde x^2]dt}", "Gaussian integral backwards: the response field $\\tilde x$"),
            (r"\langle x(t)\tilde x(t')\rangle = \Delta(t - t') = \Theta(t - t')e^{-k(t - t')}", "propagator for $f = -kx$: response to a kick"),
        ], eq_size=34)

    def loop_steps(self):
        self.steps("The first loop: noise shifts the mean", [
            (r"f(x) = -kx + ax^2", "a weak nonlinearity"),
            (r"\langle x\rangle = \int_{-\infty}^{t}\Delta(t - s)\, a\langle x(s)^2\rangle ds", "the quadratic term acts as a source, carried by the propagator"),
            (r"\langle x^2\rangle \approx \frac{D}{2k}", "lowest order: Ornstein–Uhlenbeck variance"),
            (r"\langle x\rangle \approx \frac{a}{k}\cdot\frac{D}{2k} = \frac{aD}{2k^2}", "$\\int_0^\\infty e^{-ks}ds = 1/k$: the tadpole diagram"),
        ], eq_size=36)

    def escape(self):
        h = heading("Weak noise: escape over a barrier along the most probable path")
        ax = plane((-1.6, 1.6, 0.8), (-0.3, 0.5, 0.25), width=6.0, height=4.0, at=pt(-3.0, -0.4), xlabel="x", ylabel="V", ticks=False)
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        xs = np.linspace(-1.55, 1.55, 300); V = xs ** 4 / 4 - xs ** 2 / 2
        self.play(m.Create(curve(ax, np.c_[xs, V], color=ORANGE, width=4)))
        rng = np.random.default_rng(7)
        x = -1.0; xt = m.ValueTracker(x)
        ball = m.always_redraw(lambda: m.Dot(ax.c2p(xt.get_value(), xt.get_value() ** 4 / 4 - xt.get_value() ** 2 / 2 + 0.04), radius=0.12, color=MAGENTA))
        self.add(ball)
        why = prose("the ball jitters in the left well for a\nlong time ($\\sim e^{2\\Delta V/D}$, Kramers).\nWhen it escapes, it climbs along the\ntime-reverse of the downhill path:\nthe path of least action.", font_size=24, color=YELLOW).move_to(pt(3.6, 0))
        self.play(m.FadeIn(why))
        dt = 0.01; D = 0.12; esc = False
        for frame in range(400):
            for _ in range(5):
                x += (x - x ** 3) * dt + np.sqrt(D * dt) * rng.normal()
            x = float(np.clip(x, -1.55, 1.55))
            xt.set_value(x)
            self.wait(1 / 30)
            if x > 0.9:
                esc = True; break
        if not esc:
            self.play(xt.animate.set_value(1.0), run_time=1.5)
        self.wait(HOLD)
        self.next_slide("escape")
        self.clear()
