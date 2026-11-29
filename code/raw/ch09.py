"""Deck for Chapter 9: Chaos in Random Networks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck09(GeoDeck):
    chapter = "Chapter 9"
    title = "Chaos in Random Networks"
    subtitle = "A disc of eigenvalues, self-sustained activity, and a particle in a potential"

    def construct(self):
        self.title_card()
        self.model_steps()
        self.disc()
        self.traces()
        self.dmft_steps()
        self.particle()
        self.show_figure("ch09_dmft", "Dynamic mean field against a 2000-unit network",
                         "The potential, and the autocorrelation: theory ($\\Delta_0 = 1.92$) against simulation (1.87).")
        self.show_figure("ch09_lyap", "The transition to chaos at $g = 1$",
                         "Largest Lyapunov exponent turns positive; the variance $\\Delta_0$ grows from zero.")
        self.recap(["Random couplings of variance $g^2/N$: eigenvalues fill a disc of radius $g$",
                    "The quiet state is stable while the disc stays left of $\\mathrm{Re}\\,\\lambda = 1$, i.e. $g < 1$",
                    "Above $g = 1$: self-sustained chaotic activity",
                    "Dynamic mean field: one unit in a Gaussian bath; $\\Delta(\\tau)$ is a particle rolling in $V(\\Delta)$ with $V(\\Delta_0) = V(0)$"])

    def model_steps(self):
        self.steps("A random rate network", [
            (r"\dot x_i = -x_i + \sum_j J_{ij}\phi(x_j)", "leak plus recurrent input, $\\phi = \\tanh$"),
            (r"J_{ij} \sim \mathcal N\Big(0, \frac{g^2}{N}\Big)", "independent random couplings: no symmetry, no energy"),
            (r"x_i = 0", "the quiet state is always a fixed point ($\\tanh 0 = 0$)"),
            (r"\dot{\delta x} = (-I + J)\delta x", "linearise: $\\phi'(0) = 1$; stable if all $\\mathrm{Re}\\,\\lambda(J) < 1$"),
        ])

    def disc(self):
        h = heading("Picture 1: the eigenvalue disc grows with $g$")
        ax = plane((-2.5, 2.5, 1), (-2.5, 2.5, 1), width=5.4, height=5.4, at=pt(-3.0, -0.5), xlabel="\\mathrm{Re}\\lambda", ylabel="\\mathrm{Im}\\lambda")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        edge = m.DashedLine(ax.c2p(1, -2.5), ax.c2p(1, 2.5), color=RED)
        self.play(m.Create(edge))
        rng = np.random.default_rng(0)
        N = 300
        ev = np.linalg.eigvals(rng.normal(0, 1 / np.sqrt(N), (N, N)))
        g = m.ValueTracker(0.5)
        dots = m.always_redraw(lambda: m.VGroup(*[m.Dot(ax.c2p(g.get_value() * e.real, g.get_value() * e.imag), radius=0.035,
                                                        color=RED if g.get_value() * e.real > 1 else TEAL) for e in ev]))
        circ = m.always_redraw(lambda: m.Circle(radius=ax.c2p(g.get_value(), 0)[0] - ax.c2p(0, 0)[0], color=MUTED, stroke_width=2).move_to(ax.c2p(0, 0)))
        lab = m.always_redraw(lambda: prose(f"$g = {g.get_value():.2f}$", font_size=32).move_to(pt(3.4, 1.8)))
        self.add(circ, dots, lab)
        why = prose("circular law: eigenvalues of $J$\nfill a disc of radius $g$.\nRed: modes with $\\mathrm{Re}\\,\\lambda > 1$ grow.\nThe quiet state dies at $g = 1$.", font_size=24, color=YELLOW).move_to(pt(3.5, -0.4))
        self.play(m.FadeIn(why))
        self.next_slide("small g")
        self.play(g.animate.set_value(1.8), run_time=5, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("large g")
        self.clear()

    def traces(self):
        d = data("ch09_traces")
        t = d["t"]
        h = heading("Picture 2: beyond $g = 1$ activity sustains itself")
        axs = [plane((0, 80, 40), (-3, 3, 3), width=3.3, height=3.2, at=pt(-4.6 + 4.4 * j, -0.3), xlabel="t" if j == 2 else "", ylabel="x") for j in range(3)]
        self.play(m.FadeIn(h), *[m.Create(a) for a in axs], run_time=0.8)
        sel = t <= 80
        k = m.ValueTracker(2)
        cols = [TEAL, BLUE, MAGENTA, ORANGE, GREEN, YELLOW]
        keys = ["g0.8", "g1.5", "g3.0"]
        cv = m.always_redraw(lambda: m.VGroup(*[curve(axs[j], np.c_[t[sel], np.clip(d[keys[j]][i][sel], -3, 3)][: max(2, int(k.get_value()))], color=cols[i], width=2)
                                               for j in range(3) for i in range(6)]))
        labs = m.VGroup(*[prose(s, font_size=24).next_to(axs[j], m.UP, buff=0.05) for j, s in enumerate(["$g = 0.8$: decays", "$g = 1.5$: slow chaos", "$g = 3$: fast, saturated"])])
        self.add(cv)
        self.play(m.FadeIn(labs))
        self.play(k.animate.set_value(sel.sum()), run_time=6, rate_func=m.linear)
        msg = prose("400 units in XPPAUT (coupling matrix through mmult); six shown", font_size=22, color=MUTED).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("traces")
        self.clear()

    def dmft_steps(self):
        self.steps("Dynamic mean field: one unit in a self-consistent bath", [
            (r"\eta_i(t) = \sum_j J_{ij}\phi(x_j(t))", "the input: a sum of many weakly correlated terms"),
            (r"\langle\eta(t)\eta(t+\tau)\rangle = g^2\langle\phi(x(t))\phi(x(t+\tau))\rangle", "central limit: Gaussian, with this correlation"),
            (r"\Delta(\tau) = \langle x(t)x(t+\tau)\rangle", "the unknown: the autocorrelation of $x$"),
            (r"\ddot\Delta = \Delta - g^2C_\phi(\Delta, \Delta_0) = -\frac{\partial V}{\partial\Delta}", "from $(1 - \\partial_\\tau^2)\\Delta = g^2C_\\phi$: Newton's law"),
            (r"V(\Delta_0) = V(0)", "released at rest from $\\Delta_0$, it must just reach 0: energy conservation"),
        ], eq_size=34)

    def particle(self):
        d = data("ch09_dmft")
        ts, Ds, D0 = d["ts"], d["Ds"], float(d["D0"])
        h = heading("The particle picture at $g = 2$")
        ax = plane((0, 15, 5), (0, 2, 1), width=6.4, height=4.0, at=pt(-2.6, -0.4), xlabel="\\tau", ylabel="\\Delta(\\tau)")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        sel = ts <= 15
        self.trace(ax, np.c_[ts[sel], Ds[sel]][::20], color=MAGENTA, run_time=4)
        pts = m.VGroup(*[m.Dot(ax.c2p(a, b), radius=0.06, color=INK) for a, b in zip(d["tl"], d["ac"]) if a <= 15][::6])
        self.play(m.FadeIn(pts))
        txt = prose(f"magenta: the particle released at\n$\\Delta_0 = {D0:.2f}$ rolls down and creeps\ntowards $\\Delta = 0$ forever.\nWhite: autocorrelation measured\nin a 2000-unit network.\nDecay time = the timescale of chaos", font_size=24, color=YELLOW).move_to(pt(3.8, -0.2))
        self.play(m.FadeIn(txt))
        self.wait(HOLD)
        self.next_slide("particle")
        self.clear()
