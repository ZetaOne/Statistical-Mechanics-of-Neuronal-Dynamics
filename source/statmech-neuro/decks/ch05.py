"""Deck for Chapter 5: Storage Capacity and Spin Glasses."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.special import erf
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck05(GeoDeck):
    chapter = "Chapter 5"
    title = "Storage Capacity and Spin Glasses"
    subtitle = "How many memories fit, and why recall collapses suddenly"

    def construct(self):
        self.title_card()
        self.crosstalk_steps()
        self.crosstalk_picture()
        self.show_figure("ch05_crosstalk", "Crosstalk in a network of 1000 neurons",
                         "Histograms of $\\xi^1_ih_i$ at three loads against the predicted Gaussians; the part below zero is unstable.")
        self.show_figure("ch05_capacity", "The exact answer: a sudden collapse at $\\alpha_c = 0.138$",
                         "Replica theory (curve) jumps from $m = 0.97$ to zero; simulations (dots) follow it.")
        self.show_figure("ch05_spurious", "Spurious memories: mixtures and spin-glass states",
                         "300 runs from random starts: most retrieve a pattern; some end in mixtures of three patterns.")
        self.perceptron()
        self.show_figure("ch05_cover", "Gardner and Cover: at most $P = 2N$",
                         "Fraction of labellings one neuron can realise; a step at $P = 2N$ as $N$ grows.")
        self.recap(["Input to a neuron = signal (1) + crosstalk from other patterns (variance $\\alpha = P/N$)",
                    "Crosstalk alone predicts a gradual decline; feedback of errors makes it a collapse at $\\alpha_c = 0.138$",
                    "Beyond capacity: a spin glass with many meaningless minima",
                    "Best possible couplings (Gardner): $\\alpha_c = 2$ for random patterns"])

    def crosstalk_steps(self):
        self.steps("Signal plus crosstalk", [
            (r"h_i = \sum_{j\neq i}J_{ij}\xi^1_j = \frac{1}{N}\sum_\mu\sum_{j\neq i}\xi^\mu_i\xi^\mu_j\xi^1_j", "start the network exactly at pattern 1"),
            (r"\xi^1_ih_i = \frac{N-1}{N} + \frac{1}{N}\sum_{\mu\ge 2}\sum_{j\neq i}\xi^1_i\xi^\mu_i\xi^\mu_j\xi^1_j", "$\\mu = 1$: $(\\xi^1_j)^2 = 1$ gives the signal"),
            (r"\text{crosstalk} \approx \mathcal N(0, \alpha), \quad \alpha = P/N", "$(P-1)(N-1)$ random signs, divided by $N$"),
            (r"\text{unstable if } \xi^1_ih_i < 0: \quad P_{\text{err}} = \frac{1}{2}\Big[1 - \operatorname{erf}\Big(\frac{1}{\sqrt{2\alpha}}\Big)\Big]", "the Gaussian tail beyond the signal"),
        ], eq_size=34)

    def crosstalk_picture(self):
        h = heading("More patterns, wider crosstalk: the tail crosses zero")
        ax = plane((-2, 4, 1), (0, 1.4, 0.7), width=7.6, height=4.2, at=pt(-1.8, -0.6), xlabel="\\xi_i^1 h_i", ylabel="p")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        zero = m.DashedLine(ax.c2p(0, 0), ax.c2p(0, 1.4), color=RED)
        self.play(m.Create(zero))
        a = m.ValueTracker(0.05)
        xs = np.linspace(-2, 4, 400)
        g = lambda x, al: np.exp(-(x - 1) ** 2 / (2 * al)) / np.sqrt(2 * np.pi * al)
        def shape():
            al = a.get_value(); y = np.minimum(g(xs, al), 1.4)
            c = curve(ax, np.c_[xs, y], color=TEAL, width=4)
            neg = xs <= 0
            pts = [ax.c2p(x, yy) for x, yy in zip(xs[neg], y[neg])] + [ax.c2p(0, 0), ax.c2p(-2, 0)]
            area = m.Polygon(*pts, fill_color=RED, fill_opacity=0.6, stroke_width=0)
            return m.VGroup(area, c)
        sh = m.always_redraw(shape)
        lab = m.always_redraw(lambda: prose(f"$\\alpha = {a.get_value():.2f}$\nunstable: ${50 * (1 - erf(1 / np.sqrt(2 * a.get_value()))):.2f}\\%$", font_size=28).move_to(pt(4.6, 1.2)))
        self.add(sh, lab)
        why = prose("signal sits at 1;\ncrosstalk spreads it\nwith variance $\\alpha$;\nred = neurons that flip", font_size=24, color=YELLOW).move_to(pt(4.6, -1.0))
        self.play(m.FadeIn(why))
        self.next_slide("few patterns")
        self.play(a.animate.set_value(0.4), run_time=5, rate_func=m.linear)
        msg = prose("each flip adds noise for the others: errors feed back, and at $\\alpha_c = 0.138$ recall collapses", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("crosstalk")
        self.clear()

    def perceptron(self):
        h = heading("Gardner's question: one neuron as a dividing line")
        ax = plane((-1.2, 1.2, 0.6), (-1.2, 1.2, 0.6), width=4.6, height=4.6, at=pt(-3.8, -0.5), xlabel="x_1", ylabel="x_2", ticks=False)
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        rng = np.random.default_rng(5)
        P = rng.normal(size=(6, 2)); P /= np.linalg.norm(P, axis=1, keepdims=True) * rng.uniform(1.1, 1.5, (6, 1))
        w = np.array([np.cos(0.7), np.sin(0.7)])
        lab = np.sign(P @ w)
        dots = m.VGroup(*[m.Dot(ax.c2p(*p), radius=0.11, color=MAGENTA if l > 0 else TEAL) for p, l in zip(P, lab)])
        self.play(m.FadeIn(dots))
        ang = m.ValueTracker(2.5)
        line = m.always_redraw(lambda: m.Line(ax.c2p(*(-1.2 * np.array([-np.sin(ang.get_value()), np.cos(ang.get_value())]))),
                                              ax.c2p(*(1.2 * np.array([-np.sin(ang.get_value()), np.cos(ang.get_value())]))), color=YELLOW, stroke_width=4))
        self.add(line)
        self.play(ang.animate.set_value(0.7), run_time=3)
        txt = prose("a neuron fires if $\\vec w \\cdot \\vec x > 0$:\nthe couplings $\\vec w$ define a plane\nthrough the origin.\n\nWith $N$ inputs, random labels on $P$ points\ncan almost always be separated while $P < 2N$,\nalmost never when $P > 2N$ (Cover 1965).\nGardner: the volume of good $\\vec w$ vanishes at $\\alpha = 2$.", font_size=24, color=YELLOW, width=6.6).move_to(pt(3.1, -0.4))
        self.play(m.FadeIn(txt))
        self.wait(HOLD)
        self.next_slide("perceptron")
        self.clear()
