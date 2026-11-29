"""Deck for Chapter 8: Balanced Networks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck08(GeoDeck):
    chapter = "Chapter 8"
    title = "Balanced Networks"
    subtitle = "Huge excitation, huge inhibition, a small irregular remainder"

    def construct(self):
        self.title_card()
        self.puzzle_steps()
        self.bars()
        self.show_figure("ch08_currents", "Balance in a network of 10 000 neurons",
                         "Excitation and inhibition track each other; both grow like $\\sqrt K$; firing is Poisson-like (CV 1.04).")
        self.balance_steps()
        self.linear()
        self.show_figure("ch08_linear", "A nonlinear network that responds linearly",
                         "Rates against drive for $K = 100, 400, 1600$: larger networks follow $\\nu = x$.")
        self.recap(["With $J \\sim 1/\\sqrt K$, excitation and inhibition are each $O(\\sqrt K)$, fluctuations $O(1)$",
                    "The balance is dynamic: strong inhibitory feedback cancels the large terms without tuning",
                    "Leading order: $x + \\nu_E - \\frac g4\\nu_I = 0$, so rates are linear in the drive",
                    "Neurons sit below threshold on average and fire irregularly, driven by fluctuations"])

    def puzzle_steps(self):
        self.steps("The puzzle: why is cortical firing irregular?", [
            (r"\mu \approx KJ\nu, \qquad \sigma \approx \sqrt{K}J\sqrt{\nu}", "$K$ independent inputs: means add, variances add"),
            (r"J \sim \frac{1}{K}: \quad \sigma \sim \frac{1}{\sqrt K} \to 0", "classic scaling: noise vanishes, regular firing"),
            (r"J = \frac{j}{\sqrt K}: \quad \sigma \sim 1, \quad \mu \sim \sqrt K", "balanced scaling: noise survives, but the mean explodes..."),
            (r"\mu = \sqrt{K}j\big(x + \nu_E - \tfrac{g}{4}\nu_I\big) + O(1)", "...unless inhibition cancels the large part"),
        ], eq_size=36)

    def bars(self):
        d = data("ch08_currents")
        Ks, ex, inh, net = d["Ks"], d["ex"], d["inh"], d["net"]
        h = heading("Quadruple $K$: excitation and inhibition double, the net stays put")
        ax = plane((0, 3, 1), (-30, 30, 15), width=7.0, height=4.8, at=pt(-1.8, -0.5), xlabel="", ylabel="input", ticks=True)
        zero = m.Line(ax.c2p(0, 0), ax.c2p(3, 0), color=MUTED)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(zero), run_time=0.8)
        for j, K in enumerate(Ks):
            x = j + 0.5
            bw = ax.c2p(0.22, 0)[0] - ax.c2p(0, 0)[0]
            def bar(v, dx, col):
                y0, y1 = ax.c2p(0, 0)[1], ax.c2p(0, v)[1]
                return m.Rectangle(width=bw, height=max(1e-3, abs(y1 - y0)), fill_color=col, fill_opacity=0.85, stroke_width=0).move_to(ax.c2p(x + dx, v / 2))
            g = m.VGroup(bar(ex[j], -0.25, MAGENTA), bar(-abs(inh[j]), 0.0, BLUE), bar(net[j], 0.25, INK))
            lab = prose(f"$K = {int(K)}$", font_size=24).next_to(ax.c2p(x, -30), m.DOWN, buff=0.15)
            self.play(m.GrowFromEdge(g, m.DOWN), m.FadeIn(lab), run_time=1.0)
            self.next_slide(f"K={K}")
        leg = prose("magenta: excitation + external\nblue: inhibition\nwhite: net (threshold = 1)", font_size=24).move_to(pt(4.6, 1.0))
        why = prose("nobody tuned this: if E wins, more\nneurons fire, inhibition rises\nand pulls the input back", font_size=24, color=YELLOW).move_to(pt(4.6, -1.2))
        self.play(m.FadeIn(leg), m.FadeIn(why))
        self.wait(HOLD)
        self.next_slide("balance")
        self.clear()

    def balance_steps(self):
        self.steps("Leading order: the large terms must cancel", [
            (r"\frac{\mu_E}{\sqrt{K}} = j\big(x + \nu_E - \tfrac{g}{4}\nu_I\big) + O\big(\tfrac{1}{\sqrt K}\big)", "divide the mean input by $\\sqrt K$"),
            (r"K \to \infty: \quad x + \nu_E - \tfrac{g}{4}\nu_I = 0", "a finite rate needs a finite input: the bracket must vanish"),
            (r"\nu_E = \nu_I = \nu \;\Rightarrow\; \nu = \frac{x}{g/4 - 1}", "same equation for both populations here"),
            (r"g = 8: \quad \nu = x", "linear in the drive, whatever the single-neuron curve"),
        ], eq_size=36)

    def linear(self):
        h = heading("The picture: a steep curve and a fixed line")
        ax = plane((0, 1, 0.5), (0, 1, 0.5), width=5.0, height=5.0, at=pt(-3.2, -0.5), xlabel="x", ylabel="\\nu")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        line = curve(ax, np.c_[[0, 1], [0, 1]], color=YELLOW, width=4)
        self.play(m.Create(line))
        txt = prose("single neurons have steep, nonlinear\ntransfer curves, but the network's rate\nis pinned by the balance condition:\nany deviation from $\\nu = x$ would leave\nan input of order $\\sqrt K$, far above or\nbelow threshold, and be corrected at once.\n\nThe nonlinearity is hidden in the $O(1)$\ncorrections, which shrink as $1/\\sqrt K$.", font_size=24, color=YELLOW).move_to(pt(3.0, -0.4))
        self.play(m.FadeIn(txt))
        self.wait(HOLD)
        self.next_slide("linear")
        self.clear()
