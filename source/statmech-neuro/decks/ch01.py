"""Deck for Chapter 1: Why Statistical Mechanics for Brains?"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck01(GeoDeck):
    chapter = "Chapter 1"
    title = "Why Statistical Mechanics for Brains?"
    subtitle = "Each neuron is random; the fraction of active neurons is not"

    def construct(self):
        self.title_card()
        self.blinking()
        self.fractions()
        self.entropy_steps()
        self.show_figure("ch01_micro", "Counting microstates gives the entropy",
                         "$\\frac1N\\ln\\binom{N}{k}$ approaches $H(p)$ as $N$ grows; nearly all states sit at the peak.")
        self.show_figure("ch01_ensemble", "Two kinds of average: over time and over repeats",
                         "100 θ-neurons (XPPAUT), 20 repeats from random phases: the population rate is reproducible.")
        self.bullets("The three ideas this book uses again and again", [
            "Large numbers: averages over many neurons become predictable",
            "Entropy: the macrostate with the most microstates wins",
            "Noise as temperature: randomness smooths thresholds and lets us use Boltzmann",
        ])
        self.recap(["A population of random neurons has a nearly deterministic active fraction",
                    "Fluctuations shrink as $1/\\sqrt{N}$",
                    "Entropy per neuron $H(p) = -p\\ln p - (1-p)\\ln(1-p)$ counts the microstates",
                    "Ensemble averages (over repeats) and time averages answer different questions"])

    def blinking(self):
        h = heading("100 neurons, each switching on and off at random")
        self.play(m.FadeIn(h), run_time=0.6)
        rng = np.random.default_rng(3)
        n = 10
        s = rng.random((n, n)) < 1 / 3
        cells = m.VGroup(*[m.Square(0.42, stroke_width=1, stroke_color=MUTED).move_to(pt(-4.6 + 0.48 * (k % n), 1.8 - 0.48 * (k // n)))
                           for k in range(n * n)])
        def paint(state):
            for c, on in zip(cells, state.ravel()):
                c.set_fill(ORANGE if on else m.BLACK, opacity=1)
        paint(s)
        ax = plane((0, 60, 20), (0, 1, 0.5), width=5.4, height=3.2, at=pt(3.3, 0.3), xlabel="t", ylabel="k/N")
        theory = m.DashedLine(ax.c2p(0, 1 / 3), ax.c2p(60, 1 / 3), color=MUTED)
        self.play(m.FadeIn(cells), m.Create(ax), m.Create(theory), run_time=1.0)
        lab = prose("on $\\to$ off with prob. $b = 0.2$\noff $\\to$ on with prob. $a = 0.1$\nsteady fraction $a/(a+b) = 1/3$", font_size=24, color=YELLOW).move_to(pt(3.3, -3.0)).shift(m.DOWN * 0.2)
        self.play(m.FadeIn(lab))
        self.next_slide("grid")
        pts = []
        for t in range(60):
            u = rng.random((n, n))
            s = np.where(s, u > 0.2, u < 0.1)
            paint(s)
            pts.append((t, s.mean()))
            if len(pts) > 1:
                self.add(m.Line(ax.c2p(*pts[-2]), ax.c2p(*pts[-1]), color=TEAL, stroke_width=3))
            self.wait(1 / 15)
        t2 = prose("every square flickers;\nthe fraction stays near 1/3", font_size=26, color=YELLOW).move_to(lab)
        self.play(m.FadeOut(lab), m.FadeIn(t2))
        self.wait(HOLD)
        self.next_slide("fraction")
        self.clear()

    def fractions(self):
        d = data("ch01_lln")
        Ns, tr = d["Ns"], d["traces"]
        h = heading("More neurons, smaller fluctuations")
        cols = [BLUE, TEAL, ORANGE, MAGENTA]
        axs = []
        for j in range(4):
            ax = plane((0, 300, 100), (0, 0.8, 0.4), width=5.4, height=2.0, at=pt(-3.4 + 6.8 * (j % 2), 1.0 - 2.9 * (j // 2)), xlabel="t", ylabel="")
            axs.append(ax)
        self.play(m.FadeIn(h), *[m.Create(a) for a in axs], run_time=1.0)
        k = m.ValueTracker(2)
        t = np.arange(tr.shape[1])
        curves = m.always_redraw(lambda: m.VGroup(*[curve(axs[j], np.c_[t, tr[j]][: max(2, int(k.get_value()))], color=cols[j], width=2.5) for j in range(4)]))
        labs = m.VGroup(*[prose(f"$N = {int(Ns[j])}$", font_size=24, color=cols[j]).next_to(axs[j], m.UP, buff=0.0).shift(m.RIGHT * 1.8) for j in range(4)])
        self.add(curves)
        self.play(m.FadeIn(labs))
        self.play(k.animate.set_value(len(t)), run_time=5, rate_func=m.linear)
        msg = prose("standard deviation $= \\sqrt{p(1-p)/N}$: four times the neurons, half the wobble", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("lln")
        self.clear()

    def entropy_steps(self):
        self.steps("How many ways can $k$ of $N$ neurons be on?", [
            (r"\Omega(k) = \binom{N}{k} = \frac{N!}{k!(N-k)!}", "choose which $k$ are on"),
            (r"\ln n! \approx n\ln n - n", "Stirling's formula for large $n$"),
            (r"\ln\Omega \approx N\ln N - k\ln k - (N-k)\ln(N-k)", "the $-n$ terms cancel: $-N + k + (N-k) = 0$"),
            (r"\frac{1}{N}\ln\Omega \to -p\ln p - (1-p)\ln(1-p) = H(p)", "write $k = pN$: the entropy per neuron"),
        ], eq_size=38)
