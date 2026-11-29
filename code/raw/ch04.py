"""Deck for Chapter 4: Hopfield Networks as Spin Systems."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck04(GeoDeck):
    chapter = "Chapter 4"
    title = "Hopfield Networks as Spin Systems"
    subtitle = "Memories are valleys of an energy landscape"

    def construct(self):
        self.title_card()
        self.downhill()
        self.hebb_steps()
        self.show_figure("ch04_recall", "Recall: overlaps converge and the energy only falls",
                         "1000 neurons, 5 patterns, zero temperature: corrupted cues return to the stored pattern.")
        self.landscape()
        self.add_landscape3d()
        self.melt_steps()
        self.show_figure("ch04_melting", "Noise melts the memories at $T = 1$",
                         "Mean field $m = \\tanh(\\beta m)$ against Glauber simulations of 1000 neurons.")
        self.show_figure("ch04_basins", "How big are the valleys?",
                         "Fraction of runs reaching the pattern against the starting overlap: basins shrink as load grows.")
        self.recap(["Hebb rule $J_{ij} = \\frac1N\\sum_\\mu\\xi^\\mu_i\\xi^\\mu_j$ makes stored patterns low-energy states",
                    "Energy in overlaps: $E = -\\frac N2\\sum_\\mu m_\\mu^2$; asynchronous updates only go downhill",
                    "The free energy over $(m_1, m_2)$ shows memory valleys; noise flattens them",
                    "Retrieval survives up to $T = 1$ (few patterns): $m = \\tanh(\\beta m)$"])

    def downhill(self):
        h = heading("The picture: recall is rolling downhill")
        ax = plane((-1.2, 1.2, 0.6), (-1.0, 0.4, 0.5), width=6.0, height=4.4, at=pt(-2.9, -0.6), xlabel="m", ylabel="E/N", ticks=False)
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        xs = np.linspace(-1.15, 1.15, 300)
        E = lambda x: -0.5 * x ** 2 + 0.2 * x ** 4 - 0.3 * np.exp(-((np.abs(x) - 1) / 0.12) ** 2)
        land = curve(ax, np.c_[xs, E(xs)], color=ORANGE, width=4)
        self.play(m.Create(land))
        lab = m.VGroup(prose("pattern $\\vec\\xi$", font_size=24, color=GREEN).next_to(ax.c2p(1, E(1)), m.DOWN, buff=0.2),
                       prose("its mirror $-\\vec\\xi$", font_size=24, color=GREEN).next_to(ax.c2p(-1, E(-1)), m.DOWN, buff=0.2))
        self.play(m.FadeIn(lab))
        x = m.ValueTracker(0.25)
        ball = m.always_redraw(lambda: m.Dot(ax.c2p(x.get_value(), E(x.get_value()) + 0.06), radius=0.13, color=MAGENTA))
        cue = prose("a corrupted cue: overlap $m = 0.25$", font_size=24, color=MAGENTA).move_to(pt(4.2, 1.8))
        self.add(ball)
        self.play(m.FadeIn(cue))
        self.next_slide("cue")
        self.play(x.animate.set_value(1.0), run_time=3, rate_func=m.smooth)
        why = prose("each update flips a neuron to agree\nwith its input $h_i = \\sum_j J_{ij}s_j$;\nthat can only lower $E$ (symmetric $J$),\nso the state slides into the nearest valley", font_size=24, color=YELLOW, width=5.0).move_to(pt(4.4, 0.2))
        self.play(m.FadeIn(why))
        self.wait(HOLD)
        self.next_slide("downhill")
        self.clear()

    def hebb_steps(self):
        self.steps("Hebb's rule turns patterns into valleys", [
            (r"J_{ij} = \frac{1}{N}\sum_{\mu=1}^{P}\xi^\mu_i\xi^\mu_j, \quad J_{ii} = 0", "neurons active together are wired together"),
            (r"E = -\frac{1}{2}\sum_{i\neq j}J_{ij}s_is_j", "an Ising energy with these couplings"),
            (r"= -\frac{1}{2N}\sum_\mu\Big(\sum_i\xi^\mu_is_i\Big)^2 + \frac{P}{2}", "insert $J$; the $i = j$ terms give the constant"),
            (r"= -\frac{N}{2}\sum_\mu m_\mu^2 + \text{const}, \quad m_\mu = \frac{1}{N}\sum_i\xi^\mu_is_i", "lowest when the state overlaps one pattern fully"),
        ], eq_size=36)

    def landscape(self):
        d = data("ch04_landscape")
        h = heading("The free energy over two overlaps: noise flattens the valleys")
        self.play(m.FadeIn(h), run_time=0.6)
        ims = []
        for j, (k, lab) in enumerate([("T0.2", "$T = 0.2$"), ("T0.6", "$T = 0.6$"), ("T1.1", "$T = 1.1$")]):
            A = d[k]
            im = image_from_array(A, cmap="magma", height=3.9).move_to(pt(-4.4 + 4.4 * j, -0.2))
            t = prose(lab, font_size=26).next_to(im, m.DOWN, buff=0.15)
            ims.append(m.Group(im, t))
        ax_lab = prose("axes: $m_1$ (right), $m_2$ (up), from $-1.2$ to $1.2$; dark = low free energy", font_size=22, color=MUTED).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(ax_lab))
        for g in ims:
            self.play(m.FadeIn(g), run_time=0.8)
            self.next_slide("landscape")
        msg = prose("four memory valleys ($\\pm\\vec\\xi^1$, $\\pm\\vec\\xi^2$) shrink and merge into one at the origin", font_size=24, color=YELLOW).next_to(h, m.DOWN, buff=0.2)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("melt")
        self.clear()

    def melt_steps(self):
        self.steps("With noise: retrieval is a mean-field transition", [
            (r"P(s_i = 1) = \frac{1}{1 + e^{-2\beta h_i}}", "Glauber: noisy neurons (Chapter 2)"),
            (r"h_i = \sum_j J_{ij}s_j \approx \xi^1_i m_1", "one pattern retrieved; others contribute little"),
            (r"m_1 = \langle \xi^1_i\tanh(\beta\xi^1_im_1)\rangle = \tanh(\beta m_1)", "$\\xi = \\pm1$ and $\\tanh$ is odd"),
            (r"T_c = 1", "the Curie–Weiss transition: memories melt"),
        ])

    def add_landscape3d(self):
        h = heading("Raise the noise: four valleys melt into one at $T = 1$")
        self.play(m.FadeIn(h))
        prev = None
        for T in [0.2, 0.4, 0.6, 0.8, 0.95, 1.1]:
            im = m.ImageMobject(str(DATA / "blender" / f"ch04_landscape3d_T{T}_dark.png"))
            im.scale_to_fit_height(6.0).move_to(pt(0, -0.45))
            self.play(m.FadeIn(im), *([m.FadeOut(prev)] if prev else []), run_time=0.8)
            prev = im
            self.wait(BEAT)
            self.next_slide(f"T = {T}")
        self.clear()
