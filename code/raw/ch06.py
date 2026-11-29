"""Deck for Chapter 6: Maximum-Entropy Models of Neural Data."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck06(GeoDeck):
    chapter = "Chapter 6"
    title = "Maximum-Entropy Models of Neural Data"
    subtitle = "The least-structured distribution that matches what we measured"

    def construct(self):
        self.title_card()
        self.raster()
        self.maxent_steps()
        self.synchrony()
        self.show_figure("ch06_fit", "The test: spike patterns and synchrony",
                         "Pairwise maximum entropy predicts the 1024 pattern probabilities; independence fails badly.")
        self.show_figure("ch06_params", "The fitted model is an Ising model",
                         "Negative fields (mostly silent), positive couplings (shared input). 86% of the multi-information captured.")
        self.recap(["Data: binary words $\\vec s$ of $N$ neurons per time bin",
                    "Maximum entropy given means: independent neurons; given pairwise correlations: an Ising model",
                    "Pairwise models capture most of the structure in small populations",
                    "Fitted $h_i, J_{ij}$ describe statistics, not synapses"])

    def raster(self):
        d = data("ch06_maxent")
        W = d["words"][:120].T.astype(float)
        h = heading("The data: which of 10 neurons spiked in each time bin")
        im = image_from_array(W, cmap="Greys", vmin=0, vmax=1, height=3.0, origin_lower=False)
        im.stretch_to_fit_width(11.5).move_to(pt(0, 0.6))
        frame = m.SurroundingRectangle(im, color=MUTED, buff=0.05)
        self.play(m.FadeIn(h), m.FadeIn(im), m.Create(frame), run_time=1.0)
        t = prose("each column is a word $\\vec s \\in \\{0,1\\}^{10}$: $2^{10} = 1024$ possible patterns\nneurons fire together more often than chance: they share an input", font_size=26, color=YELLOW).move_to(pt(0, -2.2))
        self.play(m.FadeIn(t))
        self.wait(HOLD)
        self.next_slide("raster")
        self.clear()

    def maxent_steps(self):
        self.steps("Maximum entropy with measured constraints", [
            (r"\max_P \Big[-\sum_{\vec s}P(\vec s)\ln P(\vec s)\Big]", "assume nothing beyond what was measured"),
            (r"\langle s_i\rangle_P = \langle s_i\rangle_{\text{data}}", "constraint: firing rates"),
            (r"P_1(\vec s) = \frac{1}{Z}e^{\sum_i h_is_i} = \prod_i p_i(s_i)", "multipliers $h_i$: independent neurons"),
            (r"\langle s_is_j\rangle_P = \langle s_is_j\rangle_{\text{data}}", "add pairwise correlations"),
            (r"P_2(\vec s) = \frac{1}{Z}e^{\sum_i h_is_i + \frac{1}{2}\sum_{i\neq j}J_{ij}s_is_j}", "an Ising model, as in Chapter 2"),
        ], eq_size=36)

    def synchrony(self):
        d = data("ch06_maxent")
        K = np.arange(11)
        h = heading("How many neurons fire together? (log scale)")
        ax = plane((0, 10, 2), (-6, 0, 2), width=7.4, height=4.4, at=pt(-1.6, -0.5), xlabel="K", ylabel="\\log_{10}P(K)")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        def pts(arr, col, r=0.09):
            a = np.asarray(arr, float)
            return m.VGroup(*[m.Dot(ax.c2p(k, np.log10(v)), radius=r, color=col) for k, v in zip(K, a) if v > 1e-6])
        obs = pts(d["Kobs"], INK, 0.11)
        p1 = curve(ax, np.c_[K, np.log10(np.maximum(d["K1"], 1e-6))], color=BLUE, width=3)
        p2 = curve(ax, np.c_[K, np.log10(np.maximum(d["K2"], 1e-6))], color=MAGENTA, width=3)
        leg = prose("dots: data\nblue: independent\nmagenta: pairwise", font_size=26).move_to(pt(4.6, 1.0))
        self.play(m.FadeIn(obs), m.FadeIn(leg))
        self.next_slide("data")
        self.play(m.Create(p1))
        w1 = prose("independence: large synchronous\nevents should be extremely rare", font_size=24, color=BLUE).move_to(pt(4.6, -0.8))
        self.play(m.FadeIn(w1))
        self.next_slide("independent")
        self.play(m.Create(p2))
        w2 = prose("pairwise couplings recover them", font_size=24, color=MAGENTA).move_to(pt(4.6, -2.0))
        self.play(m.FadeIn(w2))
        self.wait(HOLD)
        self.next_slide("pairwise")
        self.clear()
