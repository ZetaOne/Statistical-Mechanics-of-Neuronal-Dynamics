"""Deck for Chapter 14: Where Next."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck14(GeoDeck):
    chapter = "Chapter 14"
    title = "Where Next"
    subtitle = "How the pieces fit, where the tools stop, and open questions"

    def construct(self):
        self.title_card()
        self.show_figure("ch14_map", "How the pieces fit", "The methods of this book (left) and the neural phenomena they explain (right).", height=5.8)
        self.pictures()
        self.bullets("Where the tools stop working", [
            "Detailed balance fails for asymmetric connections: response $\\neq$ fluctuation",
            "Weak random couplings miss structure: cell types, low-rank parts, space",
            "Infinite $N$ misses small circuits: loop expansions, exact reductions",
            "Stationary inputs miss behaviour and learning: time-dependent mean field",
            "Recordings see a tiny fraction of neurons: correct for subsampling",
        ], font_size=26)
        self.bullets("Open questions", [
            "Is cortex critical, or slightly subcritical and reverberating?",
            "How much is random connectivity plus a small structured part?",
            "Do weak correlations help or limit population codes?",
            "Learning: from Gardner's volume to deep and recurrent networks",
            "Beyond mean field for columns of thousands of neurons",
        ], font_size=26)
        self.recap(["Draw the picture first: valleys, crossings, clouds, particles in potentials",
                    "Equilibrium tools for symmetric networks; dynamic mean field for the rest",
                    "Fluctuations: linear response, loops, and critical points"])

    def pictures(self):
        h = heading("Every result in this book was first a picture")
        self.play(m.FadeIn(h), run_time=0.6)
        cells = []
        boxes = [("a landscape and its valleys", "Hopfield, Landau (Ch. 0, 4)"), ("curves whose crossings are solutions", "mean field (Ch. 2, 7)"),
                 ("a cloud and how it moves", "Fokker–Planck (Ch. 3, 7)"), ("a particle rolling in a potential", "dynamic mean field (Ch. 9)"),
                 ("a disc of eigenvalues", "chaos (Ch. 9)"), ("a random walk to zero", "avalanches (Ch. 13)")]
        for k, (a, b) in enumerate(boxes):
            r = m.RoundedRectangle(width=4.0, height=1.9, corner_radius=0.15, stroke_color=[TEAL, MAGENTA, ORANGE][k % 3], stroke_width=3)
            r.move_to(pt(-4.3 + 4.3 * (k % 3), 1.0 - 2.4 * (k // 3)))
            t1 = prose(a, font_size=24, width=3.6).move_to(r.get_center() + pt(0, 0.3))
            t2 = prose(b, font_size=20, color=MUTED, width=3.6).move_to(r.get_center() + pt(0, -0.45))
            cells.append(m.VGroup(r, t1, t2))
        for c in cells:
            self.play(m.FadeIn(c, shift=m.UP * 0.1), run_time=0.5)
        self.wait(HOLD)
        self.next_slide("pictures")
        self.clear()
