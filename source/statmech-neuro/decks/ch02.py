"""Deck for Chapter 2: Probability, Entropy and the Ising Model."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck02(GeoDeck):
    chapter = "Chapter 2"
    title = "Probability, Entropy and the Ising Model"
    subtitle = "Coupled binary units, mean field, and noise as temperature"

    def construct(self):
        self.title_card()
        self.spread()
        self.show_figure("ch02_boltzmann", "Boltzmann distributions at three temperatures",
                         "Low $T$: the ground state. High $T$: all levels. Entropy rises with temperature.")
        self.ising_steps()
        self.snapshots()
        self.mf_steps()
        self.show_figure("ch02_meanfield", "Mean field against the exact 2-D Ising model",
                         "Mean field predicts $T_c = 4$; Monte Carlo and Onsager give $T_c = 2.27$. Susceptibility peaks at $T_c$.")
        self.add_dimension()
        self.show_figure("ch02_ising3d_render", "Critical clusters in three dimensions",
                         "$48^3$ spins at $T_c$: the largest Fortuin–Kasteleyn clusters, the objects a Wolff update flips.")
        self.sigmoid()
        self.recap(["Entropy $S = -\\sum p\\ln p$ measures spread; Boltzmann maximises it at fixed $\\langle E\\rangle$",
                    "Ising energy $E = -J\\sum s_is_j - h\\sum s_i$: neighbours like to agree",
                    "Mean field: $m = \\tanh(\\beta(zJm + h))$, a transition at $T_c = zJ$",
                    "Noise turns a hard threshold into a sigmoid: $P(s = 1) = 1/(1 + e^{-2\\beta h})$"])

    def spread(self):
        h = heading("Entropy measures how spread out a distribution is")
        self.play(m.FadeIn(h), run_time=0.6)
        ax = plane((0, 8, 2), (0, 1, 0.5), width=6.0, height=3.8, at=pt(-2.8, -0.6), xlabel="i", ylabel="p_i")
        self.play(m.Create(ax))
        a = m.ValueTracker(6.0)
        def probs():
            w = np.exp(-a.get_value() * np.arange(8) / 7.0)
            return w / w.sum()
        bars = m.always_redraw(lambda: m.VGroup(*[m.Rectangle(width=0.55, height=max(1e-3, ax.c2p(0, p)[1] - ax.c2p(0, 0)[1]), fill_color=TEAL, fill_opacity=0.85, stroke_width=0).move_to(ax.c2p(i + 0.5, p / 2)) for i, p in enumerate(probs())]))
        S = m.always_redraw(lambda: prose(f"$S = {-(probs() * np.log(probs())).sum():.2f}$    (max $\\ln 8 = 2.08$)", font_size=28).move_to(pt(3.6, 1.2)))
        self.add(bars, S)
        why = prose("one sure outcome: $S = 0$\nall eight equal: $S = \\ln 8$\n$S$ = average surprise $-\\ln p$", font_size=26, color=YELLOW).move_to(pt(3.6, -0.6))
        self.play(m.FadeIn(why))
        self.next_slide("narrow")
        self.play(a.animate.set_value(0.0), run_time=4)
        self.wait(HOLD)
        self.next_slide("flat")
        self.clear()

    def ising_steps(self):
        self.steps("The Ising model: neighbours like to agree", [
            (r"s_i = \pm 1", "each unit (spin, neuron) is up or down"),
            (r"E(\vec s) = -J\sum_{\langle ij\rangle} s_i s_j - h\sum_i s_i", "aligned neighbours lower the energy by $2J$"),
            (r"p(\vec s) = \frac{e^{-\beta E(\vec s)}}{Z}", "Boltzmann: low energy (agreement) is likely"),
            (r"m = \frac{1}{N}\sum_i \langle s_i\rangle", "order parameter: the magnetisation"),
        ])

    def snapshots(self):
        d = data("ch02_snaps")
        h = heading("A 160 × 160 lattice at three temperatures")
        ims = []
        for j, (k, lab) in enumerate([("T1.60", "$T = 1.6$: ordered"), ("T2.27", "$T = T_c = 2.27$: all scales"), ("T3.50", "$T = 3.5$: disordered")]):
            im = image_from_array(d[k].astype(float), cmap="coolwarm", vmin=-1.3, vmax=1.3, height=3.8).move_to(pt(-4.4 + 4.4 * j, -0.3))
            t = prose(lab, font_size=24).next_to(im, m.DOWN, buff=0.2)
            ims.append(m.Group(im, t))
        self.play(m.FadeIn(h), run_time=0.6)
        for g in ims:
            self.play(m.FadeIn(g), run_time=0.8)
            self.next_slide("snapshot")
        msg = prose("at $T_c$ islands within islands: no typical size (a critical point, Chapter 0)", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("critical")
        self.clear()

    def mf_steps(self):
        self.steps("Mean field: replace the neighbours by their average", [
            (r"h_i^{\mathrm{eff}} = J\sum_{j \in \partial i} s_j + h \approx zJm + h", "$z$ neighbours, each with average $m$"),
            (r"\langle s_i\rangle = \frac{e^{\beta h^{\mathrm{eff}}} - e^{-\beta h^{\mathrm{eff}}}}{e^{\beta h^{\mathrm{eff}}} + e^{-\beta h^{\mathrm{eff}}}}", "one spin in a field: two states, Boltzmann weights"),
            (r"m = \tanh\big(\beta(zJm + h)\big)", "self-consistency: the average must reproduce itself"),
            (r"\beta zJ = 1 \;\Rightarrow\; T_c = zJ", "slope of $\\tanh$ at the origin crosses 1: a pitchfork"),
        ], eq_size=36)

    def sigmoid(self):
        h = heading("Temperature as noise: a threshold becomes a sigmoid")
        ax = plane((-3, 3, 1), (0, 1, 0.5), width=6.4, height=4.2, at=pt(-2.4, -0.5), xlabel="h", ylabel="P(s = 1)")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        T = m.ValueTracker(0.02)
        xs = np.linspace(-3, 3, 400)
        c = m.always_redraw(lambda: curve(ax, np.c_[xs, 1 / (1 + np.exp(-2 * xs / T.get_value()))], color=MAGENTA, width=4))
        lab = m.always_redraw(lambda: prose(f"$T = {T.get_value():.2f}$", font_size=30).move_to(pt(3.8, 1.6)))
        eq = tex(r"P(s=1) = \frac{1}{1 + e^{-2h/T}}", font_size=40).move_to(pt(3.8, 0.4))
        self.add(c, lab)
        self.play(m.FadeIn(eq))
        why = prose("Glauber dynamics: a unit flips with\nthe Boltzmann odds of its two states.\nThe noisier, the softer the threshold:\na stochastic neuron", font_size=24, color=YELLOW).move_to(pt(3.8, -1.4))
        self.play(m.FadeIn(why))
        self.next_slide("hard threshold")
        self.play(T.animate.set_value(2.0), run_time=4)
        self.wait(HOLD)
        self.next_slide("sigmoid")
        self.clear()

    def add_dimension(self):
        """Item 14: mean field improves with the number of neighbours z = 2d (Monte Carlo T_c in d = 2, 3, 4)."""
        d = data("ch02_ising3d")
        h = heading("More neighbours, better mean field")
        self.play(m.FadeIn(h), run_time=0.6)
        ax = plane((1, 4, 1), (0, 8, 2), width=4.8, height=4.4, at=pt(-3.6, -0.5), xlabel="d", ylabel="T_c")
        self.play(m.Create(ax), run_time=0.8)
        ds = np.array([1.0, 2.0, 3.0, 4.0])
        mf = curve(ax, np.column_stack([ds, 2 * ds]), color=MUTED, width=4)
        self.play(m.Create(mf), run_time=0.8)
        self.add(prose("mean field $T_c = 2d$", font_size=22, color=MUTED).move_to(ax.c2p(1.9, 7.3)))
        self.next_slide("mean field line")
        meas = [float(d[f"d{k}_cross"][-1, 0]) for k in (2, 3, 4)]
        dots = m.VGroup(*[dot(ax, (k, v), color=MAGENTA, r=0.11) for k, v in zip((2, 3, 4), meas)])
        self.play(m.FadeIn(dots), run_time=0.8)
        rows = m.VGroup(*[prose(f"$d = {k}$: Monte Carlo {v:.3f}, mean field {2*k}, ratio {v/(2*k):.2f}", font_size=24, color=INK)
                          for k, v in zip((2, 3, 4), meas)]).arrange(m.DOWN, aligned_edge=m.LEFT, buff=0.3)
        rows.scale_to_fit_width(min(rows.width, 6.6)).move_to(pt(3.0, 0.6))
        for r in rows:
            self.play(m.FadeIn(r, shift=m.RIGHT * 0.2), run_time=0.5)
        self.next_slide("measured Tc")
        why = prose("each spin feels the sum of $2d$ neighbours;\nthe more terms, the better the sum averages out\n(law of large numbers). Mean field is exact above $d = 4$.",
                    font_size=24, color=YELLOW, width=6.6).move_to(pt(3.0, -2.2))
        self.play(m.FadeIn(why), run_time=0.6)
        self.wait(HOLD)
        self.next_slide("why")
        self.clear()
