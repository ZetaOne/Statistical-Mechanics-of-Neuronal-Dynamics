"""Deck for Chapter 0: A Statistical Mechanics Primer."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from math import comb
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck00(GeoDeck):
    chapter = "Chapter 0 · Primer"
    title = "Statistical Mechanics in Brief"
    subtitle = "Counting, the Boltzmann distribution, free energy and phase transitions"

    def construct(self):
        self.title_card()
        self.counting()
        self.boltzmann_steps()
        self.boltzmann_bars()
        self.z_steps()
        self.show_figure("ch00_fdt", "Fluctuations equal response",
                         "Heat capacity of the 2-D Ising model two ways: slope of $\\langle E\\rangle$ and energy variance $/T^2$.")
        self.mean_field()
        self.landau()
        self.add_landau3d()
        self.show_figure("ch00_landau", "Landau free energy: second- and first-order transitions",
                         "A quartic term with positive sign gives a smooth (second-order) transition; a negative one, a jump.")
        self.show_figure("ch00_corr", "At the critical point correlations become long-ranged",
                         "Spin correlations $C(r)$: exponential decay away from $T_c$, a power law $r^{-1/4}$ at $T_c$.")
        self.recap(["Macrostates with many microstates win: entropy $S = -\\sum p\\ln p$",
                    "Maximum entropy at fixed $\\langle E\\rangle$ gives Boltzmann: $p \\propto e^{-\\beta E}$",
                    "$\\ln Z$ generates averages and fluctuations; $F = -T\\ln Z = E - TS$",
                    "In equilibrium, fluctuations equal response ($C = \\mathrm{Var}(E)/T^2$)",
                    "Phase transition: the free-energy minimum splits; at $T_c$ correlations become long-ranged"])

    # ------------------------------------------------------------------
    def counting(self):
        h = heading("Most microstates look alike: count them")
        ax = plane((0, 1, 0.25), (0, 1, 0.5), width=7.6, height=4.2, at=pt(-1.8, -0.6), xlabel="k/N", ylabel="P/P_{max}")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        Nv = m.ValueTracker(10)

        def bars():
            N = int(Nv.get_value())
            ks = np.arange(N + 1)
            w = np.array([comb(N, int(k)) for k in ks], float)
            w /= w.max()
            bw = 0.92 / (N + 1)
            g = m.VGroup()
            for k, y in zip(ks, w):
                if y < 0.01:
                    continue
                x = k / N
                g.add(m.Rectangle(width=ax.c2p(bw, 0)[0] - ax.c2p(0, 0)[0], height=max(1e-3, ax.c2p(0, y)[1] - ax.c2p(0, 0)[1]),
                                  fill_color=TEAL, fill_opacity=0.85, stroke_width=0).move_to(ax.c2p(x, y / 2)))
            return g
        b = m.always_redraw(bars)
        lab = m.always_redraw(lambda: prose(f"$N = {int(Nv.get_value())}$ neurons, each on or off", font_size=26).move_to(pt(-1.8, 2.3)))
        self.add(b, lab)
        side = prose("ways to have $k$ of $N$ on: $\\binom{N}{k}$\nit piles up at $k/N = 1/2$\nand the peak narrows\nlike $1/\\sqrt{N}$", font_size=26, color=YELLOW, width=4.4).move_to(pt(4.6, 0))
        self.play(m.FadeIn(side))
        self.next_slide("binomial")
        self.play(Nv.animate.set_value(400), run_time=5, rate_func=m.linear)
        t = prose("a macrostate (here $k/N$) is almost certain when it has overwhelmingly many microstates", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.2)
        self.play(m.FadeIn(t))
        self.wait(HOLD)
        self.next_slide("entropy wins")
        self.clear()

    def boltzmann_steps(self):
        self.steps("Maximum entropy at fixed mean energy gives Boltzmann", [
            (r"S = -\sum_\sigma p_\sigma \ln p_\sigma", "entropy: how spread out the distribution is"),
            (r"\mathcal L = S - \lambda_0 \Big(\sum_\sigma p_\sigma - 1\Big) - \beta \Big(\sum_\sigma p_\sigma E_\sigma - \bar E\Big)", "constraints: normalised, fixed mean energy"),
            (r"\frac{\partial \mathcal L}{\partial p_\sigma} = -\ln p_\sigma - 1 - \lambda_0 - \beta E_\sigma = 0", "maximise: set each derivative to zero"),
            (r"p_\sigma = \frac{e^{-\beta E_\sigma}}{Z}, \qquad Z = \sum_\sigma e^{-\beta E_\sigma}", "Boltzmann; $Z$ fixes the normalisation, $\\beta = 1/T$"),
        ], eq_size=36)

    def boltzmann_bars(self):
        h = heading("Temperature decides how far up the energy ladder we go")
        E = np.array([0, 1, 2, 3, 4, 5], float)
        ax = plane((0, 6, 1), (0, 1, 0.5), width=6.4, height=4.2, at=pt(-2.6, -0.6), xlabel="E", ylabel="p(E)")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        T = m.ValueTracker(0.3)

        def bars():
            w = np.exp(-E / T.get_value()); p = w / w.sum()
            return m.VGroup(*[m.Rectangle(width=0.7, height=max(1e-3, ax.c2p(0, pi)[1] - ax.c2p(0, 0)[1]), fill_color=ORANGE,
                                          fill_opacity=0.85, stroke_width=0).move_to(ax.c2p(e + 0.5, pi / 2)) for e, pi in zip(E, p)])
        b = m.always_redraw(bars)
        lab = m.always_redraw(lambda: prose(f"$T = {T.get_value():.2f}$", font_size=32).move_to(pt(3.8, 1.4)))
        self.add(b, lab)
        txt = prose("each level is weighted by $e^{-E/T}$\nlow $T$: only the ground state\nhigh $T$: all levels nearly equal", font_size=26, color=YELLOW, width=5.6).move_to(pt(3.9, -0.6))
        self.play(m.FadeIn(txt))
        self.next_slide("low T")
        self.play(T.animate.set_value(8.0), run_time=5, rate_func=m.smooth)
        self.wait(HOLD)
        self.next_slide("high T")
        self.clear()

    def z_steps(self):
        self.steps("The partition function generates everything", [
            (r"\langle E \rangle = \frac{1}{Z}\sum_\sigma E_\sigma e^{-\beta E_\sigma} = -\frac{\partial \ln Z}{\partial \beta}", "each derivative of $e^{-\\beta E}$ pulls down a factor $-E$"),
            (r"\langle E^2\rangle - \langle E\rangle^2 = \frac{\partial^2 \ln Z}{\partial \beta^2}", "a second derivative gives the variance"),
            (r"C = \frac{\partial \langle E\rangle}{\partial T} = \frac{\langle E^2\rangle - \langle E\rangle^2}{T^2}", "response = fluctuation: chain rule $\\partial_T = -\\beta^2\\partial_\\beta$"),
            (r"F = -T\ln Z = \langle E\rangle - TS", "free energy: energy against entropy"),
        ], eq_size=36)

    def mean_field(self):
        h = heading("Mean field: a crossing that splits in two")
        ax = plane((-1.5, 1.5, 0.5), (-1.2, 1.2, 0.6), width=6.0, height=4.8, at=pt(-2.6, -0.5), xlabel="m", ylabel="")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        xs = np.linspace(-1.5, 1.5, 300)
        xd = np.linspace(-1.2, 1.2, 50)
        diag = curve(ax, np.c_[xd, xd], color=MUTED, width=3)
        T = m.ValueTracker(1.6)
        tanh_c = m.always_redraw(lambda: curve(ax, np.c_[xs, np.tanh(xs / T.get_value())], color=TEAL, width=4))

        def roots():
            t = T.get_value(); g = m.VGroup(m.Dot(ax.c2p(0, 0), radius=0.09, color=YELLOW))
            if t < 1:
                r = 0.9
                for _ in range(200):
                    r = np.tanh(r / t)
                g.add(m.Dot(ax.c2p(r, r), radius=0.09, color=YELLOW), m.Dot(ax.c2p(-r, -r), radius=0.09, color=YELLOW))
            return g
        rd = m.always_redraw(roots)
        lab = m.always_redraw(lambda: prose(f"$T/T_c = {T.get_value():.2f}$", font_size=30).move_to(pt(3.6, 1.8)))
        eq = tex(r"m = \tanh\Big(\frac{T_c}{T}m\Big)", font_size=40).move_to(pt(3.6, 0.6))
        self.play(m.Create(diag), m.FadeIn(eq), run_time=0.8)
        self.add(tanh_c, rd, lab)
        why = prose("each spin feels the average field\nof its $z$ neighbours, $zJm$;\n$T_c = zJ$ is where the slope of\n$\\tanh$ at 0 equals 1", font_size=24, color=YELLOW).move_to(pt(3.7, -1.5))
        self.play(m.FadeIn(why))
        self.next_slide("above Tc")
        self.play(T.animate.set_value(0.5), run_time=5, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("below Tc")
        self.clear()

    def landau(self):
        h = heading("The free-energy landscape: one valley becomes two")
        ax = plane((-1.2, 1.2, 0.6), (-0.1, 0.3, 0.1), width=6.2, height=4.6, at=pt(-2.6, -0.5), xlabel="m", ylabel="f(m)")
        self.play(m.FadeIn(h), m.Create(ax), run_time=1.0)
        xs = np.linspace(-1.2, 1.2, 400)
        T = m.ValueTracker(1.3)
        f = lambda x, t: np.where(np.abs((t - 1) / 2 * x ** 2 + t / 12 * x ** 4 - 0.1) <= 0.2, (t - 1) / 2 * x ** 2 + t / 12 * x ** 4, np.nan)
        land = m.always_redraw(lambda: curve(ax, np.c_[xs, f(xs, T.get_value())], color=ORANGE, width=4))

        def ball():
            t = T.get_value(); x = np.sqrt(max(0, 3 * (1 - t) / t)) if t < 1 else 0.0
            return m.Dot(ax.c2p(x, (t - 1) / 2 * x ** 2 + t / 12 * x ** 4 + 0.012), radius=0.12, color=MAGENTA)
        bd = m.always_redraw(ball)
        lab = m.always_redraw(lambda: prose(f"$T/T_c = {T.get_value():.2f}$", font_size=30).move_to(pt(3.6, 1.8)))
        eq = tex(r"f(m) \approx \frac{T - T_c}{2}m^2 + \frac{T}{12}m^4", font_size=36).move_to(pt(3.6, 0.6))
        self.add(land, bd, lab)
        self.play(m.FadeIn(eq))
        why = prose("the $m^2$ coefficient changes sign at $T_c$:\nthe bottom of the valley at $m = 0$\nbecomes a hill, and the ball\nrolls to $m = \\pm\\sqrt{3(T_c - T)/T}$", font_size=24, color=YELLOW).move_to(pt(3.7, -1.4))
        self.play(m.FadeIn(why))
        self.next_slide("one valley")
        self.play(T.animate.set_value(0.8), run_time=5, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("two valleys")
        self.clear()

    def add_landau3d(self):
        """Item 8: the Landau free energy as a rendered surface over (m, T) (Blender still)."""
        h = heading("One valley splits into two: the free energy over $(m, T)$")
        im = m.ImageMobject(str(DATA / "blender" / "ch00_landau3d_dark.png"))
        im.scale_to_fit_height(6.0).move_to(pt(0, -0.45))
        self.play(m.FadeIn(h), m.FadeIn(im), run_time=1.0)
        c = prose("hot slices: one valley; at $T_c = 4$ the floor goes flat; below, two grooves at $m = \\pm m^*(T)$", font_size=22, color=MUTED).to_edge(m.DOWN, buff=0.12)
        self.play(m.FadeIn(c))
        self.wait(HOLD)
        self.next_slide("landau surface")
        self.clear()
