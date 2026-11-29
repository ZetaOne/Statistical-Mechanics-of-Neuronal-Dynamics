"""Deck for Chapter 3: Random Processes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck03(GeoDeck):
    chapter = "Chapter 3"
    title = "Random Processes"
    subtitle = "Master equation, Langevin, Fokker–Planck, and a noisy neuron"

    def construct(self):
        self.title_card()
        self.master_steps()
        self.show_figure("ch03_master", "One neuron is random; the probability is not",
                         "Gillespie runs of a two-state neuron; their average follows the master equation.")
        self.langevin_steps()
        self.cloud()
        self.fp_steps()
        self.add_current_1d2d()
        self.lif()
        self.show_figure("ch03_lif", "Noise makes a sub-threshold neuron fire",
                         "Rate 0.246 in XPPAUT against 0.257 from Siegert's formula; irregular intervals (CV 0.64).")
        self.recap(["Master equation: probability flows in and out of each state",
                    "Langevin: one trajectory, $\\dot x = F(x) + \\sqrt D\\,\\xi(t)$",
                    "Fokker–Planck: the cloud of trajectories drifts (with $F$) and spreads (with $D$)",
                    "Ornstein–Uhlenbeck: Gaussian with variance $D/2k$ at stationarity",
                    "With a threshold the cloud leaks out at the top: that flux is the firing rate"])

    def master_steps(self):
        self.steps("The master equation: probability flows between states", [
            (r"\text{off} \xrightarrow{a} \text{on}, \qquad \text{on} \xrightarrow{b} \text{off}", "a two-state neuron with switching rates"),
            (r"\frac{dP_{\text{on}}}{dt} = a(1 - P_{\text{on}}) - bP_{\text{on}}", "gain from off, loss from on"),
            (r"P_{\text{on}}(\infty) = \frac{a}{a + b}", "flows balance at stationarity"),
            (r"\frac{dP_n}{dt} = \sum_m \big[W_{m\to n}P_m - W_{n\to m}P_n\big]", "the general form: in minus out"),
        ])

    def langevin_steps(self):
        self.steps("Langevin: a single noisy trajectory", [
            (r"\dot x = F(x) + \sqrt{D}\xi(t)", "deterministic drift plus white noise"),
            (r"\langle \xi(t)\xi(t')\rangle = \delta(t - t')", "noise forgets itself instantly"),
            (r"x_{n+1} = x_n + F(x_n)\delta t + \sqrt{D\delta t}z_n", "Euler–Maruyama: noise grows like $\\sqrt{\\delta t}$"),
            (r"F(x) = -kx", "Ornstein–Uhlenbeck: a ball on a spring, kicked at random"),
        ])

    def cloud(self):
        d = data("ch03_ou")
        t, P = d["t"], d["paths"]
        h = heading("400 noisy trajectories become a cloud")
        ax = plane((0, 4, 1), (-1.5, 3, 1.5), width=6.4, height=4.0, at=pt(-2.6, -0.1), xlabel="t", ylabel="x")
        hx = plane((0, 1.2, 0.6), (-1.5, 3, 1.5), width=2.6, height=4.0, at=pt(3.8, -0.1), xlabel="p", ylabel="", ticks=False)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(hx), run_time=1.0)
        k = m.ValueTracker(1)
        sel = np.clip(P[:25], -1.5, 3)
        t = t[t <= 4]; sel = sel[:, :len(t)]
        paths = m.always_redraw(lambda: m.VGroup(*[curve(ax, np.c_[t, p][: max(2, int(k.get_value()))], color=m.interpolate_color(TEAL, BLUE, j / 25), width=1.6) for j, p in enumerate(sel)]))
        xs = np.linspace(-1.5, 3, 60)
        def hist():
            i = min(len(t) - 1, int(k.get_value())); v = P[:, i]
            hh, e = np.histogram(v, bins=xs, density=True)
            g = m.VGroup()
            for y0, y1, c in zip(e[:-1], e[1:], hh):
                if c > 0:
                    g.add(m.Rectangle(width=max(1e-3, hx.c2p(min(c, 1.2), 0)[0] - hx.c2p(0, 0)[0]), height=hx.c2p(0, y1)[1] - hx.c2p(0, y0)[1], fill_color=ORANGE, fill_opacity=0.7, stroke_width=0).move_to(hx.c2p(min(c, 1.2) / 2, (y0 + y1) / 2)))
            tt = t[i]; mu = 2 * np.exp(-tt); s2 = 0.25 * (1 - np.exp(-2 * tt)) + 1e-4
            yy = np.linspace(-1.5, 3, 200); pp = np.minimum(np.exp(-(yy - mu) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2), 1.2)
            g.add(curve(hx, np.c_[pp, yy], color=INK, width=2.5))
            return g
        hd = m.always_redraw(hist)
        self.add(paths, hd)
        self.play(k.animate.set_value(len(t) - 1), run_time=7, rate_func=m.linear)
        msg = prose("histogram of all 400 (orange) against the Fokker–Planck Gaussian (white):\nmean $2e^{-t}$ decays, variance $\\frac{D}{2k}(1 - e^{-2kt})$ saturates", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.1)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("cloud")
        self.clear()

    def fp_steps(self):
        self.steps("Fokker–Planck: how the cloud moves", [
            (r"\partial_t p = -\partial_x\big[F(x)p\big] + \frac{D}{2}\partial_x^2 p", "drift carries probability; diffusion spreads it"),
            (r"J(x) = F(x)p - \frac{D}{2}\partial_x p", "it is a conservation law: $\\partial_t p = -\\partial_x J$"),
            (r"J = 0 \;\Rightarrow\; p(x) \propto e^{-2U(x)/D}, \quad F = -U'", "zero current: Boltzmann with temperature $D/2$"),
            (r"\sigma^2_\infty = \frac{D}{2k}", "Ornstein–Uhlenbeck: $U = kx^2/2$, a Gaussian"),
        ], eq_size=38)

    def lif(self):
        d = data("ch03_lif")
        t, v = d["t"], d["v"]
        h = heading("Add a threshold: the leaky integrate-and-fire neuron")
        ax = plane((0, 40, 10), (0, 1.2, 0.5), width=8.4, height=3.6, at=pt(-1.6, 0.2), xlabel="t", ylabel="V")
        th = m.DashedLine(ax.c2p(0, 1), ax.c2p(40, 1), color=RED)
        mu = m.DashedLine(ax.c2p(0, 0.8), ax.c2p(40, 0.8), color=MUTED)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(th), m.Create(mu), run_time=1.0)
        lt = prose("threshold 1", font_size=22, color=RED).next_to(ax.c2p(40, 1), m.RIGHT, buff=0.1)
        lm = prose("$\\mu = 0.8$", font_size=22, color=MUTED).next_to(ax.c2p(40, 0.8), m.RIGHT, buff=0.1)
        self.play(m.FadeIn(lt), m.FadeIn(lm))
        sel = t <= 40
        self.trace(ax, np.c_[t[sel], v[sel]], color=TEAL, run_time=6, width=2, r=0.05)
        eq = tex(r"\tau\dot V = -V + \mu + \sigma\sqrt{\tau}\xi(t), \quad V \geq 1 \Rightarrow V \to 0", font_size=34).move_to(pt(0, -2.4))
        msg = prose("without noise $V$ would settle at $0.8$ and never fire; noise carries it over the threshold", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.12)
        self.play(m.Write(eq), m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("lif")
        self.clear()

    def add_current_1d2d(self):
        self.steps("Stationary is not still", [
            (r"1\text{-D}: \ \partial_x J = 0,\ J(\pm\infty) = 0 \ \Rightarrow\ J \equiv 0", "on a line the current has nowhere to go: stationary means detailed balance"),
            (r"2\text{-D}: \ \nabla\cdot\vec J = 0 \ \not\Rightarrow\ \vec J = 0", "in the plane it can circulate in closed loops (Chapter 11)"),
        ], eq_size=34)
        self.show_figure("ch11_currents", "A whirlpool of probability",
                         "Two coupled units: symmetric couplings give no current, antisymmetric ones a steady rotation.")
