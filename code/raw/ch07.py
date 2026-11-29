"""Deck for Chapter 7: Population Density and Integrate-and-Fire Networks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403

S = theory()


class Deck07(GeoDeck):
    chapter = "Chapter 7"
    title = "Population Density and Integrate-and-Fire Networks"
    subtitle = "A crowd of membrane potentials, its flux, and a self-consistent rate"

    def construct(self):
        self.title_card()
        self.crowd()
        self.fp_steps()
        self.show_figure("ch07_density", "The stationary density: simulation against Brunel's formula",
                         "20 000 independent neurons (histograms) and the exact solution (curves).")
        self.show_figure("ch07_transfer", "Siegert's transfer function",
                         "Noise lets the neuron fire below threshold and smooths the input–output curve.")
        self.show_figure("ch07_coloured", "Filtered noise: the density moves into a plane",
                         "Threshold absorbs only where $\\dot V > 0$; the rate drops like a threshold shift $\\propto\\sqrt{\\tau_s}$.")
        self.selfconsistent()
        self.show_figure("ch07_network", "Asynchronous or oscillating",
                         "2000 inhibitory neurons. Weak coupling: asynchronous (rate 0.300 vs mean field 0.312). Strong coupling with delay: fast oscillation.")
        self.recap(["Population density $P(V, t)$ obeys Fokker–Planck with an absorbing threshold and reinjection at reset",
                    "Firing rate = probability flux through threshold",
                    "Stationary solution gives Siegert's transfer function $\\phi(\\mu, \\sigma)$",
                    "Recurrent network: solve $\\nu = \\phi(\\mu(\\nu), \\sigma(\\nu))$; its stability decides asynchrony vs oscillation"])

    def crowd(self):
        h = heading("A crowd of 300 noisy neurons: a cloud with a leak at the top")
        ax = plane((0, 1, 1), (0, 1.0, 0.5), width=6.0, height=4.6, at=pt(-3.0, -0.5), xlabel="", ylabel="V", ticks=False)
        hx = plane((0, 2.5, 1), (0, 1.0, 0.5), width=3.4, height=4.6, at=pt(3.0, -0.5), xlabel="P(V)", ylabel="", ticks=False)
        th = m.DashedLine(ax.c2p(0, 1), hx.c2p(2.5, 1), color=RED)
        self.play(m.FadeIn(h), m.Create(ax), m.Create(hx), m.Create(th), run_time=0.8)
        rng = np.random.default_rng(1)
        n = 300; xpos = rng.uniform(0.03, 0.97, n); V = np.zeros(n); mu, sig, dt = 0.8, 0.5, 0.005
        dots = m.VGroup(*[m.Dot(ax.c2p(x, 0), radius=0.04, color=TEAL) for x in xpos])
        self.add(dots)
        edges = np.linspace(0, 1, 26)
        Vth = np.linspace(0, 0.999, 200)
        dens, _ = S.lif_density(Vth, mu, sig)
        theory = curve(hx, np.c_[dens, Vth], color=INK, width=3)
        hist = m.VGroup(); self.add(hist)
        fired = 0
        for step in range(240):
            for _ in range(4):
                V += dt * (mu - V) + sig * np.sqrt(dt) * rng.normal(size=n)
                sp = V >= 1; fired += sp.sum(); V[sp] = 0.0
            for d_, x, v in zip(dots, xpos, V):
                d_.move_to(ax.c2p(x, max(v, -0.0)))
                d_.set_color(YELLOW if v > 0.93 else TEAL)
            hh, _ = np.histogram(np.clip(V, 0, 0.999), edges, density=True)
            self.remove(hist)
            hist = m.VGroup(*[m.Rectangle(width=max(1e-3, hx.c2p(min(c, 2.5), 0)[0] - hx.c2p(0, 0)[0]), height=hx.c2p(0, e1)[1] - hx.c2p(0, e0)[1],
                                          fill_color=ORANGE, fill_opacity=0.7, stroke_width=0).move_to(hx.c2p(min(c, 2.5) / 2, (e0 + e1) / 2)) for e0, e1, c in zip(edges[:-1], edges[1:], hh)])
            self.add(hist)
            self.wait(1 / 30)
        self.play(m.Create(theory))
        msg = prose("dots: $\\dot V = -V + \\mu + \\sigma\\xi$, reset to 0 at threshold. White: Brunel's exact density, zero at threshold.\nThe rate is the flux through the top: "
                    + f"simulated {fired / (n * 240 * 4 * dt):.2f}, Siegert {S.siegert(mu, sig):.2f}", font_size=22, color=YELLOW).to_edge(m.DOWN, buff=0.1)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("crowd")
        self.clear()

    def fp_steps(self):
        self.steps("The population density equation", [
            (r"\partial_t P = -\partial_V\big[(\mu - V)P\big] + \frac{\sigma^2}{2}\partial_V^2 P + \nu(t)\delta(V)", "Fokker–Planck plus reinjection at reset"),
            (r"P(1, t) = 0", "absorbing threshold: no neuron lingers there"),
            (r"\nu(t) = -\frac{\sigma^2}{2}\partial_V P(1, t)", "the rate is the diffusive flux out of the top"),
            (r"\frac{1}{\nu} = \tau_{\text{ref}} + \sqrt{\pi}\int_{-\mu/\sigma}^{(1-\mu)/\sigma}e^{u^2}(1 + \operatorname{erf}u)du", "stationary solution: Siegert's formula"),
        ], eq_size=34)

    def selfconsistent(self):
        h = heading("Close the loop: the rate must reproduce itself")
        ax = plane((0, 0.8, 0.2), (0, 0.8, 0.2), width=5.2, height=5.2, at=pt(-3.0, -0.5), xlabel="\\nu_{in}", ylabel="\\nu_{out}")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        diag = curve(ax, np.c_[[0, 0.8], [0, 0.8]], color=MUTED, width=3)
        self.play(m.Create(diag))
        C, mu, sig, tref = 200, 1.0, 0.5, 0.1
        nus = np.linspace(0.005, 0.8, 60)
        J = m.ValueTracker(0.0)
        def phi_curve():
            j = J.get_value()
            y = [S.siegert(mu - C * j * n, np.sqrt(sig ** 2 + C * j ** 2 * n), tref=tref) for n in nus]
            return curve(ax, np.c_[nus, np.minimum(y, 0.8)], color=TEAL, width=4)
        pc = m.always_redraw(phi_curve)
        lab = m.always_redraw(lambda: prose(f"$J = {J.get_value():.3f}$", font_size=28).move_to(pt(3.4, 2.0)))
        self.add(pc, lab)
        eq = tex(r"\nu = \phi\big(\mu - CJ\nu, \sqrt{\sigma^2 + CJ^2\nu}\big)", font_size=36).move_to(pt(3.4, 0.9))
        self.play(m.FadeIn(eq))
        why = prose("each neuron gets $C = 200$ inhibitory inputs\nat rate $\\nu$: they lower the mean\nand add noise.\nThe crossing with the diagonal is the\nnetwork rate (inhibition: always one crossing)", font_size=22, color=YELLOW).move_to(pt(3.4, -1.0))
        self.play(m.FadeIn(why))
        self.next_slide("uncoupled")
        self.play(J.animate.set_value(0.005), run_time=3)
        y0 = 0.312
        dd = m.Dot(ax.c2p(y0, y0), radius=0.11, color=YELLOW)
        t = prose("$\\nu = 0.31$; the simulation gives 0.30", font_size=24, color=YELLOW).move_to(pt(3.4, -2.8))
        self.play(m.FadeIn(dd), m.FadeIn(t))
        self.wait(HOLD)
        self.next_slide("self-consistent")
        self.clear()
