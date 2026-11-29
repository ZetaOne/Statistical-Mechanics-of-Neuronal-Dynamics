"""Deck for Chapter 10: Synchrony."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck10(GeoDeck):
    chapter = "Chapter 10"
    title = "Synchrony"
    subtitle = "Kuramoto oscillators, Ott–Antonsen, and exact firing-rate equations"

    def construct(self):
        self.title_card()
        self.circle()
        self.kuramoto_steps()
        self.show_figure("ch10_order", "The synchronisation transition at $K_c = 2\\Delta$",
                         "Simulations of 4000 oscillators (dots) against Ott–Antonsen (line), and the approach in time.")
        self.oa_phase_line()
        self.mpr_steps()
        self.show_figure("ch10_mpr", "10 000 spiking neurons and two equations",
                         "brian2 network of quadratic integrate-and-fire neurons against the exact firing-rate equations (XPPAUT).")
        self.recap(["Order parameter $re^{i\\psi}$: the centre of mass of phases on the circle",
                    "Lorentzian frequencies: synchrony at $K_c = 2\\Delta$, $r = \\sqrt{1 - 2\\Delta/K}$",
                    "Ott–Antonsen: the infinite population reduces to $\\dot r = -\\Delta r + \\frac K2 r(1 - r^2)$",
                    "QIF networks: exact equations for rate and mean voltage; bistability and transient oscillations"])

    def circle(self):
        h = heading("Oscillators on a circle: the centre of mass is the order parameter")
        R = 2.4; c0 = pt(-3.0, -0.5)
        ring = m.Circle(radius=R, color=MUTED, stroke_width=2).move_to(c0)
        self.play(m.FadeIn(h), m.Create(ring), run_time=0.8)
        rng = np.random.default_rng(2)
        N = 200; Dl = 0.5
        om = Dl * np.tan(np.pi * (rng.random(N) - 0.5)); om = np.clip(om, -8, 8)
        th = rng.uniform(0, 2 * np.pi, N)
        dots = m.VGroup(*[m.Dot(c0 + R * np.array([np.cos(a), np.sin(a), 0]), radius=0.06, color=phase_color((o / 3 + 0.5))) for a, o in zip(th, om)])
        arrow = m.Arrow(c0, c0 + pt(0.01, 0), buff=0, color=YELLOW, stroke_width=6)
        self.add(dots, arrow)
        Kv = m.ValueTracker(0.3)
        lab = m.always_redraw(lambda: prose(f"$K = {Kv.get_value():.1f}$    ($K_c = 1$)", font_size=30).move_to(pt(3.6, 2.0)))
        self.add(lab)
        eq = tex(r"\dot\theta_j = \omega_j + Kr\sin(\psi - \theta_j)", font_size=36).move_to(pt(3.6, 0.9))
        why = prose("each oscillator is pulled towards the\ncrowd's mean phase $\\psi$ with strength $Kr$.\nWeak $K$: the spread of frequencies wins.\nStrong $K$: a locked cluster forms and\nthe arrow ($re^{i\\psi}$) grows.", font_size=22, color=YELLOW).move_to(pt(3.6, -1.0))
        self.play(m.FadeIn(eq), m.FadeIn(why))
        rt = m.always_redraw(lambda: prose(f"$r = {abs(np.exp(1j * th).mean()):.2f}$", font_size=30, color=YELLOW).move_to(pt(3.6, -2.9)))
        self.add(rt)
        self.next_slide("incoherent")
        dt = 0.05
        for step in range(320):
            if step == 80:
                self.next_slide("raise K")
            if step >= 80:
                Kv.set_value(min(3.0, 0.3 + (step - 80) * 0.02))
            for _ in range(2):
                z = np.exp(1j * th).mean()
                th = th + dt * (om + Kv.get_value() * abs(z) * np.sin(np.angle(z) - th))
            z = np.exp(1j * th).mean()
            for d_, a in zip(dots, th):
                d_.move_to(c0 + R * np.array([np.cos(a), np.sin(a), 0]))
            self.remove(arrow)
            arrow = m.Arrow(c0, c0 + R * np.array([z.real, z.imag, 0]) + pt(1e-3, 0), buff=0, color=YELLOW, stroke_width=6, max_tip_length_to_length_ratio=0.15)
            self.add(arrow)
            self.wait(1 / 30)
        self.wait(HOLD)
        self.next_slide("synchrony")
        self.clear()

    def kuramoto_steps(self):
        self.steps("The Kuramoto model and its transition", [
            (r"\dot\theta_j = \omega_j + \frac{K}{N}\sum_k \sin(\theta_k - \theta_j)", "all-to-all sinusoidal coupling"),
            (r"re^{i\psi} = \frac{1}{N}\sum_k e^{i\theta_k}", "centre of mass of the phases"),
            (r"\dot\theta_j = \omega_j + Kr\sin(\psi - \theta_j)", "multiply by $e^{-i\\theta_j}$, take the imaginary part: mean field is exact"),
            (r"r = \sqrt{1 - \frac{2\Delta}{K}}, \quad K > K_c = 2\Delta", "Lorentzian frequencies of half-width $\\Delta$"),
        ], eq_size=36)

    def oa_phase_line(self):
        h = heading("Ott–Antonsen: the whole population on one line")
        ax = plane((0, 1, 0.5), (-0.3, 0.3, 0.3), width=6.6, height=3.8, at=pt(-2.4, -0.3), xlabel="r", ylabel="\\dot r")
        self.play(m.FadeIn(h), m.Create(ax), run_time=0.8)
        Dl = 0.5
        K = m.ValueTracker(0.6)
        rs = np.linspace(0, 1, 200)
        F = lambda r, k: -Dl * r + k / 2 * r * (1 - r ** 2)
        cv = m.always_redraw(lambda: curve(ax, np.c_[rs, F(rs, K.get_value())], color=TEAL, width=4))
        zero = m.Line(ax.c2p(0, 0), ax.c2p(1, 0), color=MUTED)
        def fps():
            k = K.get_value(); g = m.VGroup()
            if k > 2 * Dl:
                rr = np.sqrt(1 - 2 * Dl / k)
                g.add(m.Dot(ax.c2p(rr, 0), radius=0.11, color=YELLOW), m.Dot(ax.c2p(0, 0), radius=0.11, color=m.BLACK, stroke_color=YELLOW, stroke_width=3))
            else:
                g.add(m.Dot(ax.c2p(0, 0), radius=0.11, color=YELLOW))
            g.add(flow_arrows(ax, np.linspace(0.08, 0.95, 8), lambda r: F(r, k)))
            return g
        fp = m.always_redraw(fps)
        lab = m.always_redraw(lambda: prose(f"$K = {K.get_value():.2f}$", font_size=30).move_to(pt(4.2, 1.8)))
        eq = tex(r"\dot r = -\Delta r + \frac{K}{2}r(1 - r^2)", font_size=36).move_to(pt(4.2, 0.8))
        self.add(zero, cv, fp, lab)
        self.play(m.FadeIn(eq))
        why = prose("a pitchfork at $K = 2\\Delta$:\nincoherence ($r = 0$) loses\nstability to a partly locked\nstate", font_size=24, color=YELLOW).move_to(pt(4.3, -0.8))
        self.play(m.FadeIn(why))
        self.next_slide("below Kc")
        self.play(K.animate.set_value(3.0), run_time=5, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("above Kc")
        self.clear()

    def mpr_steps(self):
        self.steps("Spiking neurons: exact firing-rate equations", [
            (r"\dot V_j = V_j^2 + \eta_j + Jr + I(t)", "quadratic integrate-and-fire; spike at $+\\infty$, reset to $-\\infty$"),
            (r"V = \tan(\theta/2)", "a QIF neuron is a θ-neuron: a phase oscillator"),
            (r"\eta_j \sim \text{Lorentzian}(\bar\eta, \Delta)", "Ott–Antonsen applies exactly"),
            (r"\dot r = \frac{\Delta}{\pi} + 2rv, \quad \dot v = v^2 + \bar\eta + Jr + I - \pi^2r^2", "rate and mean voltage: two exact equations"),
        ], eq_size=34)
