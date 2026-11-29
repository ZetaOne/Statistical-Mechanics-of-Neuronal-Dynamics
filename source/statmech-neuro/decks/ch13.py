"""Deck for Chapter 13: Criticality and Neuronal Avalanches."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import manimgx as m
from deckkit import *  # noqa: F401,F403


class Deck13(GeoDeck):
    chapter = "Chapter 13"
    title = "Criticality and Neuronal Avalanches"
    subtitle = "Branching ratio one, power laws, directed percolation, and subsampling"

    def construct(self):
        self.title_card()
        self.tree()
        self.walk_steps()
        self.show_figure("ch13_branching", "A power law only at $\\sigma = 1$",
                         "400 000 cascades: sizes follow $s^{-3/2}$ and durations $T^{-2}$ at criticality; cut off otherwise.")
        self.network()
        self.show_figure("ch13_network", "Avalanches in a network of 10 000 neurons",
                         "Subcritical: small blips. Critical: bursts of all sizes, $s^{-3/2}$. Supercritical: never silent.")
        self.percolation()
        self.show_figure("ch13_subsampling", "We record only a few neurons",
                         "The same critical network seen through 100%, 10%, 1% of its neurons: subsampling bends the distribution.")
        self.recap(["Branching ratio $\\sigma$: activity dies ($\\sigma < 1$), runs away ($\\sigma > 1$), or is critical ($\\sigma = 1$)",
                    "Critical cascades are random walks to zero: $P(s) \\propto s^{-3/2}$, $P(T) \\propto T^{-2}$",
                    "Absorbing-state transitions form the directed-percolation class",
                    "Subsampling distorts avalanche statistics; power laws alone are not proof"])

    def tree(self):
        h = heading("One spike triggers $\\sigma$ more, on average")
        self.play(m.FadeIn(h), run_time=0.6)
        rng = np.random.default_rng(11)
        for k, (sig, col, x0) in enumerate([(0.7, BLUE, -4.5), (1.0, MAGENTA, 0.0), (1.4, ORANGE, 4.5)]):
            title = prose(f"$\\sigma = {sig}$", font_size=28, color=col).move_to(pt(x0, 2.5))
            self.play(m.FadeIn(title), run_time=0.4)
            for seed in range(200):
                r = np.random.default_rng(seed + 31 * k); gens = [[0.0]]
                ok = True
                for g in range(6):
                    nxt = []
                    for _ in gens[-1]:
                        nxt += [0.0] * r.poisson(sig)
                    if len(nxt) > 40:
                        ok = False; break
                    gens.append(nxt)
                    if not nxt:
                        break
                big = max(map(len, gens))
                if sig < 1 and ok and 3 <= len(gens) <= 5 and not gens[-1] and big >= 2:
                    break
                if sig == 1 and ok and len(gens) >= 6 and big >= 3:
                    break
                if sig > 1 and ok and len(gens) >= 6:
                    break
            prev = [pt(x0, 1.9)]
            lines = m.VGroup(); dots = m.VGroup(m.Dot(prev[0], radius=0.07, color=col))
            par = [0]
            r = np.random.default_rng(seed + 31 * k)
            gens2 = [[pt(x0, 1.9)]]
            for g in range(1, len(gens)):
                n = len(gens[g])
                if n == 0:
                    break
                y = 1.9 - 0.75 * g
                xs = np.linspace(x0 - 1.9, x0 + 1.9, n + 2)[1:-1] if n > 1 else [x0]
                cur = [pt(xx, y) for xx in xs]
                parents = np.sort(r.integers(0, len(gens2[-1]), n))
                for c, p in zip(cur, parents):
                    lines.add(m.Line(gens2[-1][p], c, color=col, stroke_width=2, stroke_opacity=0.7))
                    dots.add(m.Dot(c, radius=0.06, color=col))
                gens2.append(cur)
            self.play(m.Create(lines), m.FadeIn(dots), run_time=1.2)
            self.next_slide(f"sigma {sig}")
        msg = prose("subcritical cascades die fast; supercritical ones explode; at $\\sigma = 1$ there is no typical size", font_size=24, color=YELLOW).to_edge(m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("trees")
        self.clear()

    def walk_steps(self):
        self.steps("Why power laws: a random walk to zero", [
            (r"n_{t+1} = \sum_{i=1}^{n_t}\text{Poisson}(\sigma)", "each active unit has a random number of offspring"),
            (r"\langle n_{t+1}\rangle = \sigma n_t", "on average, multiplied by $\\sigma$ each step"),
            (r"\sigma = 1: \quad \langle n_{t+1} - n_t\rangle = 0", "an unbiased random walk; the cascade ends when it hits zero"),
            (r"P(T) \propto T^{-2}, \qquad P(s) \propto s^{-3/2}", "first-return statistics: the mean-field exponents"),
            (r"\langle s\rangle = \frac{1}{1 - \sigma}", "subcritical mean size: diverges as $\\sigma \\to 1$"),
        ], eq_size=36)

    def network(self):
        d = data("ch13_network")
        h = heading("A network of 10 000 neurons in the three regimes")
        rows = [("c0.8", "$\\sigma = 0.8$", BLUE, 12), ("c1.0", "$\\sigma = 1$", MAGENTA, 70), ("c1.05", "$\\sigma = 1.05$", ORANGE, 1300)]
        axs = [plane((0, 1500, 500), (0, top, top), width=9.4, height=1.5, at=pt(0.6, 1.5 - 2.05 * j), xlabel="t", ylabel="") for j, (_, _, _, top) in enumerate(rows)]
        self.play(m.FadeIn(h), *[m.Create(a) for a in axs], run_time=0.8)
        labs = m.VGroup(*[prose(lab, font_size=26, color=col).next_to(axs[j], m.LEFT, buff=0.9) for j, (_, lab, col, _) in enumerate(rows)])
        self.play(m.FadeIn(labs))
        k = m.ValueTracker(2)
        t = np.arange(1500)
        cv = m.always_redraw(lambda: m.VGroup(*[curve(axs[j], np.c_[t, np.minimum(d[key], top)][: max(2, int(k.get_value()))], color=col, width=1.6) for j, (key, _, col, top) in enumerate(rows)]))
        self.add(cv)
        self.play(k.animate.set_value(1500), run_time=6, rate_func=m.linear)
        self.wait(HOLD)
        self.next_slide("network")
        self.clear()

    def percolation(self):
        d = data("ch13_dp")
        h = heading("Directed percolation: the universality class of absorbing states")
        self.play(m.FadeIn(h), run_time=0.6)
        for j, (key, lab) in enumerate([("p0.62", "$p < p_c$: dies"), ("p0.6447", "$p = p_c = 0.6447$: fractal"), ("p0.68", "$p > p_c$: survives")]):
            A = d[key].astype(float)
            im = image_from_array(A, cmap="gray", vmin=0, vmax=1, height=4.2, origin_lower=False).move_to(pt(-4.4 + 4.4 * j, -0.2))
            t = prose(lab, font_size=24).next_to(im, m.DOWN, buff=0.15)
            self.play(m.FadeIn(im), m.FadeIn(t), run_time=0.8)
            self.next_slide("dp")
        msg = prose("time runs down; a site is active if a neighbour was and the bond is open (probability $p$). Once all is silent, it stays silent.", font_size=22, color=YELLOW, width=12.4).next_to(h, m.DOWN, buff=0.15)
        self.play(m.FadeIn(msg))
        self.wait(HOLD)
        self.next_slide("percolation")
        self.clear()
