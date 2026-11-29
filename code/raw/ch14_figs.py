"""Chapter 14 figure: a map connecting the methods of the book to the neural phenomena they explain.
Run:  .venv/bin/python scripts/statmech-neuro/figs/ch14_figs.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import figkit as K

METHODS = [("Boltzmann distribution,\nmaximum entropy", "Ch. 2, 6"), ("mean field,\nself-consistency", "Ch. 2, 4, 7, 9, 10"),
           ("master equation,\nFokker–Planck", "Ch. 3, 7"), ("linear response,\nsystem-size expansion", "Ch. 11"),
           ("path integrals,\nloop expansion", "Ch. 12"), ("critical phenomena,\nuniversality", "Ch. 0, 13")]
PHEN = [("memory as attractors", "Ch. 4–5"), ("collective spike patterns", "Ch. 6"), ("firing rates and gain functions", "Ch. 7"),
        ("irregular firing, balance", "Ch. 8"), ("chaos and rich dynamics", "Ch. 9"), ("rhythms and synchrony", "Ch. 7, 10"),
        ("correlations, finite size", "Ch. 11–12"), ("avalanches, criticality", "Ch. 13")]
LINKS = [(0, 0), (0, 1), (1, 0), (1, 2), (1, 4), (1, 5), (2, 2), (2, 3), (2, 6), (3, 6), (3, 1), (4, 6), (4, 4), (5, 7), (5, 4), (1, 3)]


def make_map():
    fig, ax = plt.subplots(figsize=(12.6, 6.6))
    ym = [6.2 - 1.15 * k for k in range(len(METHODS))]
    yp = [6.4 - 0.88 * k for k in range(len(PHEN))]
    for (t, c), y in zip(METHODS, ym):
        ax.add_patch(FancyBboxPatch((0.2, y - 0.42), 3.6, 0.84, boxstyle="round,pad=0.03", fc=K.BLUE, alpha=0.12, ec=K.BLUE, lw=1.6))
        ax.text(2.0, y + 0.05, t, ha="center", va="center", fontsize=10)
        ax.text(3.75, y - 0.33, c, ha="right", va="center", fontsize=8, color=K.GREY)
    for (t, c), y in zip(PHEN, yp):
        ax.add_patch(FancyBboxPatch((8.0, y - 0.32), 3.8, 0.64, boxstyle="round,pad=0.03", fc=K.ACC2, alpha=0.12, ec=K.ACC2, lw=1.6))
        ax.text(9.9, y + 0.02, t, ha="center", va="center", fontsize=10)
        ax.text(11.75, y - 0.24, c, ha="right", va="center", fontsize=8, color=K.GREY)
    for i, j in LINKS:
        ax.annotate("", (8.0, yp[j]), (3.85, ym[i]), arrowprops=dict(arrowstyle="-|>", color=K.GREY, lw=1.0, alpha=0.8))
    ax.text(2.0, 7.2, "statistical physics", ha="center", fontsize=13, color=K.BLUE)
    ax.text(9.9, 7.2, "neural phenomena", ha="center", fontsize=13, color=K.ACC2)
    ax.set_xlim(0, 12); ax.set_ylim(-0.4, 7.6); ax.axis("off")
    K.save(fig, "ch14_map", wide=True)


if __name__ == "__main__":
    make_map()
