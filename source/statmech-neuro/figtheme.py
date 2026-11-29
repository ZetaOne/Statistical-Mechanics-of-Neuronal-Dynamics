"""figtheme.py -- every book figure in two versions, for light and for dark reading themes.

figkit.save() calls, in this order:
    thicken(fig)   lines, axes and ticks K times thicker (the same in both versions)
    -> save the light version, transparent background
    darken(fig)    black/grey/white become their opposites, dark colours are lightened (hue kept);
                   colour-mapped images and many-coloured fills (colormaps) are left as they are
    -> save the dark version (figs/dark/), transparent background

The reader shows figs/<name> under light themes and figs/dark/<name> under dark ones.
"""
import colorsys

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.collections import Collection, QuadMesh
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

K = 2.0           # line thickness factor
T = 1.25          # text size factor: tick labels, axis labels, titles, legends, annotations
DARK_BG = "#1a1d17"   # what "white" becomes when it is a fill (legend boxes, label backgrounds)


def enlarge_text(fig, t=T, column_px=730, tick_px=12.5, text_px=13.5, cap=2.4):
    """Text large enough to read where the book shows the figure (about column_px wide): at least T times
    larger, and at least tick_px / text_px on screen, but never more than cap times the original."""
    pt_px = column_px / (fig.get_figwidth() * 72)            # screen px per point when shown at column width
    tick0 = {}
    for ax in fig.axes:
        for a, name in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            tk = a.get_major_ticks()
            if tk:
                tick0[("tick", id(ax), name)] = tk[0].label1.get_fontsize()
    def size(old, px):
        return min(old * cap, max(old * t, px / pt_px))
    for ax in fig.axes:
        for a, name in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            for which, ticks in (("major", a.get_major_ticks()), ("minor", a.get_minor_ticks())):
                if ticks:
                    ax.tick_params(axis=name, which=which, labelsize=size(ticks[0].label1.get_fontsize(), tick_px))
    tick_labels = {id(lb) for ax in fig.axes for a in (ax.xaxis, ax.yaxis)
                   for tk in a.get_major_ticks() + a.get_minor_ticks() for lb in (tk.label1, tk.label2)}
    originals = dict(tick0)
    inside = _inside_texts(fig, tick_labels)
    for o in fig.findobj(Text):
        if id(o) not in tick_labels and o.get_text():
            originals[id(o)] = o.get_fontsize()
            if id(o) in inside:          # legends and notes drawn over the data: grow only a little, or they cover it
                o.set_fontsize(min(o.get_fontsize() * INSIDE_CAP, max(o.get_fontsize(), text_px / pt_px)))
            else:
                o.set_fontsize(size(o.get_fontsize(), text_px))
    fit_titles(fig, originals)
    declutter(fig, originals)
    same_ticks(fig)


INSIDE_CAP = 1.3      # most a legend or a note inside a plot may grow


def _inside_texts(fig, tick_labels):
    """Texts (legend entries, annotations) whose centre lies inside a plotting area, not titles or axis labels."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    own = {id(t) for ax in fig.axes for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label)}
    boxes = [ax.bbox for ax in fig.axes if ax.axison]
    out = set()
    for t in fig.findobj(Text):
        if id(t) in tick_labels or id(t) in own or not t.get_text().strip() or not t.get_visible():
            continue
        try:
            b = t.get_window_extent(r)
        except Exception:
            continue
        cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
        if any(bb.x0 < cx < bb.x1 and bb.y0 < cy < bb.y1 for bb in boxes):
            out.add(id(t))
    return out


def same_ticks(fig):
    """One tick-label size for the whole figure (the smallest any panel needed), so panels match."""
    sizes = [tk[0].label1.get_fontsize() for ax in fig.axes if ax.axison
             for tk in (ax.xaxis.get_major_ticks(), ax.yaxis.get_major_ticks()) if tk and tk[0].label1.get_visible()]
    if len(sizes) > 1 and max(sizes) > min(sizes) * 1.02:
        for ax in fig.axes:
            ax.tick_params(axis="both", which="both", labelsize=min(sizes))


OVERLAPS = {}          # figure title or id -> overlaps left after decluttering (figkit writes them to figs/overlaps.json)


def _boxes(fig, r):
    """Text boxes (tick labels, labels, titles, annotations, legend boxes) in display pixels."""
    from matplotlib.legend import Legend
    legends = [o for o in fig.findobj(Legend) if o.get_visible()]
    inside = {id(t) for lg in legends for t in lg.findobj(Text)}
    out = []
    for t in fig.findobj(Text):
        if id(t) in inside or not t.get_visible() or not t.get_text().strip():
            continue
        try:
            b = t.get_window_extent(r)
        except Exception:
            continue
        if b.width * b.height > 4:
            out.append(("text", t, b))
    for lg in legends:
        out.append(("legend", lg, lg.get_window_extent(r)))
    return out


def _collisions(fig):
    """Pairs of colliding boxes: returns (count, set of the artists involved)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bx = _boxes(fig, r)
    n, hit = 0, []
    for i in range(len(bx)):
        for j in range(i + 1, len(bx)):
            a, b = bx[i][2], bx[j][2]
            w = min(a.x1, b.x1) - max(a.x0, b.x0); h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 1 and h > 1 and w * h > max(20, 0.04 * min(a.width * a.height, b.width * b.height)):
                n += 1; hit += [bx[i][1], bx[j][1]]
    return n, hit


def _overlaps(fig):
    return _collisions(fig)[0]


def declutter(fig, originals, steps=10):
    """If enlarged texts collide, shrink them back step by step (never below their original size).
    First, panel labels (a), (b)... that sit on a long panel title are lifted above it."""
    import re
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        tb = ax.title.get_window_extent(r) if ax.title.get_text() else None
        for t in ax.texts:
            if tb is None or not re.fullmatch(r"\([a-z]\)", t.get_text().strip()):
                continue
            lb = t.get_window_extent(r)
            if min(lb.x1, tb.x1) - max(lb.x0, tb.x0) > 1 and min(lb.y1, tb.y1) - max(lb.y0, tb.y0) > 1:
                top = ax.transAxes.inverted().transform((0, tb.y1))[1]
                t.set_y(top + 0.01); t.set_va("bottom")
    n, hit = _collisions(fig)
    tick_owner = {}
    for ax in fig.axes:
        for a, name in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            for tk in a.get_major_ticks() + a.get_minor_ticks():
                for lb in (tk.label1, tk.label2):
                    tick_owner[id(lb)] = (ax, name)
    for _ in range(steps):
        if n == 0:
            break
        shrunk = False
        done_axes = set()
        for t in {id(x): x for x in hit}.values():        # shrink only the texts that collide
            own = tick_owner.get(id(t))
            if own:
                ax, name = own
                if (id(ax), name) in done_axes:
                    continue
                done_axes.add((id(ax), name))
                lo = originals.get(("tick", id(ax), name))
                tk = (ax.xaxis if name == "x" else ax.yaxis).get_major_ticks()
                if tk and lo and tk[0].label1.get_fontsize() > lo * 1.001:
                    ax.tick_params(axis=name, which="both", labelsize=max(lo, tk[0].label1.get_fontsize() * 0.9)); shrunk = True
                else:                                       # at its original size and still crowded: drop minor labels
                    axis = ax.xaxis if name == "x" else ax.yaxis
                    if any(m.label1.get_visible() and m.label1.get_text() for m in axis.get_minor_ticks()):
                        from matplotlib.ticker import NullFormatter
                        axis.set_minor_formatter(NullFormatter()); shrunk = True
            elif isinstance(t, Text):
                lo = originals.get(id(t))
                if lo is not None and t.get_fontsize() > lo * 1.001:
                    t.set_fontsize(max(lo, t.get_fontsize() * 0.9)); shrunk = True
        if not shrunk:
            break
        n, hit = _collisions(fig)
    if n:                                    # still colliding: let matplotlib re-space the panels, keep it only if it helps
        import warnings
        pos = [ax.get_position() for ax in fig.axes]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig.tight_layout()
            n2 = _overlaps(fig)
        except Exception:
            n2 = n + 1
        if n2 < n:
            n = n2
        else:
            for ax, p0 in zip(fig.axes, pos):
                ax.set_position(p0)
    for _ in range(2):                       # last resort: a larger canvas (same text sizes) gives crowded panels room
        if not n:
            break
        w, h = fig.get_size_inches()
        pos = [ax.get_position() for ax in fig.axes]
        fig.set_size_inches(w * 1.15, h * 1.15)
        n2 = _overlaps(fig)
        if n2 < n:
            n = n2
        else:
            fig.set_size_inches(w, h)
            for ax, p0 in zip(fig.axes, pos):
                ax.set_position(p0)
            break
    fig._overlaps_left = n


def fit_titles(fig, originals):
    """Panel titles no wider than their panel (and clear of the (a), (b) label): shrink an enlarged title
    until it fits, but never below its original size."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        box = ax.get_window_extent(r)
        for t in (ax.title, ax._left_title, ax._right_title):
            if not t.get_text():
                continue
            lo = originals.get(id(t), t.get_fontsize())
            for _ in range(12):
                w = t.get_window_extent(r).width
                room = box.width * (0.88 if t is ax.title else 1.0)     # leave space for the panel label
                if w <= room or t.get_fontsize() <= lo:
                    break
                t.set_fontsize(max(lo, t.get_fontsize() * max(0.85, room / w)))


def thicken(fig, k=K):
    for o in fig.findobj():
        if isinstance(o, Line2D):
            o.set_linewidth(o.get_linewidth() * k)
        elif isinstance(o, Collection) and not isinstance(o, QuadMesh):
            lw = o.get_linewidths()
            if lw is not None and len(np.atleast_1d(lw)):
                o.set_linewidths(np.atleast_1d(lw) * k)
        elif isinstance(o, Patch):
            o.set_linewidth(o.get_linewidth() * k)
    for ax in fig.axes:
        for which in ("major", "minor"):
            for a in (ax.xaxis, ax.yaxis):
                t = a.get_major_ticks()[:1] if which == "major" else a.get_minor_ticks()[:1]
                if t:
                    w = t[0].tick1line.get_markeredgewidth()
                    ax.tick_params(axis="x" if a is ax.xaxis else "y", which=which, width=w * k)


def _dark(c):
    """One RGBA colour for a dark background."""
    r, g, b, a = mcolors.to_rgba(c)
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    if s < 0.28 or l < 0.08 or l > 0.97:          # neutral (incl. bluish ink): invert the lightness
        l2 = 0.93 - 0.82 * l
        s2 = s * 0.5
    else:                                          # coloured: keep the hue, lift dark ones
        l2 = max(l, 0.64) if l < 0.64 else l
        s2 = min(1.0, s * 1.05)
    r, g, b = colorsys.hls_to_rgb(h, l2, s2)
    return (r, g, b, a)


def _is_white(c):
    r, g, b, a = mcolors.to_rgba(c)
    return a > 0 and min(r, g, b) > 0.94


def _fill(c):
    """A fill colour: white fills become the dark page colour, others as _dark."""
    if _is_white(c):
        r, g, b = mcolors.to_rgb(DARK_BG)
        return (r, g, b, mcolors.to_rgba(c)[3])
    return _dark(c)


def _arr(cs, f):
    cs = np.atleast_2d(cs)
    return np.array([f(c) for c in cs]) if len(cs) else cs


def darken(fig):
    for o in fig.findobj():
        if isinstance(o, (AxesImage, QuadMesh)):
            continue
        if isinstance(o, Line2D):
            o.set_color(_dark(o.get_color()))
            mfc, mec = o.get_markerfacecolor(), o.get_markeredgecolor()
            if mcolors.to_rgba(mfc)[3] > 0:
                o.set_markerfacecolor(_fill(mfc))
            if mcolors.to_rgba(mec)[3] > 0:
                o.set_markeredgecolor(_dark(mec))
        elif isinstance(o, Text):
            o.set_color(_dark(o.get_color()))
            bp = o.get_bbox_patch()
            if bp is not None:
                bp.set_facecolor(_fill(bp.get_facecolor()))
                bp.set_edgecolor(_dark(bp.get_edgecolor()))
        elif isinstance(o, Collection):
            fc = o.get_facecolors()
            if len(fc) and len({tuple(np.round(c, 3)) for c in fc}) <= 8:      # not a colormap
                o.set_facecolors(_arr(fc, _fill))
            ec = o.get_edgecolors()
            if len(ec) and len({tuple(np.round(c, 3)) for c in ec}) <= 8:
                o.set_edgecolors(_arr(ec, _dark))
        elif isinstance(o, Patch):
            if o is fig.patch or any(o is ax.patch for ax in fig.axes):
                continue
            o.set_facecolor(_fill(o.get_facecolor()))
            o.set_edgecolor(_dark(o.get_edgecolor()))
    for ax in fig.axes:
        ax.tick_params(colors=_dark(mcolors.to_rgba("#3d4650")), which="both")
