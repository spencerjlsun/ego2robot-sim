"""Inch-coordinate drawing canvas (origin top-left) with automatic text-collision QA."""
import itertools

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

from common import INK, WHITE, CARD, EDGE, photo


class Canvas:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.axis('off')
        self.containers = []          # (text artist, (x, y, w, h)) that must stay inside
        self.renderer = self.fig.canvas.get_renderer()

    # ---------------------------------------------------------------- primitives
    def box(self, x, y, w, h, fc=CARD, ec='none', lw=.6, r=.05, z=1, ls='-', alpha=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec,
                           lw=lw, zorder=z, ls=ls, alpha=alpha)
        self.ax.add_patch(p)
        return p

    def rect(self, x, y, w, h, fc='none', ec=INK, lw=.5, z=3, ls='-', hatch=None, alpha=1):
        p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls, hatch=hatch, alpha=alpha)
        self.ax.add_patch(p)
        return p

    def text(self, x, y, s, size=6.5, weight='normal', color=INK, ha='left', va='top', within=None,
             z=6, style='normal', **kw):
        t = self.ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                         zorder=z, fontstyle=style, **kw)
        if within is not None:
            self.containers.append((t, within))
        return t

    def width(self, t):
        bb = t.get_window_extent(self.renderer)
        return bb.width/self.fig.dpi, bb.height/self.fig.dpi

    def chip(self, x, y, s, size=5.6, fc=INK, color=WHITE, weight='bold', pad=.035, z=7, ha='left'):
        """Label with an auto-sized rounded background. (x, y) is the top-left corner (or top-right)."""
        t = self.text(0, 0, s, size=size, weight=weight, color=color, z=z+1, va='center')
        tw, th = self.width(t)
        w, h = tw+2*pad, th+1.3*pad
        x0 = x-w if ha == 'right' else x
        t.set_position((x0+pad, y+h/2))
        self.box(x0, y, w, h, fc=fc, r=min(.03, h/2.2), z=z, alpha=.82 if isinstance(fc, tuple) else 1)
        return x0, y, w, h

    def image(self, arr, x, y, w, h, z=2, border=EDGE, lw=.6, radius=.034):
        frame = self.box(x, y, w, h, fc='none', ec=border or 'none', lw=lw,
                         r=radius, z=z+.1)
        im = self.ax.imshow(arr, extent=[x, x+w, y+h, y], zorder=z,
                            interpolation='lanczos', aspect='auto')
        im.set_clip_path(frame)

    def tile(self, source, label, x, y, w, h, wide=None, crop=None, zoom=None,
             scale=.33, gamma=.86, size=5.5):
        self.image(photo(source, w/h, crop, gamma), x, y, w, h)
        if wide:
            iw, ih = scale*w, min(.54*h, scale*w*.85)
            ix, iy = x+w-iw-.027, y+h-ih-.027
            for d in (.012, .022):
                self.box(ix-d, iy-d*.5, iw+d*1.6, ih+1.5*d, fc=INK, alpha=.13, r=.028, z=3)
            self.image(photo(wide, iw/ih, zoom, .87), ix, iy, iw, ih,
                       z=4, border=WHITE, lw=.8, radius=.022)
        self.chip(x+.026, y+.026, label, size=size, fc=(.025,.055,.105,.82), pad=.032)

    def arrow(self, p, q, color=INK, lw=.8, style='-|>', ms=6, conn='arc3', z=5, ls='-'):
        a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=color,
                            connectionstyle=conn, zorder=z, linestyle=ls, shrinkA=0, shrinkB=0)
        self.ax.add_patch(a)
        return a

    def line(self, xs, ys, color=INK, lw=.6, z=4, ls='-'):
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, ls=ls, solid_capstyle='round')


# -------------------------------------------------------------------- QA
def _texts(fig):
    out = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        if not ax.axison:
            out += [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
            continue
        cand = list(ax.texts) + [ax.title, ax._left_title, ax._right_title, ax.xaxis.label,
                                 ax.yaxis.label]
        for axis in (ax.xaxis, ax.yaxis):
            if not axis.get_visible():
                continue
            try:
                ticks = axis._update_ticks()
            except Exception:
                ticks = axis.get_major_ticks()
            for tk in ticks:
                cand += [tk.label1, tk.label2]
        leg = ax.get_legend()
        if leg is not None:
            cand += list(leg.get_texts())
        out += [t for t in cand if t.get_visible() and t.get_text().strip()]
    out += [t for t in fig.texts if t.get_visible() and t.get_text().strip()]
    return out


def audit(fig, containers=(), tol=.004):
    """Return a list of text defects: out of figure, out of container, or overlapping text."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    dpi = fig.dpi
    issues, boxes = [], []
    for t in _texts(fig):
        bb = t.get_window_extent(r)
        x0, x1, y0, y1 = bb.x0/dpi, bb.x1/dpi, H-bb.y1/dpi, H-bb.y0/dpi   # inches, top-left origin
        if x0 < -tol or y0 < -tol or x1 > W+tol or y1 > H+tol:
            issues.append(f'outside figure: {t.get_text()!r}')
        boxes.append((t, (x0, y0, x1, y1)))
    lookup = dict((id(t), b) for t, b in boxes)
    for t, (cx, cy, cw, ch) in containers:
        if id(t) not in lookup:
            continue
        x0, y0, x1, y1 = lookup[id(t)]
        if x0 < cx-tol or y0 < cy-tol or x1 > cx+cw+tol or y1 > cy+ch+tol:
            issues.append(f'outside container: {t.get_text()!r}')
    shrink = .012
    for (a, p), (b, q) in itertools.combinations(boxes, 2):
        if (p[0]+shrink < q[2]-shrink and q[0]+shrink < p[2]-shrink and
                p[1]+shrink < q[3]-shrink and q[1]+shrink < p[3]-shrink):
            issues.append(f'overlap: {a.get_text()!r} / {b.get_text()!r}')
    return issues
