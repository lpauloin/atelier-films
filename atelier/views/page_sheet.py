"""Views laid out on a page: a photo or a cut-out subject on one side, its caption on the other; a title page.

The layout and the timing are here. What makes a page a snow page or a parchment is a `Look`, passed in by the
style: the texture of the page, how a title is written, the rule drawn under it, the fonts of the small lines, how a
cut-out subject is laid.

    Look(page, title, word, rule, cutout, …)   the look of a page
    Rows(title_y, title_t, sub_y, …)           where and when the lines of a caption come, for one view
    caption(o, look, x, texts, T, rows, t, rest)   title, subtitle, rule and lines, one under the other
    place_cutout(o, n, h, x, y, …)             a cut-out subject standing on the page, over its soft shadow

    PhotoPage     a large photo on one side (the style lays it: `plate`), the caption on the other
    CutoutPage    a cut-out subject comes in from one side and stops; the caption on the other side
    TitlePage     the heading of the style (`heading`), then an optional cut-out subject sliding in
    Shards        two to four photos as slanted shards that drop into place on the page
    PlateRow      two or three photos as plates in a row; the style lays each one (`lay`) and writes the legend

A style subclasses a view under its own name, sets `look` and the numbers of its layout, and writes the one method
that draws what only it has (the slanted panel, the pen-drawn circle, the frieze of mountains).
"""

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from atelier.core.engine import ease_out
from atelier.core.photos import center, paste, cutout, mask, photo, view


@dataclass(frozen=True)
class Look:
    """What a style brings to a page. Positions are fractions of the frame, sizes fractions of its height, times seconds."""

    page: Callable  # page(W, H, g) -> a fresh page (BGR), g = seed of its texture
    title: Callable  # title(o, text, x, y, T, t, rest) -> o: the big line of a caption
    word: Callable  # word(o, text, x, y, T, font, t, rest, spacing=, step=) -> o: any other line
    rule: Callable  # rule(o, x, y, length, t) -> o: the rule under the title
    cutout: Callable  # cutout(o, n, h, x, y, mirror) -> o: a cut-out subject, h pixels high, standing at (x, y) pixels
    indent: float  # the small lines start this far right of the title
    sub_font: str  # subtitle: font, spacing between letters, delay between letters
    sub_spacing: float
    sub_delay: float
    rule_dx: float  # where the rule starts, from the left of the caption, and its length
    rule_len: float
    line_font: str  # last lines: font, size, spacing, delay between letters
    line_T: float
    line_spacing: float
    line_delay: float
    line_step: float = 0.058  # from one line to the next
    line_wait: float = 0.25  # seconds between two lines
    split: str | None = None  # the character that separates the lines in the text; None: one single line


@dataclass(frozen=True)
class Rows:
    """Heights (fractions of the frame) of the lines of a caption and the second each one starts to appear."""

    title_y: float
    title_t: float
    sub_y: float
    sub_T: float
    sub_t: float
    rule_y: float
    rule_t: float
    line_y: float
    line_t: float


def caption(o, look, x, texts, T, rows, t, rest):
    """Writes on `o` the caption `texts` = (title, subtitle, lines) from the left edge x: title of size T, subtitle, rule, lines; -> o.

    t = seconds since the start of the shot, rest = seconds left before the text must be gone.
    """
    title, sub, lines = texts
    o = look.title(o, title, x, rows.title_y, T, t - rows.title_t, rest)
    if sub:
        o = look.word(o, sub, x + look.indent, rows.sub_y, rows.sub_T, look.sub_font, t - rows.sub_t, rest, spacing=look.sub_spacing, step=look.sub_delay)
    o = look.rule(o, x + look.rule_dx, rows.rule_y, look.rule_len, t - rows.rule_t)
    if lines:
        for i, line in enumerate(lines.split(look.split) if look.split else [lines]):
            y, ti = rows.line_y + i * look.line_step, t - rows.line_t - i * look.line_wait
            o = look.word(o, line, x + look.indent, y, look.line_T, look.line_font, ti, rest, spacing=look.line_spacing, step=look.line_delay)
    return o


def place_cutout(o, n, h, x, y, mirror=False, shadow=(150, 135, 118), strength=0.5):
    """The cut-out subject of photo `n`, h pixels high, laid on `o`: x = its centre, y = the ground, in pixels; -> o.

    Its soft shadow (colour `shadow`, opacity `strength`) is laid first, slightly to the right.
    """
    a, m, om = cutout(n, int(h))
    if mirror:
        a, m, om = a[:, ::-1], m[:, ::-1], om[:, ::-1]
    hh, w = a.shape[:2]
    oh, ow = om.shape[:2]
    paste(o, np.full((oh, ow, 3), shadow, np.uint8), cv2.convertScaleAbs(om, alpha=strength), int(x - ow / 2 + hh * 0.03), int(y - oh / 2 - hh * 0.01))
    return paste(o, a, m, int(x - w / 2), int(y - hh))


class PhotoPage:
    """A large photo on one side of the page, title, subtitle and line on the other.

    The style gives `look`, `rows`, `text_x` = left edge of the caption when the photo is on the right, on the left,
    and writes `plate(o, t, u, W, H) -> o` that lays the photo. The instance holds n, title, subtitle, line, side ("r":
    photo on the right), g (seed of the page), T (size of the title).
    """

    look = None
    rows = None
    text_x = (0.058, 0.655)

    def plate(s, o, t, u, W, H):
        raise NotImplementedError

    def image(s, t, d, W, H, under=None):
        o = s.look.page(W, H, s.g)
        u = min(1.0, t / max(d, 0.1))
        o = s.plate(o, t, u, W, H)
        x = s.text_x[0] if s.side == "r" else s.text_x[1]
        return caption(o, s.look, x, (s.title, s.subtitle, s.line), s.T, s.rows, t, d - t - 0.1)


class CutoutPage:
    """A cut-out subject enters the page from one side and settles; its name is written on the other side.

    The style gives `look`, `rows`, `T` (size of the title), `text_x`, and the move: `entry` = seconds of the entrance,
    `stand` = where the subject stops (from the centre, fraction of the width), `drift` = how far it keeps sliding
    during the shot, `ground` = height of its feet. `ornament(o, t, sg, W, H) -> o` draws what goes behind it.
    The instance holds n, title, subtitle, line, h (height of the subject), side ("r": subject on the right), g, mirror.
    """

    look = None
    rows = None
    T = 0.150
    text_x = (0.058, 0.60)
    entry, stand, drift, ground = 1.3, 0.19, 0.025, 0.86

    def ornament(s, o, t, sg, W, H):
        return o

    def image(s, t, d, W, H, under=None):
        o = s.look.page(W, H, s.g)
        e = ease_out(t / s.entry, 3)
        u = t / max(d, 0.1)
        sg = 1 if s.side == "r" else -1
        xc = 0.5 + sg * (s.stand + 0.34 * (1 - e) - s.drift * u)
        o = s.ornament(o, t, sg, W, H)
        x = s.text_x[0] if s.side == "r" else s.text_x[1]
        o = caption(o, s.look, x, (s.title, s.subtitle, s.line), s.T, s.rows, t, d - t - 0.1)
        return s.look.cutout(o, s.n, s.h * H, xc * W, H * s.ground, s.mirror)


class TitlePage:
    """A title page: the heading of the style, then an optional cut-out subject that slides in from the right.

    The style gives `look`, writes `heading(o, t, re, W, H) -> o` (re = seconds left in the shot), and sets the move of
    the subject: `entry` = (second it starts, seconds it takes), `slide` = (x at the start, distance travelled), as
    fractions of the width, `ground` = height of its feet. The instance holds animal (a photo name or None), h, g.
    """

    look = None
    entry = (0.8, 1.6)
    slide = (1.12, 0.33)
    ground = 0.89

    def heading(s, o, t, re, W, H):
        raise NotImplementedError

    def image(s, t, d, W, H, under=None):
        o = s.look.page(W, H, s.g)
        o = s.heading(o, t, d - t, W, H)
        if s.animal:
            e = ease_out((t - s.entry[0]) / s.entry[1], 3)
            o = s.look.cutout(o, s.animal, s.h * H, W * (s.slide[0] - s.slide[1] * e - 0.012 * t / max(d, 1)), H * s.ground)
        return o


class Shards:
    """Two to four photos as slanted shards on the page; they drop into place one after the other, alternately from above and from below.

    The style writes `page(W, H, g)`, a fresh page. The instance holds ns (the photos), g (seed of the page) and
    anchors = {photo: (cx, cy)} for the photos whose centre is forced.
    """

    margins = (0.036, 0.066)  # left/right (fraction of the width) and top/bottom (fraction of the height)
    gap = 0.011  # between two shards, fraction of the width
    slant = 0.066  # how far the top of a cut leans from its bottom, fraction of the width
    stagger = 0.13  # seconds between two shards

    def __init__(s, ns, g=8, anchors=None):
        s.ns, s.g, s.anchors = ns, g, anchors or {}

    def page(s, W, H, g):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = s.page(W, H, s.g)
        n = len(s.ns)
        mx, my, gp, sl = s.margins[0] * W, s.margins[1] * H, s.gap * W, s.slant * W
        u = min(1.0, t / max(d, 0.1))
        bh = int(H - 2 * my)
        X = [mx + i * (W - 2 * mx) / n for i in range(n + 1)]
        for i, nm in enumerate(s.ns):
            lt, lb = (mx, mx) if i == 0 else (X[i] + sl / 2 + gp / 2, X[i] - sl / 2 + gp / 2)
            rt, rb = (W - mx, W - mx) if i == n - 1 else (X[i + 1] + sl / 2 - gp / 2, X[i + 1] - sl / 2 - gp / 2)
            x0, x1 = int(min(lt, lb)), int(max(rt, rb))
            bw = x1 - x0
            e = ease_out((t - s.stagger * i) / 0.65, 4)
            if e <= 0:
                continue
            cx, cy = s.anchors.get(nm) or center(nm)
            p = view(photo(nm, int(max(bw, bh) * 1.7)), bw, bh, cx, cy, 1.03 + 0.05 * u)
            m = mask(bw, bh, [(lt - x0, 0), (rt - x0, 0), (rb - x0, bh), (lb - x0, bh)])
            dy = int((1 - e) * H * (1 if i % 2 else -1))
            o = paste(o, p, m, x0, int(my) + dy)
        return o


class PlateRow:
    """Two or three photos as plates in a row on the page, appearing one after the other; an optional legend under them.

    The style writes `page(W, H, g)` (a fresh page), `finish(p)` (the grade of a photo), `lay(o, p, x0, y0, e, i, H) -> o`
    (plate i laid at (x0, y0) pixels; e grows from 0, the plate is complete at 1: the style reveals and frames it its
    own way) and `legend(o, t, d) -> o`. The instance holds ns, g, anchors (forced centres), legend_text (the legend or None).
    """

    margin, gap = 0.055, 0.034  # at both ends and between two plates, fractions of the width
    top = 0.105  # of the plates, fraction of the height
    heights = (0.79, 0.70)  # of the plates, without and with a legend
    stagger, reveal = 0.22, 1.0  # seconds between two plates; seconds a plate takes to appear

    def __init__(s, ns, g=1, anchors=None, legend=None):
        s.ns, s.g, s.anchors, s.legend_text = ns, g, anchors or {}, legend

    def page(s, W, H, g):
        raise NotImplementedError

    def finish(s, p):
        return p

    def lay(s, o, p, x0, y0, e, i, H):
        o[y0 : y0 + p.shape[0], x0 : x0 + p.shape[1]] = p
        return o

    def legend(s, o, t, d):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = s.page(W, H, s.g)
        n = len(s.ns)
        u = min(1.0, t / max(d, 0.1))
        mx, gp = s.margin * W, s.gap * W
        y0 = int(s.top * H)
        bh = int(H * (s.heights[1] if s.legend_text else s.heights[0]))
        bw = int((W - 2 * mx - (n - 1) * gp) / n)
        for i, nm in enumerate(s.ns):
            e = (t - s.stagger * i) / s.reveal
            if e <= 0:
                continue
            cx, cy = s.anchors.get(nm) or center(nm)
            p = s.finish(view(photo(nm, int(max(bw, bh) * 1.7)), bw, bh, cx, cy, 1.02 + 0.05 * u))
            o = s.lay(o, p, int(mx + i * (bw + gp)), y0, e, i, H)
        return s.legend(o, t, d) if s.legend_text else o
