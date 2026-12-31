"""styles/banquise.py: light, graphic style (snow page, midnight-blue ink, slanted shards, cutout animals). Rejected for the Spitsbergen film, kept as an example of a "white paper" style.
Views: FullFrame (full-frame photo, slow move towards the subject, optional title on a bevelled snow band), Splinters (2 to 4 photos as slanted shards on the snow page), Fiche (large photo in a slanted panel, text on the snow), Titre (title page: big word, rule, small line, optional cutout animal sliding in), Pose (cutout animal entering the white page, with its name).
Transitions: crack (the ice cracks open along a slant), blanc (fade through snow white)."""

import cv2, numpy as np, functools, math
from atelier.core import engine
from atelier.core.engine import smooth, ease_out, write_text, text_width, D
from atelier.core.photos import *
from atelier.core.photos import _noise
from atelier.views import full_frame, page_sheet
from atelier.compose import ornaments
from atelier.textures import paper
from atelier.text import captions

# names from before the translation, for montages that star-import this module

SNOW = (248, 246, 243)
INK = (52, 38, 22)
ICE = (200, 170, 88)  # BGR
SNOW = (248, 246, 243)
INK = (52, 38, 22)
ICE = (200, 170, 88)  # BGR
SNOW = (248, 246, 243)
INK = (52, 38, 22)
ICE = (200, 170, 88)  # BGR


def relief(W, H, g=3, step=14, strength=20):
    """the white page of this look, crossed by faint contour lines (kept in memory: copy it before drawing)"""
    return paper.contoured(W, H, g, step, strength, SNOW)


def page(W, H, g=3):
    return relief(W, H, g).copy()


def rule(o, x, y, l, t, ep=0.0045, colour=ICE):
    """ice-blue bar that grows from its left end"""
    return ornaments.growing_rule(o, x, y, l, t, ep, colour)


word = captions.writer("big", 0.04, INK, 0.03, centred=False)  # word(o, s, x, y, T, name, t, remaining, inter, coul, step)


class FullFrame(full_frame.BannerFrame):
    """full-frame photo, slow move towards the subject; bandeau = (gros, fin), i.e. (big, small) text on a bevelled band of snow"""

    z = (1.0, 1.07)

    def banner(s, o, t, d, W, H):
        e = ease_out((t - 0.35) / 0.7, 4)
        re = d - t
        if e > 0:
            e *= min(1.0, max(0.0, re / 0.3))
            hb = 0.150 * H
            y = H - hb * e
            bi = 0.042 * H
            m = mask(W, H, [(0, y), (W, y - bi), (W, H), (0, H)])
            o = paste(o, relief(W, H, 5), cv2.convertScaleAbs(m, alpha=0.94), 0, 0)
            g, f = s.banner_text
            T = 0.068
            x = 0.058
            yb = 1 - hb / H * 0.30
            o = word(o, g, x, yb, T, "big", t - 0.6, re - 0.1)
            lg = text_width(g, "big", T, 0.04) * H / W
            o = rule(o, x + lg + 0.014, yb - 0.020, 0.03, t - 0.8)
            o = word(o, f, x + lg + 0.058, yb - 0.004, 0.044, "thin", t - 0.85, re - 0.1, spacing=0.16, step=0.014)
        return o


class Splinters(page_sheet.Shards):
    """2 to 4 photos as slanted shards on the snow page; they drop into place one after the other"""

    def page(s, W, H, g):
        return page(W, H, g)


def lay(o, n, h, x, y, mirror=False):
    """cutout animal: x = centre, y = ground (pixels)"""
    return page_sheet.place_cutout(o, n, h, x, y, mirror, (150, 135, 118), 0.5)


# the snow page as the shared page views see it: big midnight-blue word, thin ice-blue rule, small spaced capitals
SNOW_PAGE = page_sheet.Look(
    page=lambda W, H, g: page(W, H, g),
    title=lambda o, s, x, y, T, t, remaining: word(o, s, x, y, T, "big", t, remaining),
    word=lambda *a, **k: word(*a, **k),
    rule=lambda o, x, y, l, t: rule(o, x, y, l, t),
    cutout=lambda *a: lay(*a),
    indent=0.003,
    sub_font="thin",
    sub_spacing=0.20,
    sub_delay=0.016,
    rule_dx=0.003,
    rule_len=0.16,
    line_font="demi",
    line_T=0.033,
    line_spacing=0.14,
    line_delay=0.012,
)


class Card(page_sheet.PhotoPage):
    """large photo in a slanted panel, text on the snow: title, subtitle, line"""

    look = SNOW_PAGE
    rows = page_sheet.Rows(title_y=0.440, title_t=0.45, sub_y=0.548, sub_T=0.060, sub_t=0.7, rule_y=0.590, rule_t=0.8, line_y=0.655, line_t=1.0)
    text_x = (0.058, 0.655)

    def __init__(s, n, title, subtitle="", line="", side="d", g=5, anchor=None, T=0.150):
        s.n, s.title, s.subtitle, s.line, s.side, s.g, s.anchor, s.T = n, title, subtitle, line, side, g, anchor, T

    def plate(s, o, t, u, W, H):
        """the photo in its slanted panel, sliding in from its side"""
        xt, xb = 0.392 * W, 0.468 * W
        pw = int(W - xt)
        cx, cy = s.anchor or center(s.n)
        p = view(photo(s.n, int(W * 1.3)), pw, H, cx, cy, 1.02 + 0.05 * u)
        dx = int((1 - ease_out(t / 0.75, 4)) * W * 0.62)
        if s.side == "d":
            return paste(o, p, mask(pw, H, [(0, 0), (pw, 0), (pw, H), (xb - xt, H)]), int(xt) + dx, 0)
        return paste(o, p, mask(pw, H, [(0, 0), (pw, 0), (pw - (xb - xt), H), (0, H)]), -dx, 0)


class Title(page_sheet.TitlePage):
    """title page: big word, rule of its width, small line; an optional cutout animal slides in"""

    look = SNOW_PAGE
    entry, slide, ground = (0.8, 1.6), (1.12, 0.33), 0.89

    def __init__(s, big, small, animal=None, h=0.31, g=3):
        s.big, s.small, s.animal, s.h, s.g = big, small, animal, h, g

    def heading(s, o, t, re, W, H):
        T = 0.231
        x = 0.078
        o = word(o, s.big, x, 0.444, T, "big", t - 0.3, re - 0.15, spacing=0.07, step=0.07)
        lg = text_width(s.big, "big", T, 0.07) * H / W
        o = rule(o, x + 0.003, 0.546, lg - 0.003, t - 0.9)
        return word(o, s.small, x + 0.003, 0.612, 0.043, "demi", t - 1.2, re - 0.15, spacing=0.16, step=0.02)


class Pose(page_sheet.CutoutPage):
    """cutout animal that enters the white page, with its name"""

    look = SNOW_PAGE
    rows = page_sheet.Rows(title_y=0.400, title_t=0.4, sub_y=0.508, sub_T=0.060, sub_t=0.65, rule_y=0.550, rule_t=0.8, line_y=0.615, line_t=1.0)
    T = 0.150
    text_x = (0.058, 0.60)
    entry, stand, drift, ground = 1.3, 0.19, 0.025, 0.86

    def __init__(s, n, title, subtitle="", line="", h=0.50, side="d", g=4, mirror=False):
        s.n, s.title, s.subtitle, s.line, s.h, s.side, s.g, s.mirror = n, title, subtitle, line, h, side, g, mirror


from atelier.wipes import page_moves, through

crack = page_moves.slant_crack


def white(A, B, e):
    """fade through snow white"""
    return through.through_colour(A, B, e, SNOW)


engine.EXTRA.update(crack=crack, white=white)
