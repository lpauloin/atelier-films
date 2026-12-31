"""grimoire.py: "epic travel tale" style (parchment, sepia and red ink, old lettering, framed plates).
Each view: image(t, d, W, H, under=None) -> BGR image.
Views: FullFrame (full-frame photo, slow push in, optional title on a parchment ribbon), Plates (2 or 3 photos as pen-framed plates on the parchment), Fiche (bestiary: large framed plate on one side, name with a drop cap on the other), Titre (title page: framed parchment, big title, red rule, pen-drawn mountain frieze, optional cutout animal), ChapterCard (chapter page: "Chapter III", title, rule), Pose (bestiary: the cutout animal enters the parchment inside a pen-drawn circle).
Transitions: ink (the new image spreads like an ink stain), leaflet (crossfade through the parchment)."""

import cv2, numpy as np, functools, math
from atelier.core import engine
from atelier.core.engine import smooth, ease_out, write_text, text_width, D
from atelier.core.photos import photo, view, subject, center, paste, mask, cutout, _noise, ink_mask, _ink_field
from atelier.views import full_frame, page_sheet
from atelier.compose import ornaments
from atelier.grading import looks
from atelier.textures import paper, vignette
from atelier.text import captions, glyphs

# names from before the translation, for montages that star-import this module

INK = (30, 38, 54)
RED = (34, 40, 150)
PAPER = (176, 208, 228)  # BGR


def parchment_texture(W, H, g=1):
    """old paper in the colour of this look: large stains, fine fibres, browned edges (kept in memory: copy it before drawing)"""
    return paper.aged(W, H, g, PAPER)


def page(W, H, g=1):
    return parchment_texture(W, H, g).copy()


def apply_ink(o, m, colour=INK, strength=0.92):
    """lays down ink (m = mask 0-255): the ink darkens the paper"""
    return ornaments.ink(o, m, colour, strength)


stroke = ornaments.pen_stroke  # stroke(m, p, q, ep, g, n): pen stroke, slightly shaky


def frame(o, x0, y0, x1, y1, ep, g=0, corners=True, colour=INK):
    """double pen-drawn rule, diamonds at the corners"""
    return ornaments.pen_frame(o, x0, y0, x1, y1, ep, colour, g, corners)


@functools.lru_cache(4)
def mountains(W, h, g=7):
    """frieze of pen-drawn mountains, as on an old map"""
    m = np.zeros((h, W), np.uint8)
    r = np.random.default_rng(g)
    x = -0.02 * W
    ep = max(1.4, h / 46)
    while x < W * 1.02:
        w = h * r.uniform(0.55, 1.25)
        hh = h * r.uniform(0.45, 0.96)
        s = (x + w * r.uniform(0.40, 0.56), h - hh)
        A, B = (x, h - 2), (x + w, h - 2)
        cv2.fillPoly(m, [np.int32([A, s, B])], 0)
        stroke(m, A, s, ep, int(x))
        stroke(m, s, B, ep, int(x) + 1)
        for k in range(int(4 + hh / h * 7)):  # hatching of the slope in shadow
            u = (k + 1) / (4 + hh / h * 7 + 1)
            p = (s[0] + (B[0] - s[0]) * u, s[1] + (B[1] - s[1]) * u)
            q = (p[0] - w * 0.10 * (1 - u * 0.5), p[1] + (h - p[1]) * r.uniform(0.45, 0.8))
            stroke(m, p, q, ep * 0.5, k + int(x), 6)
        if hh > h * 0.7:
            stroke(m, (s[0] - w * 0.07, s[1] + hh * 0.17), (s[0] + w * 0.02, s[1] + hh * 0.12), ep * 0.5, 3, 5)
            stroke(m, (s[0] + w * 0.02, s[1] + hh * 0.12), (s[0] + w * 0.08, s[1] + hh * 0.2), ep * 0.5, 4, 5)  # snow
        x += w * r.uniform(0.45, 0.8)
    return m


def lozenge(o, x, y, r, colour=RED):
    return ornaments.lozenge(o, x, y, r, colour)


def ornate_rule(o, cx, y, l, t, colour=RED):
    """centred red rule, diamond in the middle; it stretches out from the centre"""
    return ornaments.ornate_rule(o, cx, y, l, t, colour)


word = captions.writer("lum", 0.02, INK, 0.045)  # word(o, s, x, y, T, name, t, remaining, inter, coul, step, centre)


def drop_cap(o, s, x, y, T, t, remaining, name="lum", k=1.55):
    """first letter large and in red"""
    return captions.drop_cap(word, o, s, x, y, T, t, remaining, name, k, RED)


def lay(o, n, h, x, y, mirror=False):
    """cutout animal: x = centre, y = ground (pixels); sepia shadow"""
    return page_sheet.place_cutout(o, n, h, x, y, mirror, (40, 62, 86), 0.55)


# the parchment as the shared page views see it: drop cap in red, centred red rule with diamonds, italic and Baskerville lines
PARCHMENT_PAGE = page_sheet.Look(
    page=lambda W, H, g: page(W, H, g),
    title=lambda *a: drop_cap(*a),
    word=lambda *a, **k: word(*a, **k),
    rule=lambda o, x, y, l, t: ornate_rule(o, x, y, l, t),
    cutout=lambda *a: lay(*a),
    indent=0.004,
    sub_font="ital",
    sub_spacing=0.03,
    sub_delay=0.02,
    rule_dx=0.10,
    rule_len=0.19,
    line_font="bask",
    line_T=0.042,
    line_spacing=0.03,
    line_delay=0.014,
    line_step=0.058,
    line_wait=0.25,
    split="|",
)


def _vig(W, H):
    return vignette.multiplier_u8(W, H, 0.34, 1.3)


epic = looks.cinema  # the grade of this look: contrast, cool shadows, warm highlights, darkened edges


def sheet(o, p, x0, y0, e, g, ep, gc):
    """a plate of the bestiary: the photo p appears at (x0, y0) like spreading ink (e: 0 -> 1, seed g), then gets its pen-drawn frame (ep thick, seed gc)"""
    bh, bw = p.shape[:2]
    if e < 1:
        m, li = ink_mask(bw, bh, e, g)
        paste(o, p, m, x0, y0)
        r = o[y0 : y0 + bh, x0 : x0 + bw]
        apply_ink(r, li, INK, 0.55)
    else:
        o[y0 : y0 + bh, x0 : x0 + bw] = p
    if e > 0.5:
        frame(o, x0, y0, x0 + bw, y0 + bh, ep, gc)
    return o


class FullFrame(full_frame.BannerFrame):
    """full-frame photo, slow push in; bandeau = (gros, fin), i.e. (big, small) text on a parchment ribbon"""

    z = (1.0, 1.08)

    def finish(s, a):
        return epic(a)

    def banner(s, o, t, d, W, H):
        """the ribbon of parchment with torn ends that slides in from the left, the two texts and a diamond between them"""
        e = ease_out((t - 0.4) / 0.8, 4) * min(1.0, max(0.0, (d - t) / 0.3))
        re = d - t
        if e > 0:
            g, f = s.banner_text
            T = 0.060
            lg = (text_width(g, "lum", T, 0.02) + 0.05 + text_width(f, "ital", 0.046, 0.03)) * H / W
            bw = int((lg + 0.075) * W)
            bh = int(0.118 * H)
            x0 = int(0.045 * W - (1 - e) * bw * 1.2)
            y0 = int(H * 0.835)
            if x0 + bw > 0:
                p = parchment_texture(W, H, 2)[H // 3 : H // 3 + bh, W // 4 : W // 4 + bw].copy()
                m = np.full((bh, bw), 255, np.uint8)
                r = np.random.default_rng(5)
                k = max(2, bh // 9)
                for xx in range(0, bw, k):
                    m[: int(r.uniform(0, k * 0.8)), xx : xx + k] = 0
                    m[bh - int(r.uniform(0, k * 0.8)) :, xx : xx + k] = 0
                m = cv2.GaussianBlur(m, (0, 0), max(1.0, bh / 60))
                m = cv2.convertScaleAbs(m, alpha=1.6, beta=-90)
                sh = cv2.GaussianBlur(cv2.copyMakeBorder(m, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=0), (0, 0), bh / 9)
                paste(o, np.zeros((bh + 60, bw + 60, 3), np.uint8), cv2.convertScaleAbs(sh, alpha=0.5), x0 - 30 + bh // 14, y0 - 30 + bh // 10)
                paste(o, p, m, x0, y0)
                xs = x0 / W + 0.034
                yb = (y0 + bh * 0.70) / H
                o = word(o, g, xs, yb, T, "lum", t - 0.8, re - 0.1, step=0.03)
                l1 = text_width(g, "lum", T, 0.02) * H / W
                lozenge(o, int((xs + l1 + 0.020) * W), int(y0 + bh * 0.56), int(0.007 * H))
                o = word(o, f, xs + l1 + 0.040, yb - 0.004, 0.046, "ital", t - 1.0, re - 0.1, spacing=0.03, step=0.016)
        return o


class Plates(page_sheet.PlateRow):
    """2 or 3 photos as pen-framed plates on the parchment; they appear like spreading ink"""

    def page(s, W, H, g):
        return page(W, H, g)

    def finish(s, p):
        return epic(p)

    def lay(s, o, p, x0, y0, e, i, H):
        return sheet(o, p, x0, y0, e, 20 + i, max(1.5, 0.0030 * H), i)

    def legend(s, o, t, d):
        o = word(o, s.leg, 0.5, 0.895, 0.060, "ital", t - 1.0, d - t - 0.1, spacing=0.03, step=0.02, centre=True)
        ornate_rule(o, 0.5, 0.945, 0.16, t - 1.2)
        return o


class Card(page_sheet.PhotoPage):
    """bestiary: large framed plate on one side, name with a drop cap on the other"""

    look = PARCHMENT_PAGE
    rows = page_sheet.Rows(title_y=0.455, title_t=0.5, sub_y=0.556, sub_T=0.062, sub_t=0.8, rule_y=0.612, rule_t=1.0, line_y=0.690, line_t=1.2)
    text_x = (0.052, 0.625)

    def __init__(s, n, title, subtitle="", line="", side="d", g=2, anchor=None, T=0.125):
        s.n, s.title, s.subtitle, s.line, s.side, s.g, s.anchor, s.T = n, title, subtitle, line, side, g, anchor, T

    def plate(s, o, t, u, W, H):
        """the photo appears like spreading ink, then gets its pen-drawn frame"""
        bw, bh = int(0.535 * W), int(0.80 * H)
        y0 = int(0.10 * H)
        x0 = int(0.415 * W) if s.side == "d" else int(0.05 * W)
        cx, cy = s.anchor or center(s.n)
        p = epic(view(photo(s.n, int(W * 1.2)), bw, bh, cx, cy, 1.02 + 0.05 * u))
        return sheet(o, p, x0, y0, max(0, t / 1.1), 31, max(1.5, 0.0032 * H), 3)


class Title(page_sheet.TitlePage):
    """title page: framed parchment, big title, red rule, small line, frieze of mountains; an optional cutout animal slides in"""

    look = PARCHMENT_PAGE
    entry, slide, ground = (1.6, 1.8), (1.14, 0.31), 0.918

    def __init__(s, big, small, animal=None, h=0.215, g=1, on_top=""):
        s.big, s.small, s.animal, s.h, s.g, s.on_top = big, small, animal, h, g, on_top

    def heading(s, o, t, re, W, H):
        frame(o, 0.035 * W, 0.055 * H, 0.965 * W, 0.945 * H, 0.0034 * H, 9)
        if s.on_top:
            o = word(o, s.on_top, 0.5, 0.215, 0.050, "ital", t - 0.2, re - 0.15, spacing=0.10, step=0.02, centre=True)
        o = word(o, s.big, 0.5, 0.435, 0.245, "lum", t - 0.5, re - 0.15, spacing=0.03, step=0.09, centre=True)
        ornate_rule(o, 0.5, 0.578, 0.46, t - 1.3)
        o = word(o, s.small, 0.5, 0.655, 0.054, "ital", t - 1.6, re - 0.15, spacing=0.06, step=0.02, centre=True)
        hm = int(0.17 * H)
        m = mountains(W, hm)
        e = smooth((t - 1.2) / 2.6)
        k = int(0.05 * W + e * 0.90 * W)
        mm = m.copy()
        mm[:, k:] = 0
        mm[:, : int(0.05 * W)] = 0
        mm[:, int(0.95 * W) :] = 0
        r = o[int(0.925 * H) - hm : int(0.925 * H)]
        apply_ink(r, mm, INK, 0.85 * min(1, re / 0.3))
        return o


class ChapterCard:
    """chapter page: "Chapter III", title, rule"""

    def __init__(s, num, title, subtitle="", g=3):
        s.num, s.title, s.subtitle, s.g = num, title, subtitle, g

    def image(s, t, d, W, H, under=None):
        o = page(W, H, s.g)
        re = d - t
        frame(o, 0.035 * W, 0.055 * H, 0.965 * W, 0.945 * H, 0.0034 * H, 12)
        o = word(o, s.num, 0.5, 0.330, 0.058, "ital", t - 0.2, re - 0.1, spacing=0.12, step=0.02, centre=True)
        o = word(o, s.title, 0.5, 0.520, 0.150, "lum", t - 0.5, re - 0.1, spacing=0.02, step=0.05, centre=True)
        ornate_rule(o, 0.5, 0.628, 0.34, t - 1.1)
        if s.subtitle:
            o = word(o, s.subtitle, 0.5, 0.712, 0.052, "ital", t - 1.4, re - 0.1, spacing=0.04, step=0.018, centre=True)
        return o


class Pose(page_sheet.CutoutPage):
    """bestiary: the cutout animal enters the parchment, inside a pen-drawn circle"""

    look = PARCHMENT_PAGE
    rows = page_sheet.Rows(title_y=0.420, title_t=0.5, sub_y=0.512, sub_T=0.058, sub_t=0.8, rule_y=0.568, rule_t=1.0, line_y=0.645, line_t=1.2)
    T = 0.092
    text_x = (0.055, 0.60)
    entry, stand, drift, ground = 1.4, 0.20, 0.02, 0.76

    def __init__(s, n, title, subtitle="", line="", h=0.46, side="d", g=4, mirror=False):
        s.n, s.title, s.subtitle, s.line, s.h, s.side, s.g, s.mirror = n, title, subtitle, line, h, side, g, mirror

    def ornament(s, o, t, sg, W, H):
        """the pen-drawn circle, graduated like a compass, that closes behind the animal"""
        cx, cy = int((0.5 + sg * 0.20) * W), int(0.50 * H)
        a = smooth((t - 0.2) / 1.6) * 360
        m = np.zeros((H, W), np.uint8)
        for rr, ep in ((0.335, 0.0034), (0.352, 0.0014)):
            cv2.ellipse(m, (cx, cy), (int(rr * H), int(rr * H)), -90, 0, a, 255, max(1, int(ep * H)), cv2.LINE_AA)
        for k in range(int(a // 10)):
            an = math.radians(k * 10 - 90)
            r0, r1 = 0.352 * H, (0.368 if k % 9 else 0.388) * H
            cv2.line(
                m,
                (int(cx + r0 * math.cos(an)), int(cy + r0 * math.sin(an))),
                (int(cx + r1 * math.cos(an)), int(cy + r1 * math.sin(an))),
                255,
                max(1, int(0.0014 * H)),
                cv2.LINE_AA,
            )
        return apply_ink(o, m, INK, 0.8)


# ---------- transitions
from atelier.wipes import page_moves, through


def ink(A, B, e):
    """the new image spreads like an ink stain"""
    return page_moves.ink_stain(A, B, e, lambda o, edge: apply_ink(o, edge, INK, 0.6))


def leaflet(A, B, e):
    """crossfade through the parchment"""
    return through.through_image(A, B, e, parchment_texture(A.shape[1], A.shape[0], 1))


engine.EXTRA.update(ink=ink, leaflet=leaflet)
