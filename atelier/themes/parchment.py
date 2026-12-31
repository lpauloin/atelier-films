"""grimoire.py: "epic travel tale" style (parchment, sepia and red ink, old lettering, framed plates).
Each view: image(t, d, W, H, dessous=None) -> BGR image.
Views: Plein (full-frame photo, slow push in, optional title on a parchment ribbon), Planches (2 or 3 photos as pen-framed plates on the parchment), Fiche (bestiary: large framed plate on one side, name with a drop cap on the other), Titre (title page: framed parchment, big title, red rule, pen-drawn mountain frieze, optional cutout animal), Chapitre_ (chapter page: "Chapitre III", title, rule), Pose (bestiary: the cutout animal enters the parchment inside a pen-drawn circle).
Transitions: encre (the new image spreads like an ink stain), feuillet (crossfade through the parchment)."""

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

ENCRE = (30, 38, 54)
ROUGE = (34, 40, 150)
PAPIER = (176, 208, 228)  # BGR


def parchemin(W, H, g=1):
    """old paper in the colour of this look: large stains, fine fibres, browned edges (kept in memory: copy it before drawing)"""
    return paper.aged(W, H, g, PAPIER)


def page(W, H, g=1):
    return parchemin(W, H, g).copy()


def encrer(o, m, coul=ENCRE, force=0.92):
    """lays down ink (m = mask 0-255): the ink darkens the paper"""
    return ornaments.ink(o, m, coul, force)


trait = ornaments.pen_stroke  # trait(m, p, q, ep, g, n): pen stroke, slightly shaky


def cadre(o, x0, y0, x1, y1, ep, g=0, coins=True, coul=ENCRE):
    """double pen-drawn rule, diamonds at the corners"""
    return ornaments.pen_frame(o, x0, y0, x1, y1, ep, coul, g, coins)


@functools.lru_cache(4)
def montagnes(W, h, g=7):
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
        trait(m, A, s, ep, int(x))
        trait(m, s, B, ep, int(x) + 1)
        for k in range(int(4 + hh / h * 7)):  # hatching of the slope in shadow
            u = (k + 1) / (4 + hh / h * 7 + 1)
            p = (s[0] + (B[0] - s[0]) * u, s[1] + (B[1] - s[1]) * u)
            q = (p[0] - w * 0.10 * (1 - u * 0.5), p[1] + (h - p[1]) * r.uniform(0.45, 0.8))
            trait(m, p, q, ep * 0.5, k + int(x), 6)
        if hh > h * 0.7:
            trait(m, (s[0] - w * 0.07, s[1] + hh * 0.17), (s[0] + w * 0.02, s[1] + hh * 0.12), ep * 0.5, 3, 5)
            trait(m, (s[0] + w * 0.02, s[1] + hh * 0.12), (s[0] + w * 0.08, s[1] + hh * 0.2), ep * 0.5, 4, 5)  # snow
        x += w * r.uniform(0.45, 0.8)
    return m


def losange(o, x, y, r, coul=ROUGE):
    return ornaments.lozenge(o, x, y, r, coul)


def filet_orne(o, cx, y, l, t, coul=ROUGE):
    """centred red rule, diamond in the middle; it stretches out from the centre"""
    return ornaments.ornate_rule(o, cx, y, l, t, coul)


mot = captions.writer("lum", 0.02, ENCRE, 0.045)  # mot(o, s, x, y, T, nom, t, reste, inter, coul, pas, centre)


def lettrine(o, s, x, y, T, t, reste, nom="lum", k=1.55):
    """first letter large and in red"""
    return captions.drop_cap(mot, o, s, x, y, T, t, reste, nom, k, ROUGE)


def poser(o, n, h, x, y, miroir=False):
    """cutout animal: x = centre, y = ground (pixels); sepia shadow"""
    return page_sheet.place_cutout(o, n, h, x, y, miroir, (40, 62, 86), 0.55)


# the parchment as the shared page views see it: drop cap in red, centred red rule with diamonds, italic and Baskerville lines
PARCHEMIN_PAGE = page_sheet.Look(
    page=lambda W, H, g: page(W, H, g),
    title=lambda *a: lettrine(*a),
    word=lambda *a, **k: mot(*a, **k),
    rule=lambda o, x, y, l, t: filet_orne(o, x, y, l, t),
    cutout=lambda *a: poser(*a),
    indent=0.004,
    sub_font="ital",
    sub_inter=0.03,
    sub_pas=0.02,
    rule_dx=0.10,
    rule_len=0.19,
    line_font="bask",
    line_T=0.042,
    line_inter=0.03,
    line_pas=0.014,
    line_step=0.058,
    line_wait=0.25,
    split="|",
)


def _vig(W, H):
    return vignette.multiplier_u8(W, H, 0.34, 1.3)


epique = looks.cinema  # the grade of this look: contrast, cool shadows, warm highlights, darkened edges


def planche(o, p, x0, y0, e, g, ep, gc):
    """a plate of the bestiary: the photo p appears at (x0, y0) like spreading ink (e: 0 -> 1, seed g), then gets its pen-drawn frame (ep thick, seed gc)"""
    bh, bw = p.shape[:2]
    if e < 1:
        m, li = ink_mask(bw, bh, e, g)
        paste(o, p, m, x0, y0)
        r = o[y0 : y0 + bh, x0 : x0 + bw]
        encrer(r, li, ENCRE, 0.55)
    else:
        o[y0 : y0 + bh, x0 : x0 + bw] = p
    if e > 0.5:
        cadre(o, x0, y0, x0 + bw, y0 + bh, ep, gc)
    return o


class Plein(full_frame.BannerFrame):
    """full-frame photo, slow push in; bandeau = (gros, fin), i.e. (big, small) text on a parchment ribbon"""

    z = (1.0, 1.08)

    def finish(s, a):
        return epique(a)

    def banner(s, o, t, d, W, H):
        """the ribbon of parchment with torn ends that slides in from the left, the two texts and a diamond between them"""
        e = ease_out((t - 0.4) / 0.8, 4) * min(1.0, max(0.0, (d - t) / 0.3))
        re = d - t
        if e > 0:
            g, f = s.bandeau
            T = 0.060
            lg = (text_width(g, "lum", T, 0.02) + 0.05 + text_width(f, "ital", 0.046, 0.03)) * H / W
            bw = int((lg + 0.075) * W)
            bh = int(0.118 * H)
            x0 = int(0.045 * W - (1 - e) * bw * 1.2)
            y0 = int(H * 0.835)
            if x0 + bw > 0:
                p = parchemin(W, H, 2)[H // 3 : H // 3 + bh, W // 4 : W // 4 + bw].copy()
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
                o = mot(o, g, xs, yb, T, "lum", t - 0.8, re - 0.1, pas=0.03)
                l1 = text_width(g, "lum", T, 0.02) * H / W
                losange(o, int((xs + l1 + 0.020) * W), int(y0 + bh * 0.56), int(0.007 * H))
                o = mot(o, f, xs + l1 + 0.040, yb - 0.004, 0.046, "ital", t - 1.0, re - 0.1, inter=0.03, pas=0.016)
        return o


class Planches(page_sheet.PlateRow):
    """2 or 3 photos as pen-framed plates on the parchment; they appear like spreading ink"""

    def page(s, W, H, g):
        return page(W, H, g)

    def finish(s, p):
        return epique(p)

    def lay(s, o, p, x0, y0, e, i, H):
        return planche(o, p, x0, y0, e, 20 + i, max(1.5, 0.0030 * H), i)

    def legend(s, o, t, d):
        o = mot(o, s.leg, 0.5, 0.895, 0.060, "ital", t - 1.0, d - t - 0.1, inter=0.03, pas=0.02, centre=True)
        filet_orne(o, 0.5, 0.945, 0.16, t - 1.2)
        return o


class Fiche(page_sheet.PhotoPage):
    """bestiary: large framed plate on one side, name with a drop cap on the other"""

    look = PARCHEMIN_PAGE
    rows = page_sheet.Rows(title_y=0.455, title_t=0.5, sub_y=0.556, sub_T=0.062, sub_t=0.8, rule_y=0.612, rule_t=1.0, line_y=0.690, line_t=1.2)
    text_x = (0.052, 0.625)

    def __init__(s, n, titre, sous="", ligne="", cote="d", g=2, ancre=None, T=0.125):
        s.n, s.titre, s.sous, s.ligne, s.cote, s.g, s.ancre, s.T = n, titre, sous, ligne, cote, g, ancre, T

    def plate(s, o, t, u, W, H):
        """the photo appears like spreading ink, then gets its pen-drawn frame"""
        bw, bh = int(0.535 * W), int(0.80 * H)
        y0 = int(0.10 * H)
        x0 = int(0.415 * W) if s.cote == "d" else int(0.05 * W)
        cx, cy = s.ancre or center(s.n)
        p = epique(view(photo(s.n, int(W * 1.2)), bw, bh, cx, cy, 1.02 + 0.05 * u))
        return planche(o, p, x0, y0, max(0, t / 1.1), 31, max(1.5, 0.0032 * H), 3)


class Titre(page_sheet.TitlePage):
    """title page: framed parchment, big title, red rule, small line, frieze of mountains; an optional cutout animal slides in"""

    look = PARCHEMIN_PAGE
    entry, slide, ground = (1.6, 1.8), (1.14, 0.31), 0.918

    def __init__(s, gros, fin, animal=None, h=0.215, g=1, sur=""):
        s.gros, s.fin, s.animal, s.h, s.g, s.sur = gros, fin, animal, h, g, sur

    def heading(s, o, t, re, W, H):
        cadre(o, 0.035 * W, 0.055 * H, 0.965 * W, 0.945 * H, 0.0034 * H, 9)
        if s.sur:
            o = mot(o, s.sur, 0.5, 0.215, 0.050, "ital", t - 0.2, re - 0.15, inter=0.10, pas=0.02, centre=True)
        o = mot(o, s.gros, 0.5, 0.435, 0.245, "lum", t - 0.5, re - 0.15, inter=0.03, pas=0.09, centre=True)
        filet_orne(o, 0.5, 0.578, 0.46, t - 1.3)
        o = mot(o, s.fin, 0.5, 0.655, 0.054, "ital", t - 1.6, re - 0.15, inter=0.06, pas=0.02, centre=True)
        hm = int(0.17 * H)
        m = montagnes(W, hm)
        e = smooth((t - 1.2) / 2.6)
        k = int(0.05 * W + e * 0.90 * W)
        mm = m.copy()
        mm[:, k:] = 0
        mm[:, : int(0.05 * W)] = 0
        mm[:, int(0.95 * W) :] = 0
        r = o[int(0.925 * H) - hm : int(0.925 * H)]
        encrer(r, mm, ENCRE, 0.85 * min(1, re / 0.3))
        return o


class Chapitre_:
    """chapter page: "Chapitre III", title, rule"""

    def __init__(s, num, titre, sous="", g=3):
        s.num, s.titre, s.sous, s.g = num, titre, sous, g

    def image(s, t, d, W, H, dessous=None):
        o = page(W, H, s.g)
        re = d - t
        cadre(o, 0.035 * W, 0.055 * H, 0.965 * W, 0.945 * H, 0.0034 * H, 12)
        o = mot(o, s.num, 0.5, 0.330, 0.058, "ital", t - 0.2, re - 0.1, inter=0.12, pas=0.02, centre=True)
        o = mot(o, s.titre, 0.5, 0.520, 0.150, "lum", t - 0.5, re - 0.1, inter=0.02, pas=0.05, centre=True)
        filet_orne(o, 0.5, 0.628, 0.34, t - 1.1)
        if s.sous:
            o = mot(o, s.sous, 0.5, 0.712, 0.052, "ital", t - 1.4, re - 0.1, inter=0.04, pas=0.018, centre=True)
        return o


class Pose(page_sheet.CutoutPage):
    """bestiary: the cutout animal enters the parchment, inside a pen-drawn circle"""

    look = PARCHEMIN_PAGE
    rows = page_sheet.Rows(title_y=0.420, title_t=0.5, sub_y=0.512, sub_T=0.058, sub_t=0.8, rule_y=0.568, rule_t=1.0, line_y=0.645, line_t=1.2)
    T = 0.092
    text_x = (0.055, 0.60)
    entry, stand, drift, ground = 1.4, 0.20, 0.02, 0.76

    def __init__(s, n, titre, sous="", ligne="", h=0.46, cote="d", g=4, miroir=False):
        s.n, s.titre, s.sous, s.ligne, s.h, s.cote, s.g, s.miroir = n, titre, sous, ligne, h, cote, g, miroir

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
        return encrer(o, m, ENCRE, 0.8)


# ---------- transitions
from atelier.wipes import page_moves, through


def encre(A, B, e):
    """the new image spreads like an ink stain"""
    return page_moves.ink_stain(A, B, e, lambda o, edge: encrer(o, edge, ENCRE, 0.6))


def feuillet(A, B, e):
    """crossfade through the parchment"""
    return through.through_image(A, B, e, parchemin(A.shape[1], A.shape[0], 1))


engine.EXTRA.update(encre=encre, feuillet=feuillet)
