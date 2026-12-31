"""styles/banquise.py: light, graphic style (snow page, midnight-blue ink, slanted shards, cutout animals). Rejected for the Spitsbergen film, kept as an example of a "white paper" style.
Views: Plein (full-frame photo, slow move towards the subject, optional title on a bevelled snow band), Eclats (2 to 4 photos as slanted shards on the snow page), Fiche (large photo in a slanted panel, text on the snow), Titre (title page: big word, rule, small line, optional cutout animal sliding in), Pose (cutout animal entering the white page, with its name).
Transitions: fente (the ice cracks open along a slant), blanc (fade through snow white)."""

import cv2, numpy as np, functools, math
from atelier.core import engine
from atelier.core.engine import lisse, sort, ecrire, largeur, D
from atelier.core.photos import *
from atelier.core.photos import _bruit
from atelier.views import full_frame, page_sheet

# names from before the translation, for montages that star-import this module
moteur = engine

NEIGE = (248, 246, 243)
ENCRE = (52, 38, 22)
GLACE = (200, 170, 88)  # BGR
NEIGE = (248, 246, 243)
ENCRE = (52, 38, 22)
GLACE = (200, 170, 88)  # BGR
NEIGE = (248, 246, 243)
ENCRE = (52, 38, 22)
GLACE = (200, 170, 88)  # BGR


@functools.lru_cache(6)
def relief(W, H, g=3, pas=14, force=20):
    r = np.random.default_rng(g)
    z = cv2.resize(r.random((9, 16)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    z = cv2.GaussianBlur(z, (0, 0), W / 48)
    q = (z * pas * 3) % 1
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8
    pente = np.sqrt(gx * gx + gy * gy) * pas * 3 + 1e-6
    l = np.clip(1.4 - np.abs(q - 0.5 + 0.5 * (q < 0.5) - 0.5 * (q >= 0.5) + 0.0) * 0, 0, 0)  # (reserved)
    dist = np.minimum(q, 1 - q) / pente
    l = np.clip(1.3 - dist / (W / 2400), 0, 1)  # line of constant thickness
    a = np.full((H, W, 3), NEIGE, np.float32) - l[..., None] * force * np.array([0.8, 1.0, 1.5], np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)


def page(W, H, g=3):
    return relief(W, H, g).copy()


def filet(o, x, y, l, t, ep=0.0045, coul=GLACE):
    H, W = o.shape[:2]
    e = sort(t / 0.7, 3)
    if e > 0:
        cv2.rectangle(o, (int(x * W), int(y * H)), (int((x + l * e) * W), int(y * H + max(2, ep * H))), coul, -1)
    return o


def mot(o, s, x, y, T, nom="gros", t=9.0, reste=9.0, inter=0.04, coul=ENCRE, pas=0.03):
    return ecrire(o, s, x, y, T, nom, coul=coul, t=t, sortie=reste, inter=inter, centre=False, pas=pas)


class Plein(full_frame.SoftCentreFrame):
    """full-frame photo, slow move towards the subject; bandeau = (gros, fin), i.e. (big, small) text on a bevelled band of snow"""

    def __init__(s, n, z=(1.0, 1.07), bandeau=None, ancre=None, pan=None):
        s.n, s.z, s.bandeau, s.ancre, s.pan = n, z, bandeau, ancre, pan

    def image(s, t, d, W, H, dessous=None):
        o = s.frame(t, d, W, H)
        if s.bandeau:
            e = sort((t - 0.35) / 0.7, 4)
            re = d - t
            if e > 0:
                e *= min(1.0, max(0.0, re / 0.3))
                hb = 0.150 * H
                y = H - hb * e
                bi = 0.042 * H
                m = masque(W, H, [(0, y), (W, y - bi), (W, H), (0, H)])
                o = coller(o, relief(W, H, 5), cv2.convertScaleAbs(m, alpha=0.94), 0, 0)
                g, f = s.bandeau
                T = 0.068
                x = 0.058
                yb = 1 - hb / H * 0.30
                o = mot(o, g, x, yb, T, "gros", t - 0.6, re - 0.1)
                lg = largeur(g, "gros", T, 0.04) * H / W
                o = filet(o, x + lg + 0.014, yb - 0.020, 0.03, t - 0.8)
                o = mot(o, f, x + lg + 0.058, yb - 0.004, 0.044, "fin", t - 0.85, re - 0.1, inter=0.16, pas=0.014)
        return o


class Eclats:
    """2 to 4 photos as slanted shards on the snow page; they drop into place one after the other"""

    def __init__(s, ns, g=8, ancres=None):
        s.ns, s.g, s.anc = ns, g, ancres or {}

    def image(s, t, d, W, H, dessous=None):
        o = page(W, H, s.g)
        n = len(s.ns)
        mx, my, gp, sl = 0.036 * W, 0.066 * H, 0.011 * W, 0.066 * W
        u = min(1.0, t / max(d, 0.1))
        bh = int(H - 2 * my)
        X = [mx + i * (W - 2 * mx) / n for i in range(n + 1)]
        for i, nm in enumerate(s.ns):
            lt, lb = (mx, mx) if i == 0 else (X[i] + sl / 2 + gp / 2, X[i] - sl / 2 + gp / 2)
            rt, rb = (W - mx, W - mx) if i == n - 1 else (X[i + 1] + sl / 2 - gp / 2, X[i + 1] - sl / 2 - gp / 2)
            x0, x1 = int(min(lt, lb)), int(max(rt, rb))
            bw = x1 - x0
            e = sort((t - 0.13 * i) / 0.65, 4)
            if e <= 0:
                continue
            cx, cy = s.anc.get(nm) or centre(nm)
            p = vue(photo(nm, int(max(bw, bh) * 1.7)), bw, bh, cx, cy, 1.03 + 0.05 * u)
            m = masque(bw, bh, [(lt - x0, 0), (rt - x0, 0), (rb - x0, bh), (lb - x0, bh)])
            dy = int((1 - e) * H * (1 if i % 2 else -1))
            o = coller(o, p, m, x0, int(my) + dy)
        return o


def poser(o, n, h, x, y, miroir=False):
    """cutout animal: x = centre, y = ground (pixels)"""
    return page_sheet.place_cutout(o, n, h, x, y, miroir, (150, 135, 118), 0.5)


# the snow page as the shared page views see it: big midnight-blue word, thin ice-blue rule, small spaced capitals
NEIGE_PAGE = page_sheet.Look(
    page=lambda W, H, g: page(W, H, g),
    title=lambda o, s, x, y, T, t, reste: mot(o, s, x, y, T, "gros", t, reste),
    word=lambda *a, **k: mot(*a, **k),
    rule=lambda o, x, y, l, t: filet(o, x, y, l, t),
    cutout=lambda *a: poser(*a),
    indent=0.003,
    sub_font="fin",
    sub_inter=0.20,
    sub_pas=0.016,
    rule_dx=0.003,
    rule_len=0.16,
    line_font="demi",
    line_T=0.033,
    line_inter=0.14,
    line_pas=0.012,
)


class Fiche(page_sheet.PhotoPage):
    """large photo in a slanted panel, text on the snow: title, subtitle, line"""

    look = NEIGE_PAGE
    rows = page_sheet.Rows(title_y=0.440, title_t=0.45, sub_y=0.548, sub_T=0.060, sub_t=0.7, rule_y=0.590, rule_t=0.8, line_y=0.655, line_t=1.0)
    text_x = (0.058, 0.655)

    def __init__(s, n, titre, sous="", ligne="", cote="d", g=5, ancre=None, T=0.150):
        s.n, s.titre, s.sous, s.ligne, s.cote, s.g, s.ancre, s.T = n, titre, sous, ligne, cote, g, ancre, T

    def plate(s, o, t, u, W, H):
        """the photo in its slanted panel, sliding in from its side"""
        xt, xb = 0.392 * W, 0.468 * W
        pw = int(W - xt)
        cx, cy = s.ancre or centre(s.n)
        p = vue(photo(s.n, int(W * 1.3)), pw, H, cx, cy, 1.02 + 0.05 * u)
        dx = int((1 - sort(t / 0.75, 4)) * W * 0.62)
        if s.cote == "d":
            return coller(o, p, masque(pw, H, [(0, 0), (pw, 0), (pw, H), (xb - xt, H)]), int(xt) + dx, 0)
        return coller(o, p, masque(pw, H, [(0, 0), (pw, 0), (pw - (xb - xt), H), (0, H)]), -dx, 0)


class Titre(page_sheet.TitlePage):
    """title page: big word, rule of its width, small line; an optional cutout animal slides in"""

    look = NEIGE_PAGE
    entry, slide, ground = (0.8, 1.6), (1.12, 0.33), 0.89

    def __init__(s, gros, fin, animal=None, h=0.31, g=3):
        s.gros, s.fin, s.animal, s.h, s.g = gros, fin, animal, h, g

    def heading(s, o, t, re, W, H):
        T = 0.231
        x = 0.078
        o = mot(o, s.gros, x, 0.444, T, "gros", t - 0.3, re - 0.15, inter=0.07, pas=0.07)
        lg = largeur(s.gros, "gros", T, 0.07) * H / W
        o = filet(o, x + 0.003, 0.546, lg - 0.003, t - 0.9)
        return mot(o, s.fin, x + 0.003, 0.612, 0.043, "demi", t - 1.2, re - 0.15, inter=0.16, pas=0.02)


class Pose(page_sheet.CutoutPage):
    """cutout animal that enters the white page, with its name"""

    look = NEIGE_PAGE
    rows = page_sheet.Rows(title_y=0.400, title_t=0.4, sub_y=0.508, sub_T=0.060, sub_t=0.65, rule_y=0.550, rule_t=0.8, line_y=0.615, line_t=1.0)
    T = 0.150
    text_x = (0.058, 0.60)
    entry, stand, drift, ground = 1.3, 0.19, 0.025, 0.86

    def __init__(s, n, titre, sous="", ligne="", h=0.50, cote="d", g=4, miroir=False):
        s.n, s.titre, s.sous, s.ligne, s.h, s.cote, s.g, s.miroir = n, titre, sous, ligne, h, cote, g, miroir


def fente(A, B, e):
    """the ice cracks: the image opens in two along a slant"""
    H, W = A.shape[:2]
    x = lisse(e) ** 1.2
    dx = int(x * W * 0.62)
    sl = 0.07 * W
    m = masque(W, H, [(0, 0), (W / 2 + sl, 0), (W / 2 - sl, H), (0, H)])
    o = cv2.addWeighted(B, 1, np.full_like(B, 255), 0, 0) if e > 0.12 else cv2.addWeighted(B, e / 0.12, np.full_like(B, 255), 1 - e / 0.12, 0)
    for mm, s in ((m, -1), (255 - m, 1)):
        M = np.float32([[1, 0, s * dx], [0, 1, -s * dx * 0.12]])
        a = cv2.warpAffine(A, M, (W, H))
        k = cv2.warpAffine(mm, M, (W, H))
        o = coller(o, a, k, 0, 0)
    return o


def blanc(A, B, e):
    N = np.full_like(A, NEIGE)
    return cv2.addWeighted(A, 1 - lisse(e * 2), N, lisse(e * 2), 0) if e < 0.5 else cv2.addWeighted(N, 1 - lisse(e * 2 - 1), B, lisse(e * 2 - 1), 0)


engine.EXTRA.update(fente=fente, blanc=blanc)
