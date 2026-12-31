"""grimoire.py: "epic travel tale" style (parchment, sepia and red ink, old lettering, framed plates).
Each view: image(t, d, W, H, dessous=None) -> BGR image.
Views: Plein (full-frame photo, slow push in, optional title on a parchment ribbon), Planches (2 or 3 photos as pen-framed plates on the parchment), Fiche (bestiary: large framed plate on one side, name with a drop cap on the other), Titre (title page: framed parchment, big title, red rule, pen-drawn mountain frieze, optional cutout animal), Chapitre_ (chapter page: "Chapitre III", title, rule), Pose (bestiary: the cutout animal enters the parchment inside a pen-drawn circle).
Transitions: encre (the new image spreads like an ink stain), feuillet (crossfade through the parchment)."""

import cv2, numpy as np, functools, math
from atelier.core import engine
from atelier.core.engine import lisse, sort, ecrire, largeur, D
from atelier.core.photos import photo, vue, sujet, centre, coller, masque, detoure, _bruit, tache, _tache
from atelier.views import full_frame, page_sheet

# names from before the translation, for montages that star-import this module
moteur = engine

ENCRE = (30, 38, 54)
ROUGE = (34, 40, 150)
PAPIER = (176, 208, 228)  # BGR


@functools.lru_cache(4)
def parchemin(W, H, g=1):
    """old paper: large stains, fine fibres, browned edges"""
    b = (
        (_bruit(W, H, g, 180) - 0.5) * 0.16
        + (_bruit(W, H, g + 1, 40) - 0.5) * 0.055
        + (_bruit(W, H, g + 2, 6) - 0.5) * 0.05
        + (np.random.default_rng(g + 3).random((H, W)).astype(np.float32) - 0.5) * 0.035
    )
    x = np.linspace(-1, 1, W)[None]
    y = np.linspace(-1, 1, H)[:, None]
    bord = np.clip(np.maximum(np.abs(x), np.abs(y)) + (_bruit(W, H, g + 4, 90) - 0.5) * 0.10, 0, 1.2)
    om = np.clip((bord - 0.80) / 0.30, 0, 1) ** 1.6
    a = np.array(PAPIER, np.float32)[None, None] * (1 + b[..., None] * np.array([1.5, 1.1, 0.9], np.float32))
    a *= 1 - om[..., None] * np.array([0.62, 0.50, 0.40], np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)


def page(W, H, g=1):
    return parchemin(W, H, g).copy()


def encrer(o, m, coul=ENCRE, force=0.92):
    """lays down ink (m = mask 0-255): the ink darkens the paper"""
    k = (m.astype(np.float32) * (force / 255))[..., None]
    o[:] = (o * (1 - k) + np.array(coul, np.float32) * k).astype(np.uint8)
    return o


def trait(m, p, q, ep, g=0, n=14):
    """pen stroke, slightly shaky"""
    r = np.random.default_rng(abs(int(g)))
    t = np.linspace(0, 1, n)[:, None]
    pts = np.array(p, np.float32) * (1 - t) + np.array(q, np.float32) * t
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    pts[1:-1] += r.normal(0, min(ep * 0.55, L * 0.004 + 0.3), (n - 2, 2))
    cv2.polylines(m, [np.int32(np.round(pts * 16))], False, 255, max(1, int(round(ep))), cv2.LINE_AA, 4)
    return m


def cadre(o, x0, y0, x1, y1, ep, g=0, coins=True, coul=ENCRE):
    """double pen-drawn rule, diamonds at the corners"""
    H, W = o.shape[:2]
    a0, b0, a1, b1 = max(0, int(x0 - 4 * ep)), max(0, int(y0 - 4 * ep)), min(W, int(x1 + 4 * ep) + 1), min(H, int(y1 + 4 * ep) + 1)
    m = np.zeros((b1 - b0, a1 - a0), np.uint8)
    for d, e in ((0, ep), (ep * 2.6, ep * 0.45)):
        P = [(x0 - d - a0, y0 - d - b0), (x1 + d - a0, y0 - d - b0), (x1 + d - a0, y1 + d - b0), (x0 - d - a0, y1 + d - b0)]
        for i in range(4):
            trait(m, P[i], P[(i + 1) % 4], e, g + i)
    if coins:
        for cx, cy in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            c = ep * 3.2
            cv2.fillPoly(m, [np.int32([(cx - a0, cy - b0 - c), (cx - a0 + c, cy - b0), (cx - a0, cy - b0 + c), (cx - a0 - c, cy - b0)])], 255, cv2.LINE_AA)
    r = o[b0:b1, a0:a1]
    encrer(r, m, coul)
    return o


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
    cv2.fillPoly(o, [np.int32([(x, y - r), (x + r, y), (x, y + r), (x - r, y)])], coul, cv2.LINE_AA)
    return o


def filet_orne(o, cx, y, l, t, coul=ROUGE):
    """centred red rule, diamond in the middle; it stretches out from the centre"""
    H, W = o.shape[:2]
    e = sort(t / 0.8, 3)
    if e <= 0:
        return o
    X, Y, L = cx * W, y * H, l * W * e / 2
    ep = max(2, int(0.003 * H))
    cv2.line(o, (int(X - L), int(Y)), (int(X + L), int(Y)), coul, ep, cv2.LINE_AA)
    losange(o, int(X), int(Y), int(0.011 * H), coul)
    for s in (-1, 1):
        losange(o, int(X + s * L), int(Y), int(0.005 * H), coul)
    return o


def mot(o, s, x, y, T, nom="lum", t=9.0, reste=9.0, inter=0.02, coul=ENCRE, pas=0.045, centre=False):
    return ecrire(o, s, x, y, T, nom, coul=coul, t=t, sortie=reste, inter=inter, centre=centre, pas=pas)


def lettrine(o, s, x, y, T, t, reste, nom="lum", k=1.55):
    """first letter large and in red"""
    o = mot(o, s[0], x, y, T * k, nom, t, reste, coul=ROUGE)
    l = largeur(s[0], nom, T * k) * o.shape[0] / o.shape[1]
    return mot(o, s[1:], x + l + 0.004, y, T, nom, t - 0.12, reste)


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


@functools.lru_cache(4)
def _vig(W, H):
    x = np.linspace(-1, 1, W)[None]
    y = np.linspace(-1, 1, H)[:, None]
    g = 1 - 0.34 * np.clip((x * x + y * y) / 2, 0, 1) ** 1.3
    return cv2.merge([(g * 255).astype(np.uint8)] * 3)


def epique(o):
    """cinema look: contrast, cool shadows, warm highlights, darkened edges"""
    f = o.astype(np.float32) / 255
    l = f.mean(2, keepdims=True)
    f = f + (l - 0.5) * (f - f * f) * 0.0
    f = (f - 0.5) * 1.10 + 0.5
    f += (l - 0.5) * np.array([-0.030, 0.0, 0.034], np.float32)
    return cv2.multiply((np.clip(f, 0, 1) * 255).astype(np.uint8), _vig(o.shape[1], o.shape[0]), scale=1 / 255)


class Plein(full_frame.SoftCentreFrame):
    """full-frame photo, slow push in; bandeau = (gros, fin), i.e. (big, small) text on a parchment ribbon"""

    def __init__(s, n, z=(1.0, 1.08), bandeau=None, ancre=None, pan=None):
        s.n, s.z, s.bandeau, s.ancre, s.pan = n, z, bandeau, ancre, pan

    def image(s, t, d, W, H, dessous=None):
        o = epique(s.frame(t, d, W, H))
        if s.bandeau:
            e = sort((t - 0.4) / 0.8, 4) * min(1.0, max(0.0, (d - t) / 0.3))
            re = d - t
            if e > 0:
                g, f = s.bandeau
                T = 0.060
                lg = (largeur(g, "lum", T, 0.02) + 0.05 + largeur(f, "ital", 0.046, 0.03)) * H / W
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
                    coller(o, np.zeros((bh + 60, bw + 60, 3), np.uint8), cv2.convertScaleAbs(sh, alpha=0.5), x0 - 30 + bh // 14, y0 - 30 + bh // 10)
                    coller(o, p, m, x0, y0)
                    xs = x0 / W + 0.034
                    yb = (y0 + bh * 0.70) / H
                    o = mot(o, g, xs, yb, T, "lum", t - 0.8, re - 0.1, pas=0.03)
                    l1 = largeur(g, "lum", T, 0.02) * H / W
                    losange(o, int((xs + l1 + 0.020) * W), int(y0 + bh * 0.56), int(0.007 * H))
                    o = mot(o, f, xs + l1 + 0.040, yb - 0.004, 0.046, "ital", t - 1.0, re - 0.1, inter=0.03, pas=0.016)
        return o


class Planches:
    """2 or 3 photos as pen-framed plates on the parchment; they appear like spreading ink"""

    def __init__(s, ns, g=1, ancres=None, legende=None):
        s.ns, s.g, s.anc, s.leg = ns, g, ancres or {}, legende

    def image(s, t, d, W, H, dessous=None):
        o = page(W, H, s.g)
        n = len(s.ns)
        u = min(1.0, t / max(d, 0.1))
        mx, gp = 0.055 * W, 0.034 * W
        y0 = int(0.105 * H)
        bh = int(H * (0.70 if s.leg else 0.79))
        bw = int((W - 2 * mx - (n - 1) * gp) / n)
        for i, nm in enumerate(s.ns):
            e = (t - 0.22 * i) / 1.0
            if e <= 0:
                continue
            x0 = int(mx + i * (bw + gp))
            cx, cy = s.anc.get(nm) or centre(nm)
            p = epique(vue(photo(nm, int(max(bw, bh) * 1.7)), bw, bh, cx, cy, 1.02 + 0.05 * u))
            if e < 1:
                m, li = tache(bw, bh, e, 20 + i)
                coller(o, p, m, x0, y0)
                r = o[y0 : y0 + bh, x0 : x0 + bw]
                encrer(r, li, ENCRE, 0.55)
            else:
                o[y0 : y0 + bh, x0 : x0 + bw] = p
            if e > 0.5:
                cadre(o, x0, y0, x0 + bw, y0 + bh, max(1.5, 0.0030 * H), i)
        if s.leg:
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
        cx, cy = s.ancre or centre(s.n)
        p = epique(vue(photo(s.n, int(W * 1.2)), bw, bh, cx, cy, 1.02 + 0.05 * u))
        e = t / 1.1
        if e < 1:
            m, li = tache(bw, bh, max(0, e), 31)
            coller(o, p, m, x0, y0)
            r = o[y0 : y0 + bh, x0 : x0 + bw]
            encrer(r, li, ENCRE, 0.55)
        else:
            o[y0 : y0 + bh, x0 : x0 + bw] = p
        if e > 0.5:
            cadre(o, x0, y0, x0 + bw, y0 + bh, max(1.5, 0.0032 * H), 3)
        return o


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
        e = lisse((t - 1.2) / 2.6)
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
        a = lisse((t - 0.2) / 1.6) * 360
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
def encre(A, B, e):
    """the new image spreads like an ink stain"""
    H, W = A.shape[:2]
    m, li = tache(W, H, lisse(e) * 1.05, 40)
    o = coller(A.copy(), B, m, 0, 0)
    return encrer(o, li, ENCRE, 0.6)


def feuillet(A, B, e):
    """crossfade through the parchment"""
    P = parchemin(A.shape[1], A.shape[0], 1)
    return cv2.addWeighted(A, 1 - lisse(e * 2), P, lisse(e * 2), 0) if e < 0.5 else cv2.addWeighted(P, 1 - lisse(e * 2 - 1), B, lisse(e * 2 - 1), 0)


engine.EXTRA.update(encre=encre, feuillet=feuillet)
