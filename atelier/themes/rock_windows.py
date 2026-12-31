"""tuf.py: "the film carved in the rock" (Cappadocia, 2009). Shapes borrowed from cave dwellings and from Turkish arts.

Views:
- Vue: full-screen photo with the place name in two languages (Turkish and French);
- Grave: title engraved in a cliff;
- Fenetre: change of place through a real cave opening;
- Niches: portraits in painted niches carved in the rock;
- Karagoz: Turkish shadow theater, the cut-out subjects become rod puppets.
Transition: ebru (Turkish marbled paper).
Helpers: cad (frame a photo), maj (Turkish capitals), deux_langues (place name in two languages), graver (engrave a mask into an image).
The photos go through ameliorer.mieux (dark, bright or soft photos); the results are kept in work/mieux/."""

import cv2, numpy as np, math, functools, os
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.core import effects
from atelier.image import enhance
from atelier.grading import enhance_cache
from atelier.framing import window
from atelier.text import casing
from atelier.core.engine import lisse, sort, ecrire, largeur
from atelier.core.photos import photo, vue, cadre, IDX, D
from atelier.themes.bright import Plein, Tirages, Mosaique, Pellicule, Vrac, Coup, vif, debout

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
effets = effects
ameliorer = enhance

BRUT = set()  # photos that must not be enhanced (the enhancement damages them): they keep the usual gentle color grading


def _mieux(a, n):
    return enhance_cache.enhanced(a, n, f"{D}/work/mieux", BRUT)


photos.MIEUX = _mieux
CREME = (214, 236, 246)


cad = window.fitted


maj = casing.turkish_upper


def deux_langues(o, tr, fr, t, re, y=0.875):
    """place name at the bottom left: the Turkish name in capitals, its French translation in italics below"""
    if tr:
        o = ecrire(o, maj(tr), 0.045, y, 0.056, "lum", coul=(255, 255, 255), t=t - 0.15, sortie=re - 0.1, inter=0.10, centre=False, pas=0.008, ombre=0.85)
    if fr:
        o = ecrire(o, fr, 0.047, y + 0.062, 0.052, "ital", coul=(255, 255, 255), t=t - 0.3, sortie=re - 0.1, centre=False, pas=0.006, ombre=0.85)
    return o


class Vue(Plein):
    """Plein from tropique, with the place name written in Turkish and in French"""

    def __init__(s, n, tr=None, fr=None, **k):
        Plein.__init__(s, n, **k)
        s.tr, s.fr = tr, fr

    def image(s, t, d, W, H, dessous=None):
        return deux_langues(Plein.image(s, t, d, W, H), s.tr, s.fr, t, d - t)


def graver(o, c, H):
    """carves the mask c (0-1) into the image o: bottom of the hollow darkened, shadow under the top-left edge, light on the bottom-right edge"""
    o = o.astype(np.float32)
    d = max(2, int(H * 0.010))
    omb = np.clip(c - cv2.warpAffine(c, np.float32([[1, 0, d], [0, 1, d]]), (c.shape[1], c.shape[0])), 0, 1)
    lum = np.clip(c - cv2.warpAffine(c, np.float32([[1, 0, -d], [0, 1, -d]]), (c.shape[1], c.shape[0])), 0, 1)
    omb = cv2.GaussianBlur(omb, (0, 0), H / 450)[..., None]
    lum = cv2.GaussianBlur(lum, (0, 0), H / 600)[..., None]
    cs = c[..., None]
    fond = o * 0.50
    o = o * (1 - cs) + fond * cs
    o = o * (1 - 0.80 * omb)
    o = o + (255 - o) * 0.30 * lum
    return np.clip(o, 0, 255).astype(np.uint8)


class Grave:
    """engraved title: a plate is smoothed in the rock (as for an inscription), the Turkish word is carved into it from left to right, then its French translation, smaller"""

    def __init__(s, mot, n, fr="", ancre=None, taille=0.21, y=0.50):
        s.mot, s.n, s.fr, s.ancre, s.taille, s.y = mot, n, fr, ancre, taille, y
        s._c = {}

    def _prep(s, W, H):
        if (W, H) not in s._c:
            T = s.taille
            while largeur(s.mot, "lum", T, 0.06) * H > W * 0.78:
                T *= 0.95
            noir = np.zeros((H, W, 3), np.uint8)
            c1 = ecrire(noir.copy(), s.mot, 0.5, s.y, T, "lum", inter=0.06)[..., 0].astype(np.float32) / 255
            c2 = ecrire(noir.copy(), s.fr, 0.5, s.y + T * 0.66, T * 0.46, "ital")[..., 0].astype(np.float32) / 255 if s.fr else c1 * 0
            ys, xs = np.where((c1 + c2) > 0.3)
            mg = int(H * 0.055)
            x0, x1, y0, y1 = max(4, xs.min() - mg * 2), min(W - 4, xs.max() + mg * 2), max(4, ys.min() - mg), min(H - 4, ys.max() + mg)
            pl = np.zeros((H, W), np.float32)
            cv2.rectangle(pl, (int(x0), int(y0)), (int(x1), int(y1)), 1.0, -1)
            pl = cv2.GaussianBlur(pl, (0, 0), H / 400)
            base = cad(s.n, W, H, 1.0, s.ancre).astype(np.float32)
            doux = cv2.GaussianBlur(base, (0, 0), H / 55)
            moy = doux[int(y0) : int(y1), int(x0) : int(x1)].mean((0, 1))
            tuf_ = np.array((158, 190, 212), np.float32)  # color of light tuff: the plate is always made of stone, even in front of the sky
            g = np.random.default_rng(5)
            grain = (
                cv2.resize(g.random((H // 2, W // 2), dtype=np.float32), (W, H))
                - 0.5
                + (cv2.resize(g.random((H // 24, W // 24), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) - 0.5) * 1.5
            )
            pierre = (tuf_ * 0.72 + doux * 0.14 + moy * 0.14) * (1 + grain[..., None] * 0.09) + (base - cv2.GaussianBlur(base, (0, 0), H / 300)) * 0.25
            base = base * (1 - pl[..., None]) + pierre * pl[..., None]
            d = max(2, int(H * 0.006))
            bo = np.clip(pl - cv2.warpAffine(pl, np.float32([[1, 0, d], [0, 1, d]]), (W, H)), 0, 1)[..., None]
            bl = np.clip(pl - cv2.warpAffine(pl, np.float32([[1, 0, -d], [0, 1, -d]]), (W, H)), 0, 1)[..., None]
            base = np.clip(base * (1 - 0.55 * bo) + (255 - base) * 0.25 * bl, 0, 255).astype(np.uint8)
            s._c = {(W, H): (c1, c2, base)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        c1, c2, base = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        x = np.arange(W, dtype=np.float32)[None, :] / W
        f1 = np.clip((lisse(u / 0.34) * 1.25 - 0.12 - x) / 0.10, 0, 1)
        f2 = np.clip((lisse((u - 0.30) / 0.22) * 1.25 - 0.12 - x) / 0.10, 0, 1)
        o = graver(base, np.maximum(c1 * f1, c2 * f2), H)
        o = (o * (1 - 0.30 * (c2 * f2)[..., None])).astype(np.uint8)  # the small French line is carved darker, to stay readable
        return vif(engine.zoomer(o, 1.0 + 0.04 * u))


class Fenetre:
    """change of place through a real cave opening: the photo nr is taken from inside, against the light; its opening first shows its own landscape, then that of nd, and the camera rushes into it"""

    def __init__(s, nr, nd, seuil=62, ancre=None):
        s.nr, s.nd, s.seuil, s.ancre = nr, nd, seuil, ancre
        s._c = {}

    def _prep(s, W, H):
        if (W, H) not in s._c:
            r = cad(s.nr, W, H)
            g = cv2.GaussianBlur(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), (0, 0), 6 * H / 720)
            m = (g > s.seuil).astype(np.uint8) * 255
            k = int(31 * H / 720) | 1
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(m)
            m = (lab == 1 + int(np.argmax(st[1:, 4]))).astype(np.uint8) * 255
            k = int(41 * H / 720) | 1
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
            h2 = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
            cv2.floodFill(h2, None, (0, 0), 255)
            m = m | cv2.bitwise_not(h2[1:-1, 1:-1])
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            _, rmax, _, c = cv2.minMaxLoc(dist)
            m = cv2.GaussianBlur(cv2.erode(m, np.ones((7, 7), np.uint8)), (0, 0), 2.5 * H / 720).astype(np.float32) / 255
            s._c = {(W, H): (r, m, np.array(c, np.float32), math.hypot(W, H) / 2 / max(rmax, 8.0) * 1.6)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        r, m, c, Zf = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        a = lisse((u - 0.04) / 0.14)
        e = min(1.0, max(0.0, (u - 0.18) / 0.80)) ** 2.4
        z = math.exp(math.log(Zf) * e)
        ctr = np.array([W / 2, H / 2], np.float32)
        tx, ty = c + (ctr - c) * e - c * z
        M = np.float32([[z, 0, tx], [0, z, ty]])
        rw = cv2.warpAffine(r, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mw = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., None] * a
        dd = cad(s.nd, W, H, 1.22 - 0.22 * e, s.ancre)
        sombre = 1.0 - 0.35 * e
        return vif((rw * (1 - mw) * sombre + dd * mw).astype(np.uint8))


@functools.lru_cache(4)
def _champ(W, H):
    def bruit(seed, k):
        g = np.random.default_rng(seed)
        return cv2.resize(g.random((H // k + 2, W // k + 2), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) - 0.5

    q = max(1, H // 720)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u = x / W + 0.9 * bruit(1, 180 * q) + 0.25 * bruit(2, 60 * q)
    v = y / H + 0.9 * bruit(3, 180 * q) + 0.25 * bruit(4, 60 * q)
    for i in range(3):
        u, v = u + 0.07 * np.sin(v * (14 + 6 * i) + i), v + 0.05 * np.sin(u * (11 + 5 * i) + 2 * i)
    f = (np.sin(u * 16) * np.cos(v * 13) + 1) / 2
    P = np.array(
        [
            (214, 232, 240),
            (214, 232, 240),
            (120, 78, 46),
            (214, 232, 240),
            (150, 160, 60),
            (214, 232, 240),
            (70, 84, 168),
            (214, 232, 240),
            (96, 170, 206),
            (214, 232, 240),
        ],
        np.float32,
    )
    idx = f * (len(P) - 1)
    i0 = np.clip(idx.astype(int), 0, len(P) - 2)
    tt = (idx - i0)[..., None]
    marbre = P[i0] * (1 - tt) + P[i0 + 1] * tt
    gris = marbre.mean(2, keepdims=True)
    marbre = gris + (marbre - gris) * 0.62
    marbre *= (1.0 + 0.10 * bruit(8, 2 * q) + 0.05 * bruit(9, 6 * q))[..., None]
    front = x / W + 0.35 * bruit(5, 220 * q) + 0.08 * bruit(6, 40 * q)
    return marbre, front


def ebru(A, B, e):
    """Turkish marbled paper: the marbling moves across the screen, carries A away and leaves B behind"""
    H, W = A.shape[:2]
    marbre, front = _champ(W, H)
    a = np.clip((front - (e * 2.0 - 0.45)) / 0.05, 0, 1)[..., None]
    b = np.clip((front - (e * 2.0 - 0.85)) / 0.05, 0, 1)[..., None]
    return (A * a + marbre * (b - a) + B * (1 - b)).astype(np.uint8)


engine.EXTRA.update(ebru=ebru)


class Niches:
    """portraits in niches carved in the rock, bordered with the red frieze of the painted dovecotes; they open one by one"""

    def __init__(s, nfond, ns, pas=0.6, tr=None, fr=None, ancres=None, zooms=None):
        s.nf, s.ns, s.pas, s.tr, s.fr, s.ancres, s.zooms = nfond, ns, pas, tr, fr, ancres or {}, zooms or {}
        s._c = {}

    def _prep(s, W, H):
        if (W, H) in s._c:
            return s._c[(W, H)]
        fond = cv2.GaussianBlur(cad(s.nf, W, H), (0, 0), 1.5 * H / 720).astype(np.float32) * 0.90
        n = len(s.ns)
        w = int(min(W * 0.23, W * 0.84 / n))
        h = int(w * 1.38)
        L = []
        rouge = (52, 58, 168)
        for i, nn in enumerate(s.ns):
            x0 = int(W * (i + 0.5) / n - w / 2)
            y0 = int(H * 0.50 - h / 2)
            m = np.zeros((h, w), np.uint8)
            cv2.rectangle(m, (0, w // 2), (w, h), 255, -1)
            cv2.circle(m, (w // 2, w // 2), w // 2, 255, -1)
            ph = photo(nn, int(max(W, H) * 1.5))
            fx, fy, _ = cadre(nn, ph.shape[1] / ph.shape[0])
            p = cad(nn, w, h, s.zooms.get(nn, 1.0), s.ancres.get(nn) or (fx, fy - 0.05)).astype(
                np.float32
            )  # a little room above the heads: the top of the niche is rounded
            dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
            om = np.clip(dist / (w * 0.14), 0, 1) ** 0.6
            om[: h // 2] *= np.clip(dist[: h // 2] / (w * 0.26), 0.40, 1)
            p *= (0.40 + 0.60 * om)[..., None]
            ov = fond.copy()
            mm = np.zeros((H, W), np.float32)
            mm[y0 : y0 + h, x0 : x0 + w] = m.astype(np.float32) / 255
            ov[y0 : y0 + h, x0 : x0 + w] = ov[y0 : y0 + h, x0 : x0 + w] * (1 - mm[y0 : y0 + h, x0 : x0 + w, None]) + p * mm[y0 : y0 + h, x0 : x0 + w, None]
            b = int(w * 0.16)
            cnt, _ = cv2.findContours(cv2.copyMakeBorder(m, b, b, b, b, cv2.BORDER_CONSTANT), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = cnt[0][:, 0, :] + (x0 - b, y0 - b)
            tra = ov.copy()
            ctr = np.array([x0 + w / 2, y0 + h * 0.55])
            rayon = math.hypot(w, h) * 0.80
            ep = max(2, int(w * 0.014))
            for kk, dec in enumerate((0.035, 0.095)):  # two red lines, and dots between them, as on the painted dovecotes
                c2 = np.int32(ctr + (c - ctr) * (1 + dec * (0.9 if kk else 1.6)))
                cv2.polylines(tra, [c2], True, rouge, ep if kk else ep + 1, cv2.LINE_AA)
            for k in range(0, len(c), max(10, int(w * 0.075))):
                pt = ctr + (c[k] - ctr) * 1.105
                cv2.circle(tra, (int(pt[0]), int(pt[1])), max(2, int(w * 0.013)), rouge, -1, cv2.LINE_AA)
            ov = ov * 0.12 + tra * 0.88
            zone = np.zeros((H, W), np.float32)
            cv2.rectangle(zone, (int(x0 - w * 0.22), int(y0 - w * 0.22)), (int(x0 + w * 1.22), int(y0 + h + w * 0.16)), 1.0, -1)
            L.append((ov, (x0 + w / 2, y0 + h / 2), rayon, cv2.GaussianBlur(zone, (0, 0), 3)))
        s._c = {(W, H): (fond, L)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        fond, L = s._prep(W, H)
        o = fond.copy()
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        for i, (ov, (cx, cy), R, zone) in enumerate(L):
            e = sort((t - 0.2 - i * s.pas) / 0.35, 2)
            if e <= 0:
                continue
            k = (np.clip((R * e * 1.1 - np.hypot(x - cx, y - cy)) / (R * 0.03) + (1 if e >= 1 else 0), 0, 1) * zone)[
                ..., None
            ]  # each niche opens only inside its own zone
            o = o * (1 - k) + ov * k
        o = engine.zoomer(np.clip(o, 0, 255).astype(np.uint8), 1.0 + 0.03 * min(1.0, t / max(d, 0.1)))
        return deux_langues(vif(o), s.tr, s.fr, t, d - t)


class Karagoz:
    """Turkish shadow theater: the friends, cut out (work/masques), become rod puppets that dance in front of the screen lit by the lamp"""

    def __init__(s, ns, pas=0.5, tr=None, fr=None, haut=0.66, gardes=None):
        s.ns, s.pas, s.tr, s.fr, s.haut, s.gardes = ns, pas, tr, fr, haut, gardes or {}
        s._c = {}

    def _prep(s, W, H):
        if (W, H) in s._c:
            return s._c[(W, H)]
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        dd = np.hypot((x - W / 2) / W, (y - H * 0.48) / H)
        ecran = np.zeros((H, W, 3), np.float32)
        ecran[:] = (190, 228, 248)
        ecran *= np.clip(1.16 - dd * 1.5, 0.22, 1.1)[..., None]
        g = np.random.default_rng(9)
        ecran += (cv2.resize(g.random((H // 3, W // 3), dtype=np.float32), (W, H)) - 0.5)[..., None] * 9
        lr = int(W * 0.085)
        xs = np.arange(lr, dtype=np.float32)
        plis = (0.55 + 0.45 * np.cos(xs / lr * math.pi * 5.0)) * (0.55 + 0.45 * xs / lr)
        rideau = np.array((34, 30, 150), np.float32)[None, None, :] * (0.45 + 0.75 * plis)[None, :, None] * np.ones((H, 1, 1), np.float32)
        ecran[:, :lr] = rideau  # pleated red curtains, on each side
        ecran[:, W - lr :] = rideau[:, ::-1]
        hv = int(H * 0.10)
        for k in range(13):  # scalloped valance, at the top
            cx = int(W * (k + 0.5) / 13)
            cv2.ellipse(ecran, (cx, hv // 2), (int(W / 26) + 2, hv), 0, 0, 180, (30, 28, 128), -1, cv2.LINE_AA)
            cv2.ellipse(ecran, (cx, hv // 2), (int(W / 26) + 2, hv), 0, 0, 180, (60, 180, 225), max(2, H // 300), cv2.LINE_AA)
            cv2.circle(ecran, (cx, hv // 2 + hv + max(3, H // 120)), max(3, H // 110), (60, 180, 225), -1, cv2.LINE_AA)
        cv2.rectangle(ecran, (0, 0), (W, hv // 2), (30, 28, 128), -1)
        F = []
        for nn in s.ns:
            a, m = effects.sujet(nn, int(H * 1.6))
            if nn in s.gardes:  # keep only part of the width (a person seen from behind, for example, is left out)
                g0, g1 = s.gardes[nn]
                a, m = a[:, int(a.shape[1] * g0) : int(a.shape[1] * g1)], m[:, int(m.shape[1] * g0) : int(m.shape[1] * g1)]
            lig = (m > 128).sum(1)
            bon = np.where(lig >= lig.max() * 0.55)[0]
            bas = int(bon.max()) if len(bon) else m.shape[0]
            a, m = a[:bas], m[:bas].copy()
            for yy in range(int(bas * 0.58), bas):  # in the lower part of the bust, everything between the two edges is kept (table, hands): no more notches
                xs = np.where(m[yy] > 128)[0]
                if len(xs):
                    m[yy, xs.min() : xs.max()] = (
                        255  # bottom cut straight where the silhouette is still solid: the ragged edge (table, glasses) disappears behind the frame
                    )
            m = cv2.GaussianBlur(cv2.erode(m, np.ones((7, 7), np.uint8)), (0, 0), 0.9)
            lis = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))), (0, 0), 0.8)
            a = (a * (m[..., None] / 255.0) + np.array((28, 36, 58), np.float32) * (1 - m[..., None] / 255.0)).astype(
                np.uint8
            )  # brown edging around the figure, like the painted leather of the puppets
            m = lis
            k = min(H * s.haut / a.shape[0], W * 0.92 / len(s.ns) / a.shape[1])
            a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            m = cv2.resize(m, (a.shape[1], a.shape[0]))
            p = int(max(a.shape[:2]) * 0.18)
            a = cv2.copyMakeBorder(a, p, 0, p, p, cv2.BORDER_CONSTANT)
            m = cv2.copyMakeBorder(m, p, 0, p, p, cv2.BORDER_CONSTANT)
            F.append((a, m))
        s._c = {(W, H): (ecran, F)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        ecran, F = s._prep(W, H)
        o = ecran * (1.0 + 0.035 * math.sin(t * 9.0) + 0.02 * math.sin(t * 23.0))
        n = len(F)
        for i, (a, m) in enumerate(F):
            e = sort((t - i * s.pas) / 0.5, 3)
            if e <= 0:
                continue
            ph = t / (2 * s.pas) * 2 * math.pi + i * 2.1
            ang = 9.0 * math.sin(ph) * (1 if n == 1 else 0.8)
            saut = abs(math.sin(t / s.pas * math.pi)) * H * 0.045
            h, w = a.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h), ang, 1.0)
            aw = cv2.warpAffine(a, M, (w, h))
            mw = cv2.warpAffine(m, M, (w, h))
            x0 = int(W * (i + 0.5) / n - w / 2)
            y0 = int(H * 1.02 - (h + H * 0.12) * e - saut)
            bx = int(W * (i + 0.5) / n)
            for sx in (-0.10, 0.10):
                cv2.line(
                    o, (bx + int(w * sx * 0.5), H), (bx + int(w * sx * 1.6) + int(ang * 3), int(y0 + h * 0.80)), (30, 40, 60), max(4, H // 140), cv2.LINE_AA
                )
            ya, yb, xa, xb = max(0, y0), min(H, y0 + h), max(0, x0), min(W, x0 + w)
            if yb <= ya or xb <= xa:
                continue
            ms = mw[ya - y0 : yb - y0, xa - x0 : xb - x0].astype(np.float32)[..., None] / 255
            sh = cv2.GaussianBlur(mw, (0, 0), H / 50)[ya - y0 : yb - y0, xa - x0 : xb - x0].astype(np.float32)[..., None] / 255
            reg = o[ya:yb, xa:xb]
            reg *= 1 - 0.30 * sh * (1 - ms)
            reg[:] = reg * (1 - ms) + aw[ya - y0 : yb - y0, xa - x0 : xb - x0] * ms
        o = np.clip(o, 0, 255).astype(np.uint8)
        if s.tr:
            o = ecrire(o, maj(s.tr), 0.5, 0.20, 0.070, "lum", coul=(40, 50, 90), t=t - 0.3, sortie=d - t, inter=0.12, pas=0.03)
        if s.fr:
            o = ecrire(o, s.fr, 0.5, 0.265, 0.052, "ital", coul=(40, 50, 90), t=t - 0.7, sortie=d - t, pas=0.015)
        return o
