"""roc.py: « TOUT EST ROCHE » ("everything is rock"; Cappadocia, version A). The film is carved, engraved and lit in the tuff.

Views:
- Vue: full-screen photo + stone tablet engraved with the place name in two languages;
- Grave: engraved plate carrying the title, the raking light turns during the shot;
- Traversee: change of place by rushing into a real cave opening;
- Lampe: dark photo discovered by lamplight;
- Meneaux: twin windows separated by a stone mullion;
- CarteGravee: the route map as an engraved slab, with a red line;
- Ombres: shadow theater on the rock face, then the photo as a fresco;
- Galerie: Blender sequence of the dovecote (prepared by roc_galerie.py);
- Pano: very wide photo traveled over its full height.
Transition: meule (the stone door rolls across the screen).
Tools: pierre, creuser, bosse (tuff material, carving, relief); trou and controle_trous (mask of a cave opening and its control sheet);
visages_coupes and fenetre_de (check that a framing cuts no face); moins_rose (skin tones of flash photos)."""

import cv2, numpy as np, math, functools, os, glob
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.image import enhance
from atelier.grading import enhance_cache
from atelier.framing import face_guard, window
from atelier.text import casing
from atelier.core.engine import lisse, sort, ecrire, largeur
from atelier.core.photos import photo, vue, cadre, IDX, D
from atelier.themes.bright import Plein, Coup, Sequence, vif, debout, flash

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
ameliorer = enhance

BRUT = set()  # photos that must not be enhanced


def _mieux(a, n):
    return enhance_cache.enhanced(a, n, f"{D}/work/mieux", BRUT)


photos.MIEUX = _mieux
engine.POLICES["roc_it"] = (project.A + "/fonts/CormorantGaramond-Italic.ttf", 0, 700)

TUF = np.array((150, 186, 210), np.float32)  # cream of the tuff (BGR)
ROUGE = np.array((44, 52, 150), np.float32)  # red of the dovecote paintings
BLEU = np.array((170, 120, 60), np.float32)  # sky blue, for the engraved water
SUIE = np.array((30, 38, 52), np.float32)


maj = casing.turkish_upper


cad = window.fitted


def _bruit(h, w, k, seed):
    g = np.random.default_rng(seed)
    return cv2.resize(g.random((max(2, h // k + 2), max(2, w // k + 2)), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC) - 0.5


@functools.lru_cache(12)
def pierre(h, w, seed=5, q=1.0):
    """tuff material: cream, pink and gray horizontal strata, stains, grain, small holes. q = scale (screen height / 720)"""
    q = max(0.5, q)
    y = np.arange(h, dtype=np.float32)[:, None] / (90 * q)
    ond = _bruit(h, w, int(160 * q), seed) * 2.2
    st = np.sin((y + ond) * 2.1 + seed) * 0.5 + np.sin((y + ond * 0.6) * 5.3 + 2 * seed) * 0.25
    o = np.empty((h, w, 3), np.float32)
    o[:] = TUF
    o += st[..., None] * np.array((-7, -2, 5), np.float32)  # strata: a little pink
    o *= (1 + 0.16 * _bruit(h, w, int(70 * q), seed + 1) + 0.10 * _bruit(h, w, int(18 * q), seed + 2) + 0.07 * _bruit(h, w, max(1, int(3 * q)), seed + 3))[
        ..., None
    ]
    g = np.random.default_rng(seed + 4)
    o += cv2.GaussianBlur(g.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.6 * q)[..., None] * 5.0
    return np.clip(o, 0, 255)


def _decale(c, dx, dy):
    return cv2.warpAffine(c, np.float32([[1, 0, dx], [0, 1, dy]]), (c.shape[1], c.shape[0]))


def creuser(o, c, ang, prof, fond=0.52, omb=0.85, lum=0.38):
    """carves the mask c (0-1) into o (float BGR): bottom of the hollow darkened, shadow cast by the edge facing the light, bright rim on the opposite edge.
    ang = direction the light comes from (radians, 0 = right, -pi/2 = top); prof = depth in pixels"""
    dx, dy = -math.cos(ang) * prof, -math.sin(ang) * prof  # the shadow falls away from the light
    om = np.clip(c - _decale(c, dx, dy), 0, 1)
    lu = np.clip(c - _decale(c, -dx, -dy), 0, 1)
    s = max(0.6, prof / 5)
    om = cv2.GaussianBlur(om, (0, 0), s)[..., None]
    lu = cv2.GaussianBlur(lu, (0, 0), s * 0.7)[..., None]
    cs = c[..., None]
    o = o * (1 - cs * (1 - fond))
    o = o * (1 - omb * om)
    return o + (255 - o) * lum * lu * cs


def bosse(o, c, ang, prof, omb=0.6, lum=0.3):
    """the opposite: the mask c stands out in relief (edge of a plate, mullion): bright rim on the light side, shadow cast outside, on the opposite side"""
    dx, dy = -math.cos(ang) * prof, -math.sin(ang) * prof
    om = np.clip(_decale(c, dx, dy) - c, 0, 1)
    lu = np.clip(c - _decale(c, dx * 0.5, dy * 0.5), 0, 1)
    om = cv2.GaussianBlur(om, (0, 0), max(0.6, prof / 3))[..., None]
    lu = cv2.GaussianBlur(lu, (0, 0), max(0.6, prof / 6))[..., None]
    o = o * (1 - omb * om)
    return o + (255 - o) * lum * lu


def _texte(W, H, s, x, y, T, pol, inter=0.0, centre=True):
    return ecrire(np.zeros((H, W, 3), np.uint8), s, x, y, T, pol, inter=inter, centre=centre)[..., 0].astype(np.float32) / 255


# ---------------------------------------------------------------- place-name tablet
@functools.lru_cache(64)
def _tablette(tr, fr, H):
    """small engraved tuff tablet: the Turkish name in capitals, the French translation below. -> (BGR image, alpha, shadow)"""
    T1, T2 = 0.052, 0.046
    w1 = largeur(maj(tr), "lum", T1, 0.08) * H if tr else 0
    w2 = largeur(fr, "roc_it", T2) * H if fr else 0
    mg = int(H * 0.028)
    w = int(max(w1, w2) + 2 * mg + H * 0.01)
    h = int(H * ((T1 * 1.25 if tr else 0) + (T2 * 1.22 if fr else 0)) + 1.5 * mg)
    c = np.zeros((h, w), np.float32)
    y = mg * 0.75 / h
    cz = np.zeros((h, w, 3), np.uint8)
    if tr:
        c = np.maximum(
            c, ecrire(cz.copy(), maj(tr), mg / w, y + T1 * H * 0.80 / h, T1 * H / h, "lum", inter=0.08, centre=False)[..., 0].astype(np.float32) / 255
        )
        y += T1 * 1.25 * H / h
    c2 = ecrire(cz.copy(), fr, mg / w, y + T2 * H * 0.74 / h, T2 * H / h, "roc_it", centre=False)[..., 0].astype(np.float32) / 255 if fr else c * 0
    p = pierre(h, w, 11, H / 720).copy() * 1.06
    al = np.zeros((h, w), np.float32)
    r = max(2, int(H * 0.006))
    cv2.rectangle(al, (r, r), (w - r - 1, h - r - 1), 1.0, -1)
    al = cv2.GaussianBlur(al, (0, 0), r * 0.55)
    bord = np.clip(1 - al, 0, 1)
    p = (
        p * (1 - 0.30 * np.clip(_decale(bord, -r, -r) - bord * 0, 0, 1)[..., None]) + (255 - p) * 0.22 * np.clip(_decale(bord, r, r), 0, 1)[..., None]
    )  # bevel: bright at the top left, dark at the bottom right
    p = creuser(p, c, -2.3, max(1.5, H * 0.0035), fond=0.30, omb=0.8, lum=0.45)
    p = creuser(p, c2, -2.3, max(1.2, H * 0.0028), fond=0.24, omb=0.7, lum=0.40)
    al = (al > 0.5).astype(np.float32)
    al = cv2.GaussianBlur(al, (0, 0), 0.8)
    return np.clip(p, 0, 255), al


def tablette(o, tr, fr, t, re, x=0.04, y=0.945):
    """places the tablet at the bottom left (bottom edge at y); it rises in 0.4 s and stays until the end of the shot"""
    if not (tr or fr):
        return o
    H, W = o.shape[:2]
    p, al = _tablette(tr, fr, H)
    h, w = al.shape
    e = sort((t - 0.30) / 0.45, 3) * min(1.0, max(0.0, re / 0.3))
    if e <= 0:
        return o
    x0, y0 = int(x * W), int(y * H - h + (1 - sort((t - 0.30) / 0.45, 3)) * H * 0.03)
    d = int(H * 0.010)
    om = cv2.GaussianBlur(cv2.copyMakeBorder(al, d * 3, d * 3, d * 3, d * 3, cv2.BORDER_CONSTANT), (0, 0), d * 1.2)
    ya, xa = y0 - d * 2, x0 - d * 2
    hh, ww = om.shape
    if ya >= 0 and xa >= 0 and ya + hh <= H and xa + ww <= W:
        o[ya : ya + hh, xa : xa + ww] = (o[ya : ya + hh, xa : xa + ww] * (1 - 0.55 * e * om[..., None])).astype(np.uint8)
    r = o[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    k = (al * e)[..., None]
    o[y0 : y0 + h, x0 : x0 + w] = np.clip(r * (1 - k) + p * k, 0, 255).astype(np.uint8)
    return o


class Vue(Plein):
    """full-screen photo that slowly moves forward (Plein from tropique); the place name is engraved on a stone tablet, in Turkish and in French"""

    def __init__(s, n, tr=None, fr=None, **k):
        Plein.__init__(s, n, **k)
        s.tr, s.fr = tr, fr

    def image(s, t, d, W, H, dessous=None):
        return tablette(Plein.image(s, t, d, W, H), s.tr, s.fr, t, d - t)


# ---------------------------------------------------------------- engraved title
class Grave:
    """engraved title: a plate smoothed in the rock of the photo n, the Turkish word carved into it, its French translation below, a red dovecote frieze.
    The raking light turns during the shot: the shadows of the letters slide from one edge to the other."""

    def __init__(s, mot, n, fr="", ancre=None, taille=0.20, y=0.47):
        s.mot, s.n, s.fr, s.ancre, s.taille, s.y = mot, n, fr, ancre, taille, y
        s._c = {}

    def _prep(s, W, H):
        if (W, H) not in s._c:
            T = s.taille
            while largeur(s.mot, "lum", T, 0.06) * H > W * 0.74:
                T *= 0.95
            c1 = _texte(W, H, s.mot, 0.5, s.y, T, "lum", 0.06)
            T2 = max(0.062, T * 0.44)
            c2 = _texte(W, H, s.fr, 0.5, s.y + T * 0.40 + T2 * 0.85, T2, "roc_it") if s.fr else c1 * 0
            ys, xs = np.where((c1 + c2) > 0.3)
            mg = int(H * 0.075)
            x0, x1, y0, y1 = max(8, xs.min() - int(mg * 1.5)), min(W - 8, xs.max() + int(mg * 1.5)), max(8, ys.min() - mg), min(H - 8, ys.max() + mg)
            pl = np.zeros((H, W), np.float32)
            cv2.rectangle(pl, (int(x0), int(y0)), (int(x1), int(y1)), 1.0, -1)
            pl = cv2.GaussianBlur(pl, (0, 0), H / 500)
            base = cad(s.n, W, H, 1.0, s.ancre).astype(np.float32)
            doux = cv2.GaussianBlur(base, (0, 0), H / 55)
            moy = doux[int(y0) : int(y1), int(x0) : int(x1)].mean((0, 1))
            pi = pierre(H, W, 5, H / 720) * 0.93 * 0.80 + (doux * 0.10 + moy * 0.10)
            fr_ = np.zeros((H, W), np.float32)  # red frieze: a row of triangles at the top and at the bottom of the plate, as around the dovecotes
            pas = H * 0.030
            nb = int((x1 - x0 - mg) / pas)
            for yy, sens in ((y0 + mg * 0.42, 1), (y1 - mg * 0.42, -1)):
                for i in range(nb):
                    xc = (x0 + x1) / 2 + (i - (nb - 1) / 2) * pas
                    cv2.fillPoly(
                        fr_,
                        [
                            np.int32(
                                [
                                    [(xc - pas * 0.30) * 16, (yy + sens * pas * 0.22) * 16],
                                    [(xc + pas * 0.30) * 16, (yy + sens * pas * 0.22) * 16],
                                    [xc * 16, (yy - sens * pas * 0.22) * 16],
                                ]
                            )
                        ],
                        1.0,
                        cv2.LINE_AA,
                        4,
                    )
            fr_ *= np.clip(0.75 + 1.6 * _bruit(H, W, max(2, H // 240), 21), 0.25, 1.0)  # worn paint
            pi = pi * (1 - 0.72 * fr_[..., None]) + ROUGE * 0.72 * fr_[..., None]
            s._c = {(W, H): (c1, c2, base, pi, pl)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        c1, c2, base, pi, pl = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        ang = math.radians(-155 + 130 * lisse(u * 1.05))  # the light goes from left to right over the top
        x = np.arange(W, dtype=np.float32)[None, :] / W
        f1 = np.clip((lisse(u / 0.26) * 1.25 - 0.12 - x) / 0.10, 0, 1)
        f2 = np.clip((lisse((u - 0.20) / 0.20) * 1.25 - 0.12 - x) / 0.10, 0, 1)
        P = max(2.0, H * 0.011)
        p = creuser(pi, c1 * f1, ang, P, fond=0.40, omb=0.9, lum=0.42)
        p = creuser(p, c2 * f2, ang, P * 0.6, fond=0.30, omb=0.85, lum=0.40)
        o = bosse(base, 1 - pl, ang, P * 0.9, omb=0.5, lum=0.0)  # the plate is sunk into the rock: the rock around it casts its shadow on it
        o = o * (1 - pl[..., None]) + p * pl[..., None]
        k = 1 + 0.05 * math.cos(ang + math.pi / 2)
        return vif(engine.zoomer(np.clip(o * k, 0, 255).astype(np.uint8), 1.0 + 0.035 * u))


# ---------------------------------------------------------------- rock openings
TROUS = {}  # name -> dict(mode="clair" | "sombre" | "poly", graine=(x, y), seuil=None, poly=[(x, y)…], plein=True, tenir=False)


@functools.lru_cache(24)
def trou(n, L=1600):
    """mask (float 0-1, size of the photo reduced to L) of the opening in a photo taken from inside a cave.
    clair: the bright area that contains the seed point `graine` (backlit shot); sombre: the black area (shaft); poly: outline given by hand, refined by GrabCut"""
    c = TROUS.get(n, {})
    a = photo(n, L)
    h, w = a.shape[:2]
    q = L / 1600
    mode = c.get("mode", "clair")
    if mode == "poly":
        pts = np.int32([[x * w, y * h] for x, y in c["poly"]])
        m0 = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m0, [pts], 255)
        k = int(26 * q) | 1
        gc = np.full((h, w), cv2.GC_BGD, np.uint8)
        gc[cv2.dilate(m0, np.ones((k, k), np.uint8)) > 0] = cv2.GC_PR_BGD
        gc[m0 > 0] = cv2.GC_PR_FGD
        gc[cv2.erode(m0, np.ones((k, k), np.uint8)) > 0] = cv2.GC_FGD
        s = cv2.resize(a, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        g2 = cv2.resize(gc, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
        cv2.grabCut(s, g2, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        m = cv2.resize(((g2 == cv2.GC_FGD) | (g2 == cv2.GC_PR_FGD)).astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_LINEAR)
        m = (cv2.GaussianBlur(m, (0, 0), 3 * q) > 127).astype(np.uint8) * 255
    else:
        g = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (0, 0), 5 * q)
        se = c.get("seuil")
        if se is None:
            se, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = ((g > se) if mode == "clair" else (g < se)).astype(np.uint8) * 255
        if c.get("vert"):  # the dark trees outside are green, the rock is brown
            f = cv2.GaussianBlur(a, (0, 0), 4 * q).astype(np.float32)
            m |= ((f[..., 1] > f[..., 2] * 1.06) & (f[..., 1] > f[..., 0] * 1.02) & (g > 12)).astype(np.uint8) * 255
        k = int(c.get("ouvre", 21) * q) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    nb, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if nb < 2:
        return np.zeros((h, w), np.float32)
    gx, gy = c.get("graine", (None, None))
    i = lab[int(gy * h), int(gx * w)] if gx is not None else 0
    if i == 0:
        i = 1 + int(np.argmax(st[1:, 4]))
    m = (lab == i).astype(np.uint8) * 255
    if c.get("plein", True):
        k = int(c.get("ferme", 31) * q) | 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        h2 = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cv2.floodFill(h2, None, (0, 0), 255)
        m = m | cv2.bitwise_not(h2[1:-1, 1:-1])
    k = int(c.get("rogne", 5) * q) | 1
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return cv2.GaussianBlur(m, (0, 0), c.get("flou", 2.2) * q).astype(np.float32) / 255


class Traversee:
    """change of place by rushing into a real rock opening: the photo nr is taken from inside; its opening first shows its own landscape,
    then that of nd, and the camera dives in until nd fills the screen (the next shot picks up nd with a straight cut, start z 1.0)"""

    def __init__(s, nr, nd, ancre=None, depart=0.16, tr=None, fr=None):
        s.nr, s.nd, s.ancre, s.depart, s.tr, s.fr = nr, nd, ancre, depart, tr, fr
        s._c = {}

    def _prep(s, W, H):
        if (W, H) not in s._c:
            c = TROUS.get(s.nr, {})
            L = int(max(W, H) * 2.0)
            a = photo(s.nr, L)
            m = trou(s.nr)
            h, w = a.shape[:2]
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
            if c.get("tenir"):  # vertical photo: shown whole, the cave fades into black on the sides
                S = H / h
                tx, ty = (W - S * w) / 2, 0.0
                bx = int(w * 0.9)
                a = cv2.copyMakeBorder(a, 0, 0, bx, bx, cv2.BORDER_CONSTANT, value=[float(v) for v in (a[:, :8].mean((0, 1)) + a[:, -8:].mean((0, 1))) / 2])
                xx = np.abs(np.arange(a.shape[1], dtype=np.float32) - a.shape[1] / 2)
                fo = np.clip(1 - (xx - w * 0.40) / (w * 0.25), 0, 1) ** 1.6
                a = (a * fo[None, :, None]).astype(np.uint8)
                m = cv2.copyMakeBorder(m, 0, 0, bx, bx, cv2.BORDER_CONSTANT, value=0)
                tx -= S * bx
            else:
                S = max(W / w, H / h)
                cx, cy = c.get("centre", (0.5, 0.5))
                tx = min(0, max(W - S * w, W / 2 - S * cx * w))
                ty = min(0, max(H - S * h, H / 2 - S * cy * h))
            M0 = np.float32([[S, 0, tx], [0, S, ty]])
            m0 = cv2.warpAffine(m, M0, (W, H), flags=cv2.INTER_AREA)
            dist = cv2.distanceTransform((m0 > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
            dist[: int(H * 0.06)] = 0
            dist[int(H * 0.94) :] = 0
            _, rmax, _, ctr = cv2.minMaxLoc(dist)
            if c.get("vise"):
                ctr = (c["vise"][0] * W, c["vise"][1] * H)
                rmax = dist[int(ctr[1]), int(ctr[0])]
            Zf = math.hypot(W, H) / 2 / max(rmax, 6.0) * 1.35
            s._c = {(W, H): (a, m, M0, np.array(ctr, np.float32), Zf)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        a, m, M0, c, Zf = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        al = lisse((u - s.depart) / 0.14)
        e = min(1.0, max(0.0, (u - s.depart - 0.06) / (0.93 - s.depart - 0.06)))
        e = e**2.2 * (3 - 2 * e) if e < 1 else 1.0  # starts gently, rushes, settles
        e = min(1.0, e)
        z = math.exp(math.log(Zf) * e) * (1 + 0.05 * min(1.0, u / max(0.01, s.depart + 0.06)) * (1 - e))
        ctr = np.array([W / 2, H / 2], np.float32)

        def M(zz):
            tx, ty = c + (ctr - c) * e - c * zz
            A = np.float32([[zz, 0, tx], [0, zz, ty], [0, 0, 1]]) @ np.vstack([M0, [0, 0, 1]])
            return A[:2].astype(np.float32)

        fl = cv2.INTER_AREA if z * M0[0, 0] < 0.6 else cv2.INTER_LINEAR
        rw = cv2.warpAffine(a, M(z), (W, H), flags=fl, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        mw = cv2.warpAffine(m, M(z), (W, H), flags=fl, borderMode=cv2.BORDER_REPLICATE)
        v = e * (1 - e) * 4  # speed: zoom blur on the rock
        if v > 0.08:
            for k in (1 + 0.035 * v, 1 + 0.07 * v):
                rw += cv2.warpAffine(a, M(z * k), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            rw /= 3
        if e >= 1:
            mw[:] = 1.0
        dd = cad(s.nd, W, H, 1.0 + 0.20 * (1 - e) ** 1.5, s.ancre)
        zd = 1.0 + 0.20 * (1 - e) ** 1.5
        dec = (c - ctr) * 0.45 * (1 - e) ** 1.5
        dec = np.clip(dec, [-(zd - 1) / 2 * W, -(zd - 1) / 2 * H], [(zd - 1) / 2 * W, (zd - 1) / 2 * H])
        if abs(dec[0]) + abs(dec[1]) > 0.5:
            dd = cv2.warpAffine(dd, np.float32([[1, 0, dec[0]], [0, 1, dec[1]]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
        dd = dd.astype(np.float32)
        k = (mw * al)[..., None]
        hal = cv2.GaussianBlur(mw, (0, 0), H / 30) * (1 - mw) * al  # the light from outside spills a little over the edge of the opening
        rw = rw * (1.0 - 0.30 * e) + dd.mean((0, 1)) * 0.35 * hal[..., None]
        o = np.clip(rw * (1 - k) + dd * k, 0, 255).astype(np.uint8)
        return tablette(vif(o), s.tr, s.fr, t, (d - t) if u < 0.55 else 0.0)


def controle_trous(ns, f):
    """control sheet: each photo with its mask in red"""
    R = []
    for n in ns:
        a = photo(n, 1600)
        m = trou(n)
        o = a.astype(np.float32)
        o[..., 2] = o[..., 2] * (1 - 0.6 * m) + 255 * 0.6 * m
        o[..., 1] *= 1 - 0.5 * m
        h, w = a.shape[:2]
        k = min(640 / w, 480 / h)
        o = cv2.resize(o.astype(np.uint8), (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        b = np.zeros((480, 640, 3), np.uint8)
        b[: o.shape[0], : o.shape[1]] = o
        cv2.putText(b, n, (6, 470), 0, 0.6, (0, 255, 255), 2)
        R.append(b)
    R += [R[0] * 0] * (-len(R) % 4)
    cv2.imwrite(f, np.vstack([np.hstack(R[i : i + 4]) for i in range(0, len(R), 4)]), [1, 85])


TROUS.update(
    {
        "NA_IMG2336": dict(graine=(0.35, 0.35), seuil=120, vert=True),
        "CL_P1010399": dict(graine=(0.55, 0.35), seuil=75, vert=True, ferme=101),
        "LA3_DSCN2514": dict(graine=(0.45, 0.36), plein=False, ouvre=9),
        "XA_cappadoce086": dict(graine=(0.5, 0.45), tenir=True),
        "XA_cappadoce128": dict(graine=(0.5, 0.4), tenir=True),
        "XA_cappadoce289": dict(
            mode="poly",
            poly=[(0.27, 0.72), (0.27, 0.60), (0.31, 0.47), (0.40, 0.37), (0.50, 0.32), (0.58, 0.31), (0.68, 0.38), (0.76, 0.48), (0.82, 0.62), (0.82, 0.74)],
        ),
        "NA_IMG2357": dict(mode="sombre", graine=(0.62, 0.5)),
        "NA_IMG2358": dict(graine=(0.42, 0.3), seuil=238, ouvre=5),
        "LA5_DSCN2675": dict(graine=(0.88, 0.45)),
        "XA_cappadoce003": dict(mode="poly", poly=[(0.10, 0.42), (0.345, 0.42), (0.345, 0.80), (0.10, 0.80)]),
        "XA_cappadoce358": dict(
            mode="poly",
            poly=[(0, 0.36), (0.15, 0.25), (0.37, 0.14), (0.62, 0.16), (0.78, 0.38), (0.78, 0.66), (0.70, 0.80), (0.45, 0.72), (0.2, 0.70), (0, 0.70)],
        ),
        "XA_cappadoce362": dict(mode="poly", poly=[(0.19, 0), (0.42, 0), (0.62, 0.06), (0.76, 0.14), (0.74, 0.55), (0.72, 1), (0.2, 1), (0.19, 0.5)]),
    }
)


# ---------------------------------------------------------------- by lamplight
class Lampe:
    """dark photo (underground city) discovered by lamplight: the rest is in the dark, the circle of warm light follows a path [(x, y)…] and ends up lighting everything a little"""

    def __init__(s, n, chemin=((0.3, 0.5), (0.7, 0.5)), r=0.36, tr=None, fr=None, z=(1.0, 1.06), ancre=None, fin=0.70):
        s.n, s.chemin, s.r, s.tr, s.fr, s.z, s.ancre, s.fin = n, chemin, r, tr, fr, z, ancre, fin

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        a = cad(s.n, W, H, s.z[0] + (s.z[1] - s.z[0]) * u, s.ancre).astype(np.float32)
        k = lisse(u / 0.85) * (len(s.chemin) - 1)
        i = min(len(s.chemin) - 2, int(k))
        f = lisse(k - i)
        px = (s.chemin[i][0] * (1 - f) + s.chemin[i + 1][0] * f + 0.006 * math.sin(t * 7.0)) * W
        py = (s.chemin[i][1] * (1 - f) + s.chemin[i + 1][1] * f + 0.008 * math.sin(t * 5.3 + 1)) * H
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r = s.r * H * (1 + 0.03 * math.sin(t * 11.0))
        L = np.exp(-((x - px) ** 2 + (y - py) ** 2) / (r * r))
        amb = 0.10 + s.fin * lisse((u - 0.55) / 0.40)
        L = np.clip(amb + (1.25 - amb) * L * lisse(t / 0.5), 0, 1.25)[..., None]
        o = a * L * np.array((0.90, 0.98, 1.06), np.float32)
        return tablette(np.clip(o, 0, 255).astype(np.uint8), s.tr, s.fr, t, d - t)


# ---------------------------------------------------------------- twin windows
CASES = {
    "2": [(0, 0, 0.5, 1), (0.5, 0, 0.5, 1)],
    "2g": [(0, 0, 0.60, 1), (0.60, 0, 0.40, 1)],
    "2d": [(0, 0, 0.40, 1), (0.40, 0, 0.60, 1)],
    "3": [(0, 0, 1 / 3, 1), (1 / 3, 0, 1 / 3, 1), (2 / 3, 0, 1 / 3, 1)],
    "3g": [(0, 0, 0.60, 1), (0.60, 0, 0.40, 0.5), (0.60, 0.5, 0.40, 0.5)],
    "3d": [(0, 0, 0.40, 0.5), (0, 0.5, 0.40, 0.5), (0.40, 0, 0.60, 1)],
}


class Meneaux:
    """twin windows cut in the rock: two or three photos separated by a stone mullion that casts its shadow on them; they light up one after the other"""

    def __init__(s, ns, grille=None, tr=None, fr=None, ancres=None, zooms=None, pas=0.6):
        s.ns, s.g, s.tr, s.fr, s.ancres, s.zooms, s.pas = list(ns), CASES[grille or str(len(ns))], tr, fr, ancres or {}, zooms or {}, pas
        s._c = {}

    def rects(s, W, H):
        b, e = int(H * 0.046), int(H * 0.024)
        R = []
        for x, y, w, h in s.g:
            x0 = int(x * W) + (e if x < 0.001 else b // 2)
            x1 = int((x + w) * W) - (e if x + w > 0.999 else b // 2)
            y0 = int(y * H) + (e if y < 0.001 else b // 2)
            y1 = int((y + h) * H) - (e if y + h > 0.999 else b // 2)
            R.append((x0, y0, x1, y1))
        return R

    def _prep(s, W, H):
        if (W, H) not in s._c:
            R = s.rects(W, H)
            m = np.ones((H, W), np.float32)
            for x0, y0, x1, y1 in R:
                cv2.rectangle(m, (x0, y0), (x1 - 1, y1 - 1), 0.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), 1.0)
            s._c = {(W, H): (R, m, pierre(H, W, 8, H / 720) * 0.92)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        R, m, pi = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        o = np.zeros((H, W, 3), np.float32)
        for i, (n, (x0, y0, x1, y1)) in enumerate(zip(s.ns, R)):
            e = lisse((t - 0.05 - i * 0.16) / 0.35)
            a = cad(n, x1 - x0, y1 - y0, s.zooms.get(n, 1.0) * (1.0 + 0.05 * u), s.ancres.get(n))
            o[y0:y1, x0:x1] = a.astype(np.float32) * (0.12 + 0.88 * e)
        o = bosse(o, m, -2.2, H * 0.012, omb=0.55, lum=0.0)
        st = bosse(pi, m, -2.2, H * 0.006, omb=0.0, lum=0.35)
        o = o * (1 - m[..., None]) + st * m[..., None]
        return tablette(vif(np.clip(o, 0, 255).astype(np.uint8)), s.tr, s.fr, t, d - t)


# ---------------------------------------------------------------- shadow theater and frescoes
@functools.lru_cache(4)
def _paroi(n, W, H, k=0.80):
    a = cad(n, W, H, 1.05).astype(np.float32)
    g = a.mean(2, keepdims=True)
    a = (g + (a - g) * 0.8) * k * np.array((0.86, 0.96, 1.06), np.float32)
    return a


def moins_rose(a, k=0.65):
    """flash photos: skin leans towards pink-magenta (blue exceeds green). On flesh tones only, blue is brought back below green, then the saturation is held back: no pink faces"""
    f = a.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    chair = np.clip((r - g - 8) / 20, 0, 1) * np.clip((r - 80) / 50, 0, 1) * np.clip((g - b * 0.55) / 20, 0, 1)
    chair = cv2.GaussianBlur(chair, (0, 0), 2.0)
    cible = g * 0.86
    f[..., 0] = b - k * chair * np.clip(b - cible, 0, None)
    return enhance.peau(np.clip(f, 0, 255).astype(np.uint8), seuil=0.30, reste=0.30)


@functools.lru_cache(8)
def _fresque(n, W, H, haut):
    """the whole photo, at screen size, with the flaking edge of a painted plaster; its mask of the people if there is one. -> (image, alpha, mask, (x0, y0, w, h))"""
    a = photo(n, 2600)
    h0, w0 = a.shape[:2]
    k = min(H * haut / h0, W * 0.90 / w0)
    w, h = int(w0 * k), int(h0 * k)
    a = moins_rose(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA))
    pm = f"{D}/work/masques/{n}.png"
    m = cv2.resize(cv2.imread(pm, 0), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 if os.path.exists(pm) else None
    al = np.ones((h, w), np.float32)
    al[0, :] = al[-1, :] = al[:, 0] = al[:, -1] = 0
    dist = cv2.distanceTransform((al > 0).astype(np.uint8), cv2.DIST_L2, 5) / (H * 0.034)
    al = np.clip((dist + (_bruit(h, w, max(2, H // 12), 31) + 0.35 * _bruit(h, w, max(2, H // 45), 32)) * 2.0 - 0.50) / 0.05, 0, 1)
    al = cv2.GaussianBlur(al, (0, 0), 0.8)
    return a, al, m, ((W - w) // 2, int((H - h) * 0.46), w, h)


class Ombres:
    """shadow theater on the wall of a cave: the friends of the photo n first dance as shadows, by firelight (their cutout is used only as a silhouette);
    then the lamp rises and the whole photo appears at the same place, painted on the rock like a fresco with flaking plaster. ombre=0: the fresco alone; tourne = degrees of slow rotation"""

    def __init__(s, n, paroi="NA_IMG2376", pas=0.6, tr=None, fr=None, ombre=0.48, haut=0.92, tourne=0.0, cote=1):
        s.n, s.paroi, s.pas, s.tr, s.fr, s.ombre, s.haut, s.tourne, s.cote = n, paroi, pas, tr, fr, ombre, haut, tourne, cote

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        a, al, m, (x0, y0, w, h) = _fresque(s.n, W, H, s.haut)
        mur = _paroi(s.paroi, W, H)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        ph = (u < s.ombre) and m is not None
        feu = 1 + 0.06 * math.sin(t * 13.0) + 0.04 * math.sin(t * 29.0 + 1) + 0.03 * math.sin(t * 7.3)
        if ph:
            cx, cy = W * (0.5 - 0.32 * s.cote), H * 1.08  # the fire is at the bottom, out of frame
            L = np.clip(1.25 - np.hypot((x - cx) / W, (y - cy) / H) * 1.05, 0.25, 1.3) * feu
            o = mur * L[..., None] * np.array((0.82, 1.0, 1.16), np.float32) * 1.25
            k = min(1.0, (s.ombre - u) / 0.06)  # just before the lamp, the shadow comes to rest where the photo will be
            b = abs(math.sin(t / s.pas * math.pi))
            sc = 1 + 0.12 * lisse(k) * (1 + 0.05 * b)
            cis = 0.10 * lisse(k) * math.sin(t / s.pas * math.pi * 0.5) * s.cote
            px, py = x0 + w / 2, y0 + h
            M = np.float32([[sc, -cis * sc, px - sc * (w / 2) + cis * sc * h + W * 0.05 * s.cote * lisse(k)], [0, sc, py - sc * h - H * 0.03 * b * lisse(k)]])
            sh = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
            sh = cv2.GaussianBlur(sh, (0, 0), H / 320 * (1 + 2.5 * lisse(k)))
            sh2 = cv2.GaussianBlur(sh, (0, 0), H / 28)  # penumbra
            o = o * (1 - 0.86 * np.clip(sh * 1.1, 0, 1)[..., None]) * (1 - 0.18 * sh2[..., None])
            o = o * min(1.0, t / 0.5)
        else:
            e = lisse((u - s.ombre) / 0.08) if s.ombre > 0 else lisse(t / 0.6)
            L = np.clip(1.22 - np.hypot((x - W / 2) / W * 1.15, (y - H * 0.46) / H) * 1.25, 0.30, 1.15) * (1 + (feu - 1) * 0.35)
            o = mur * L[..., None] * 1.15
            ang = s.tourne * (1 - lisse(u))
            z = 1 + 0.035 * u
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, z)
            M[0, 2] += x0
            M[1, 2] += y0
            aw = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32)
            kw = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
            lis = np.clip(cv2.GaussianBlur(kw, (0, 0), H / 260) * 1.6 - kw, 0, 1)[..., None]  # rim of light plaster around the painting
            om = cv2.GaussianBlur(_decale(kw, H * 0.006, H * 0.008), (0, 0), H / 120)[..., None]
            o = o * (1 - 0.22 * om * (1 - kw[..., None]))
            o = o + (np.array((186, 212, 228), np.float32) - o) * 0.80 * lis * e
            vg = np.clip(1.10 - np.hypot((x - W / 2) / W * 1.0, (y - H * 0.46) / H) * 0.45, 0.80, 1.06)[..., None]
            o = o * (1 - kw[..., None] * e) + aw * vg * kw[..., None] * e
            if s.ombre > 0:
                fl = max(0.0, 1 - abs(u - s.ombre - 0.03) / 0.05)
                o = o + (255 - o) * 0.45 * fl
        o = np.clip(o, 0, 255).astype(np.uint8)
        return tablette(o, s.tr, s.fr, t, (s.ombre * d - t - 0.15) if s.ombre > 0 else d - t)


# ---------------------------------------------------------------- transition: the stone door
@functools.lru_cache(2)
def _meule(R):
    D2 = 2 * R + 8
    p = pierre(D2, D2, 17, R / 400).copy() * 0.88
    y, x = np.mgrid[0:D2, 0:D2].astype(np.float32)
    r = np.hypot(x - D2 / 2, y - D2 / 2)
    p *= (1 - 0.035 * np.sin(r / R * 60.0 + 6 * _bruit(D2, D2, max(4, R // 6), 71)) * (r < R * 0.96))[..., None]
    p *= (1 + 0.5 * _bruit(D2, D2, max(3, R // 14), 72) + 0.3 * _bruit(D2, D2, max(2, R // 50), 73))[..., None]  # circular tool marks
    p *= np.clip(1.05 - 0.30 * (r / R) ** 3, 0, 1.1)[..., None]
    p *= (1 - 0.75 * np.clip((R * 0.085 - r) / (R * 0.02) + 1, 0, 1))[..., None]  # the hole in the middle
    for k in range(5):  # a few marks to show that it is rolling
        an = k * 1.3 + 0.4
        cv2.circle(p, (int(D2 / 2 + R * 0.55 * math.cos(an)), int(D2 / 2 + R * 0.55 * math.sin(an))), int(R * 0.035), (70, 88, 104), -1, cv2.LINE_AA)
    al = np.clip((R - r) / 1.5, 0, 1)
    return np.clip(p, 0, 255), al


def meule(A, B, e):
    """the stone door of the underground city rolls across the screen: behind it, the new image"""
    H, W = A.shape[:2]
    R = int(H * 0.62)
    p, al = _meule(R)
    xc = -R + (W + 2 * R) * lisse(e)
    o = A.copy()
    c = int(max(0, min(W, xc)))
    o[:, :c] = B[:, :c]
    M = cv2.getRotationMatrix2D((p.shape[1] / 2, p.shape[0] / 2), -math.degrees(xc / R), 1.0)
    M[0, 2] += xc - p.shape[1] / 2
    M[1, 2] += H / 2 - p.shape[0] / 2
    pw = cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_LINEAR)
    aw = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    pw *= np.clip(1.08 - 0.35 * ((x - xc) / R + (y - H / 2) / R * 0.8 + 0.2).clip(0, 2), 0.5, 1.1)[..., None]  # lit from the top left
    om = cv2.GaussianBlur(_decale(aw, H * 0.03, H * 0.02), (0, 0), H / 40)
    o = o.astype(np.float32) * (1 - 0.55 * om * (1 - aw))[..., None]
    return np.clip(o * (1 - aw[..., None]) + pw * aw[..., None], 0, 255).astype(np.uint8)


engine.EXTRA.update(meule=meule)


# ---------------------------------------------------------------- face check
def visages_coupes(n, x0, y0, x1, y1, marge=(0.35, 0.55, 0.30)):
    """does the window (x0, y0, x1, y1), in fractions of the photo n, cut a face? A face entirely outside is not counted as cut. -> list of the cut faces"""
    profile = face_guard.Profile(left=marge[0], top=marge[1], right=1 + marge[0], bottom=1 + marge[2], min_area=0.0008, outside="face")
    return [[round(v, 2) for v in b] for b, _ in face_guard.cut_faces(n, (x0, y0, x1, y1), profile)]


def fenetre_de(n, W, H, z=1.0, ancre=None):
    """the window of the photo n shown by cad(n, W, H, z, ancre), in fractions of the photo"""
    r = IDX.get(n, {})
    a = photo(n, 400)
    h, w = a.shape[:2]
    cx, cy, zm = cadre(n, w / h)
    if ancre:
        cx, cy = ancre
    S = max(W / w, H / h) * z
    lw, lh = W / S / w, H / S / h
    x0 = min(max(cx - lw / 2, 0), 1 - lw)
    y0 = min(max(cy - lh / 2, 0), 1 - lh)
    return x0, y0, x0 + lw, y0 + lh


# ---------------------------------------------------------------- the engraved map
LIEUX = {
    "Güzelyurt": (38.277, 34.372, "d"),
    "Ihlara": (38.245, 34.303, "b"),
    "Selime": (38.303, 34.258, "g"),
    "Derinkuyu": (38.374, 34.735, "d"),
    "Mustafapaşa": (38.585, 34.897, "d"),
    "Ortahisar": (38.623, 34.865, "d"),
    "Uçhisar": (38.630, 34.806, "g"),
    "Çavuşin": (38.673, 34.840, "g"),
    "Sarıhan": (38.738, 34.905, "d"),
    "Avanos": (38.715, 34.847, "g"),
}
ROUTE = ["Güzelyurt", "Ihlara", "Selime", "Derinkuyu", "Mustafapaşa", "Ortahisar", "Uçhisar", "Çavuşin", "Sarıhan", "Avanos"]
FLEUVES = [
    [(38.84, 34.20), (38.80, 34.30), (38.76, 34.50), (38.74, 34.66), (38.725, 34.80), (38.715, 34.86), (38.74, 34.98), (38.78, 35.15), (38.80, 35.30)],
    [(38.17, 34.34), (38.20, 34.32), (38.245, 34.30), (38.28, 34.275), (38.31, 34.25), (38.36, 34.22), (38.42, 34.15)],
]
MONTS = [
    (38.127, 34.167, 0.085, 1.0),
    (38.10, 34.42, 0.06, 0.45),
    (38.08, 34.58, 0.07, 0.5),
    (38.50, 34.56, 0.05, 0.22),
    (38.45, 34.95, 0.05, 0.2),
    (38.62, 34.70, 0.03, 0.12),
    (38.33, 34.48, 0.03, 0.16),
]  # (lat, lon, width in degrees, height)
LAT0, LAT1, LONM = 38.02, 38.86, 34.62


def _xy(lat, lon, Wc, Hc):
    s = Hc / (LAT1 - LAT0)
    return Wc / 2 + (lon - LONM) * 0.783 * s, (LAT1 - lat) * s


@functools.lru_cache(2)
def _dalle(W, H):
    """the engraved slab, three times the size of the screen: relief of the mountains, river carved and painted blue, engraved names"""
    K = 3
    Wc, Hc = W * K, H * K
    q = Hc / 2160
    p = pierre(Hc, Wc, 23, q * 3).copy() * 1.03
    y, x = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
    s = Hc / (LAT1 - LAT0)
    hg = np.zeros((Hc, Wc), np.float32)
    for la, lo, lg, ht in MONTS:
        mx, my = _xy(la, lo, Wc, Hc)
        hg += ht * np.exp(-((x - mx) ** 2 + (y - my) ** 2) / (2 * (lg * s) ** 2))
    hg += 0.05 * (_bruit(Hc, Wc, int(120 * q), 41) + 0.5 * _bruit(Hc, Wc, int(40 * q), 42))
    gx = cv2.Sobel(hg, cv2.CV_32F, 1, 0, ksize=5) * (60 * q)
    gy = cv2.Sobel(hg, cv2.CV_32F, 0, 1, ksize=5) * (60 * q)
    p *= np.clip(1 + 0.55 * (gx + gy) * 0.5 / 16, 0.62, 1.30)[..., None]  # light at the top left
    fl = np.zeros((Hc, Wc), np.float32)
    for i, F in enumerate(FLEUVES):
        pts = np.int32([[c * 16 for c in _xy(la, lo, Wc, Hc)] for la, lo in F])
        cv2.polylines(fl, [pts], False, 1.0, int((13 if i == 0 else 8) * q), cv2.LINE_AA, 4)
    fl = cv2.GaussianBlur(fl, (0, 0), 1.5 * q)
    p = creuser(p, fl, -2.3, 4 * q, fond=0.80, omb=0.6, lum=0.3)
    p = p * (1 - 0.62 * fl[..., None]) + BLEU * 1.15 * 0.62 * fl[..., None]
    lac = np.zeros((Hc, Wc), np.float32)
    cv2.circle(lac, tuple(int(c) for c in _xy(38.34, 34.455, Wc, Hc)), int(11 * q), 1.0, -1, cv2.LINE_AA)
    p = creuser(p, lac, -2.3, 4 * q, fond=0.8, omb=0.6, lum=0.3)
    p = p * (1 - 0.62 * lac[..., None]) + BLEU * 1.15 * 0.62 * lac[..., None]
    c = np.zeros((Hc, Wc), np.float32)
    T = 0.0185

    def mot(c, txt, X, Y, cote, T, pol="lum", inter=0.06):
        lw = largeur(txt, pol, T, inter) * Hc
        if cote == "d":
            X0, Y0 = X + 22 * q, Y + T * Hc * 0.30
        elif cote == "g":
            X0, Y0 = X - 22 * q - lw, Y + T * Hc * 0.30
        elif cote == "b":
            X0, Y0 = X - lw / 2, Y + T * Hc * 1.25
        else:
            X0, Y0 = X - lw / 2, Y - T * Hc * 0.55
        return np.maximum(c, _texte(Wc, Hc, txt, X0 / Wc, Y0 / Hc, T, pol, inter, centre=False))

    for n, (la, lo, cote) in LIEUX.items():
        X, Y = _xy(la, lo, Wc, Hc)
        c = mot(c, maj(n), X, Y, cote, T)
        cv2.circle(c, (int(X), int(Y)), int(9 * q), 1.0, int(3 * q), cv2.LINE_AA)
    for txt, la, lo, T2, pol in (
        ("Hasan Dağı", 38.085, 34.167, 0.017, "roc_it"),
        ("Nar Gölü", 38.385, 34.455, 0.015, "roc_it"),
        ("Kızılırmak", 38.775, 34.60, 0.016, "roc_it"),
        ("Ihlara vadisi", 38.212, 34.34, 0.014, "roc_it"),
    ):
        X, Y = _xy(la, lo, Wc, Hc)
        c = mot(c, txt, X, Y, "b", T2, pol, 0.0)
    p = creuser(p, c, -2.3, 2.6 * q, fond=0.30, omb=0.8, lum=0.45)
    big = _texte(Wc, Hc, "KAPADOKYA", 0.5, 0.50, 0.085, "lum", 0.30)
    p = creuser(p, big * 0.5, -2.3, 3 * q, fond=0.72, omb=0.5, lum=0.3)
    p = np.clip(p, 0, 255).astype(np.uint8)
    return p, cv2.resize(p, (Wc // 2, Hc // 2), interpolation=cv2.INTER_AREA), cv2.resize(p, (W, H), interpolation=cv2.INTER_AREA)


class CarteGravee:
    """the route map is an engraved tuff slab: the camera slowly moves closer, the red line (the paint of the dovecotes) goes from stage to stage.
    etapes = (first, last) in ROUTE; vues = [(u, lat, lon, zoom)] where zoom 1 = the whole slab, 3 = closest"""

    def __init__(s, etapes=(0, 3), vues=((0, 38.44, 34.62, 1.0), (1, 38.30, 34.40, 2.6)), trace=(0.25, 0.9)):
        s.et, s.vues, s.trace = etapes, vues, trace

    def image(s, t, d, W, H, dessous=None):
        P3, P2, P1 = _dalle(W, H)
        Wc, Hc = W * 3, H * 3
        u = min(1.0, t / max(d, 0.1))
        V = s.vues
        i = max(0, min(len(V) - 2, sum(1 for v in V if v[0] <= u) - 1))
        f = lisse((u - V[i][0]) / max(1e-3, V[i + 1][0] - V[i][0]))
        la, lo = V[i][1] + (V[i + 1][1] - V[i][1]) * f, V[i][2] + (V[i + 1][2] - V[i][2]) * f
        z = math.exp(math.log(V[i][3]) + (math.log(V[i + 1][3]) - math.log(V[i][3])) * f)
        cx, cy = _xy(la, lo, Wc, Hc)
        k = z / 3  # scale slab -> screen
        cx = min(max(cx, W / 2 / k), Wc - W / 2 / k)
        cy = min(max(cy, H / 2 / k), Hc - H / 2 / k)
        src, ks = (P3, 1.0) if k > 0.62 else ((P2, 2.0) if k > 0.40 else (P1, 3.0))
        M = np.float32([[k * ks, 0, W / 2 - cx * k], [0, k * ks, H / 2 - cy * k]])
        o = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        pts = [np.array(_xy(LIEUX[n][0], LIEUX[n][1], Wc, Hc)) for n in ROUTE]
        ec = lambda p: (p - (cx, cy)) * k + (W / 2, H / 2)
        m = np.zeros((H, W), np.float32)
        ep = max(2, int(round(H / 720 * 4.5 * (0.6 + 0.4 * z / 3) * 1.6)))
        for j in range(s.et[0]):  # what has already been traveled
            cv2.line(m, tuple(np.int32(ec(pts[j]) * 16)), tuple(np.int32(ec(pts[j + 1]) * 16)), 1.0, ep, cv2.LINE_AA, 4)
        nb = s.et[1] - s.et[0]
        av = lisse((u - s.trace[0]) / (s.trace[1] - s.trace[0])) * nb if nb else 0
        L = [np.linalg.norm(pts[s.et[0] + j + 1] - pts[s.et[0] + j]) for j in range(nb)]
        tot = sum(L) * (av / nb if nb else 0)  # moves at constant speed along the line
        fait = s.et[0]
        for j in range(nb):
            a, b = pts[s.et[0] + j], pts[s.et[0] + j + 1]
            g = min(1.0, tot / L[j]) if tot > 0 else 0
            tot -= L[j]
            if g <= 0:
                break
            cv2.line(m, tuple(np.int32(ec(a) * 16)), tuple(np.int32(ec(a + (b - a) * g) * 16)), 1.0, ep, cv2.LINE_AA, 4)
            if g >= 1:
                fait = s.et[0] + j + 1
        for j in range(0, fait + 1):
            cv2.circle(m, tuple(np.int32(ec(pts[j]) * 16)), int(H / 720 * 7 * (0.5 + 0.5 * z / 3) * 16), 1.0, -1, cv2.LINE_AA, 4)
        m *= np.clip(0.86 + 1.2 * _bruit(H, W, max(2, H // 200), 51), 0.45, 1.0)  # paint laid on the stone, a little worn
        o = o.astype(np.float32)
        o = o * (1 - 0.88 * m[..., None]) + ROUGE * 1.05 * 0.88 * m[..., None]
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        o *= np.clip(1.12 - np.hypot((x - W * 0.35) / W, (y - H * 0.3) / H) * 0.42, 0.7, 1.1)[..., None]  # raking light coming from the top left
        return np.clip(o, 0, 255).astype(np.uint8)


class Galerie(Sequence):
    """Blender sequence of the dovecote (roc_galerie.py): the camera travels along the niches by lamplight and ends full frame on the last photo"""

    def __init__(s, nom, tr=None, fr=None, jusque=0.62):
        Sequence.__init__(s, nom)
        s.tr, s.fr, s.jusque = tr, fr, jusque

    def image(s, t, d, W, H, dessous=None):
        return tablette(Sequence.image(s, t, d, W, H).copy(), s.tr, s.fr, t - 0.6, s.jusque * d - t)


@functools.lru_cache(3)
def _large(n, H):
    a = photo(n, 5000)
    k = H / a.shape[0]
    return cv2.resize(a, (round(a.shape[1] * k), H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)


class Pano(Vue):
    """panorama (very wide photo): the camera travels along it over its full height, from x[0] to x[1]"""

    def __init__(s, n, tr=None, fr=None, x=(0.0, 1.0)):
        Vue.__init__(s, n, tr, fr)
        s.x = x

    def image(s, t, d, W, H, dessous=None):
        a = _large(s.n, H)
        u = engine._va(min(1.0, t / max(d, 0.1)))
        x = (a.shape[1] - W) * (s.x[0] + (s.x[1] - s.x[0]) * u)
        return tablette(vif(cv2.warpAffine(a, np.float32([[1, 0, -x], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR)), s.tr, s.fr, t, d - t)
