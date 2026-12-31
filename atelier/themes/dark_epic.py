"""saga.py: "Nordic tale" — dark, dramatic look (storm skies, silhouettes), runes and engraved capitals, narration in italics.
No snow added: only the real images. Each view: image(t, d, W, H, dessous=None) -> BGR image.
Views: Plein (full-frame photo that moves forward slowly, with optional narration lines and place name), Heros (the animal stands out from its softened, darkened setting), Recit (a few lines of the tale over the darkened landscape), Titre (the title: large runes, then the name in engraved capitals), Chap (chapter page: title with its runes above), tri (three or four vertical strips that drop into place, one per beat), Film (video clip, lightly stabilised, same look as the photos).
Transitions: luma (the light breaks through), brise (the ice shatters), aile (a black wing passes in front of the lens), noir (fade through black)."""

import cv2, numpy as np, functools, math, unicodedata
from atelier.core import engine
from atelier.core.engine import lisse, sort, ecrire, largeur, D
from atelier.core.photos import photo, vue, sujet, centre, coller, masque, cadre, _bruit, tache
from atelier.core.photos import _bruit

PALE = (232, 236, 240)
GLACE = (226, 196, 150)
engine.BANDES = 2.35  # BGR; very wide format
FUTHARK = dict(zip("abcdefghijklmnopqrstuvwxyz", "ᚨᛒᚲᛞᛖᚠᚷᚺᛁᛃᚲᛚᛗᚾᛟᛈᚲᚱᛊᛏᚢᚹᚹᛉᛁᛉ"))


def runes(s):
    """letter-by-letter transliteration into Elder Futhark"""
    s = "".join(c for c in unicodedata.normalize("NFD", s.lower()) if unicodedata.category(c) != "Mn")
    return "".join(FUTHARK.get(c, " ᛫ " if c == " " else "") for c in s)


@functools.lru_cache(4)
def _vig(W, H, f):
    x = np.linspace(-1, 1, W, dtype=np.float32)[None]
    y = np.linspace(-1, 1, H, dtype=np.float32)[:, None]
    return (1 - f * np.clip((x * x + y * y * 0.8) / 1.8, 0, 1) ** 1.25)[..., None]


def sombre(o, k=1.0):
    """storm sky: restrained colours, bluish shadows, dense image, very dark edges"""
    f = o.astype(np.float32) / 255
    g = f[..., 0:1] * 0.11 + f[..., 1:2] * 0.59 + f[..., 2:3] * 0.30
    f = g + (f - g) * (1 - 0.42 * k)
    f = np.clip(f, 0, 1) ** (1 + 0.30 * k)
    f = (f - 0.40) * (1 + 0.22 * k) + 0.40
    f += (1 - g) * np.array([0.045, 0.012, -0.022], np.float32) * k
    f *= _vig(o.shape[1], o.shape[0], round(0.25 + 0.50 * k, 2))
    return (np.clip(f, 0, 1) * 255).astype(np.uint8)


def mot(o, s, x, y, T, nom="lum", t=9.0, reste=9.0, inter=0.06, coul=PALE, pas=0.04, centre=False, ombre=0.5):
    return ecrire(o, s, x, y, T, nom, coul=coul, t=t, sortie=reste, inter=inter, centre=centre, pas=pas, ombre=ombre)


def losange(o, x, y, r, coul=GLACE):
    cv2.fillPoly(o, [np.int32([(x, y - r), (x + r, y), (x, y + r), (x - r, y)])], coul, cv2.LINE_AA)
    return o


def filet(o, cx, y, l, t, reste=9.0, coul=GLACE):
    H, W = o.shape[:2]
    e = sort(t / 0.8, 3) * min(1.0, max(0.0, reste / 0.3))
    if e <= 0:
        return o
    X, Y, L = cx * W, y * H, l * W * e / 2
    cv2.line(o, (int(X - L), int(Y)), (int(X + L), int(Y)), coul, max(1, int(0.0022 * H)), cv2.LINE_AA)
    losange(o, int(X), int(Y), int(0.009 * H), coul)
    for s in (-1, 1):
        losange(o, int(X + s * L), int(Y), int(0.004 * H), coul)
    return o


def dire(o, lignes, t, reste, y=0.780, T=0.066, ombre=0.78):
    """the narration: lines in italics, centred, one after the other"""
    for i, l in enumerate(lignes):
        o = mot(o, l, 0.5, y - (len(lignes) - 1 - i) * T * 1.22, T, "ital", t - 0.7 - i * 1.3, reste - 0.15, inter=0.02, pas=0.022, centre=True, ombre=ombre)
    return o


@functools.lru_cache(8)
def nuit(n, W, H, k=0.42):
    """page background: the landscape, blurred and very dark"""
    a = vue(photo(n, 1400), W // 6, H // 6, 0.5, 0.45, 1.08)
    a = cv2.GaussianBlur(a, (0, 0), 5)
    a = cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)
    return (sombre(a, 1.0) * k).astype(np.uint8)


def punch(t, pas):
    """small punch on each beat of the music"""
    return 0.30 * math.exp(-(((t - 0.25) % (pas * 4)) / 0.16)) if pas else 0.0  # softened: a single breath per bar, three times weaker, slower


def _aff(a, W, H, px, py, cx, cy, z):
    h, w = a.shape[:2]
    S = max(W / w, H / h) * z
    tx = min(0, max(W - S * w, px * W - S * cx * w))
    ty = min(0, max(H - S * h, py * H - S * cy * h))
    return S, tx, ty


class Plein:
    """full-frame photo that moves forward slowly. dit = lines of the narration; lieu = small place name at the bottom left; pas = duration of one beat (punch on the beats)"""

    def __init__(s, n, z=(1.0, 1.07), dit=None, lieu=None, ancre=None, pan=None, k=1.0, pas=None, eclat=0.0, serre=0.7, rayons=None, haut=False, tilt=None):
        s.haut = haut
        s.tilt = tilt
        s.n, s.z, s.dit, s.lieu, s.ancre, s.pan, s.k, s.pas, s.eclat, s.serre, s.ray = n, z, dit, lieu, ancre, pan, k, pas, eclat, serre, rayons

    def image(s, t, d, W, H, dessous=None):
        a = photo(s.n, int(max(W, H) * 1.5))
        u = min(1.0, t / max(d, 0.1))
        h, w = a.shape[:2]
        b = punch(t, s.pas)
        cx, cy, zm = cadre(s.n, w / h)
        my = int((H - W / engine.BANDES) / 2) if abs(W / H - 16 / 9) < 0.02 else 0
        if s.ancre:
            cx, cy = s.ancre
            zm = 9.0
        if s.tilt:
            o = vue(
                a, W, H, 0.5, s.tilt[0] + (s.tilt[1] - s.tilt[0]) * lisse(u), 1.0, max(0, my - 3)
            )  # vertical tilt: from the reflection up to the mountain, the whole height of the photo passes on screen
        elif s.pan or (s.pan is None and w / h > 2.6):
            p0, p1 = s.pan or (0.25, 0.75)
            o = vue(
                a, W, H, p0 + (p1 - p0) * lisse(u), 0.5, (1 - 2 * my / H) * 1.012 if my else 1.02, max(0, my - 3)
            )  # panorama: its whole height fits between the bands (reflections kept)
        else:
            z = s.z[0] + (s.z[1] - s.z[0]) * u + 0.012 * sort(t / 0.8, 3) + 0.010 * b
            o = vue(a, W, H, cx, cy, max(1.0, min(z, zm)), my)
        o = sombre(o, s.k)
        if s.eclat:
            o = engine.eclat(o, s.eclat * (0.55 + 0.45 * math.sin(t * 2.2) ** 2))
        if s.ray:
            o = engine.rayons(o, s.ray[0], s.ray[1], 0.55 * lisse(t / 1.5), t)
        if b > 0.02:
            o = cv2.convertScaleAbs(o, alpha=1 + 0.05 * b)
        re = d - t
        if s.dit:
            o = dire(o, s.dit, t, re, 0.26 + (len(s.dit) - 1) * 0.08 if s.haut else 0.780, ombre=0.35 if s.haut else 0.78)
        if s.lieu:
            o = mot(o, s.lieu, 0.045, 0.835, 0.036, "lum", t - 0.5, re - 0.1, inter=0.22, pas=0.02, ombre=0.5)
        return o


class Heros:
    """the animal stands out from its setting: setting softened and darkened, the animal moves forward slightly faster than it"""

    def __init__(s, n, nom=None, sous=None, dit=None, z=(1.02, 1.07), k=0.85, pas=None, cote="g", ancre=None, bas=False):
        s.bas = bas
        s.n, s.nom, s.sous, s.dit, s.z, s.k, s.pas, s.cote, s.ancre = n, nom, sous, dit, z, k, pas, cote, ancre

    def image(s, t, d, W, H, dessous=None):
        L = int(max(W, H) * 1.5)
        a = photo(s.n, L)
        f, m = _decor(s.n, L)
        u = min(1.0, t / max(d, 0.1))
        b = punch(t, s.pas)
        h, w = a.shape[:2]
        cx, cy, zm = cadre(s.n, w / h)
        z0, z1 = min(s.z[0], zm / 1.03), min(s.z[1], zm / 1.03)
        z0, z1 = max(1.0, z0), max(1.0, z1)
        if s.ancre:
            cx, cy = s.ancre
            z0, z1 = s.z
        zb = z0 + (z1 - z0) * u * 0.55
        zf = (z0 + (z1 - z0) * u + 0.010 * b) * 1.012
        px, py = 0.5, 0.5
        Sb, tx, ty = _aff(a, W, H, px, py, cx, cy, zb)
        o = cv2.warpAffine(f, np.float32([[Sb, 0, tx], [0, Sb, ty]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        Sf = Sb * zf / zb
        X, Y = Sb * cx * w + tx, Sb * cy * h + ty
        M = np.float32([[Sf, 0, X - Sf * cx * w], [0, Sf, Y - Sf * cy * h]])
        fg = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR)
        al = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
        o = sombre(engine.fondre(o, fg, al), s.k)
        re = d - t
        if b > 0.02:
            o = cv2.convertScaleAbs(o, alpha=1 + 0.05 * b)
        if s.nom:
            x = 0.050 if s.cote == "g" else 0.95 - largeur(s.nom, "lum", 0.080, 0.08) * H / W
            y = 0.49 if s.bas else 0.0
            o = mot(o, runes(s.nom), x + 0.002, 0.205 + y, 0.038 - 0.006 * bool(y), "rune", t - 0.4, re - 0.1, inter=0.10, coul=GLACE, pas=0.03)
            o = mot(o, s.nom, x, 0.300 + y - 0.02 * bool(y), 0.080 - 0.016 * bool(y), "lum", t - 0.6, re - 0.1, inter=0.08)
            if s.sous:
                o = mot(o, s.sous, x + 0.002, 0.360 + y - 0.035 * bool(y), 0.048 - 0.006 * bool(y), "ital", t - 1.0, re - 0.1, inter=0.03, pas=0.02)
        if s.dit:
            o = dire(o, s.dit, t, re)
        return o


@functools.lru_cache(6)
def _decor(n, L):
    a = photo(n, L)
    m = cv2.imread(f"{D}/work/masques/{n}.png", 0)
    m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = cv2.GaussianBlur(m, (0, 0), L / 2200)
    f = cv2.GaussianBlur(a, (0, 0), L / 520)
    return cv2.convertScaleAbs(f, alpha=0.80), m


class Recit:
    """a few lines of the tale over the darkened landscape"""

    def __init__(s, n, lignes, T=0.074):
        s.n, s.l, s.T = n, lignes, T

    def image(s, t, d, W, H, dessous=None):
        o = engine.zoomer(nuit(s.n, W, H), 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))
        re = d - t
        n = len(s.l)
        y0 = 0.5 - (n - 1) * s.T * 0.62
        for i, l in enumerate(s.l):
            o = mot(o, l, 0.5, y0 + i * s.T * 1.25 + 0.02, s.T, "ital", t - 0.5 - i * 1.2, re - 0.15, inter=0.02, pas=0.022, centre=True, ombre=0)
        return filet(o, 0.5, y0 + n * s.T * 1.25 + 0.005, 0.16, t - 0.6 - n * 1.2, re)


class Titre:
    """the title: large runes, then the name in engraved capitals"""

    def __init__(s, n, gros, fin="", ancre=(0.5, 0.45)):
        s.n, s.gros, s.fin, s.ancre = n, gros, fin, ancre

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        re = d - t
        o = sombre(vue(photo(s.n, int(W * 1.5)), W, H, s.ancre[0], s.ancre[1], 1.0 + 0.09 * u), 1.0)
        o = (o * (0.50 + 0.25 * lisse(t / 3))).astype(np.uint8)
        o = mot(o, runes(s.gros), 0.5, 0.420, 0.150, "rune", t - 0.6, re - 0.3, inter=0.16, coul=GLACE, pas=0.16, centre=True, ombre=0)
        o = filet(o, 0.5, 0.470, 0.30, t - 2.4, re)
        o = mot(o, s.gros, 0.5, 0.640, 0.135, "lum", t - 2.8, re - 0.3, inter=0.22, pas=0.09, centre=True, ombre=0)
        if s.fin:
            o = mot(o, s.fin, 0.5, 0.740, 0.056, "ital", t - 4.2, re - 0.3, inter=0.06, pas=0.025, centre=True, ombre=0)
        return o


class Chap:
    """chapter page: the chapter title (e.g. "Le dit du Renard"), with its runes above"""

    def __init__(s, n, titre, sous="", num=""):
        s.n, s.titre, s.sous, s.num = n, titre, sous, num

    def image(s, t, d, W, H, dessous=None):
        o = engine.zoomer(nuit(s.n, W, H, 0.5), 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))
        re = d - t
        o = mot(o, runes(s.titre), 0.5, 0.345, 0.048, "rune", t - 0.2, re - 0.1, inter=0.12, coul=GLACE, pas=0.03, centre=True, ombre=0)
        T = min(0.112, 0.112 * 0.84 / (largeur(s.titre, "lum", 0.112, 0.12) * H / W))
        o = mot(o, s.titre, 0.5, 0.545, T, "lum", t - 0.6, re - 0.1, inter=0.12, pas=0.05, centre=True, ombre=0)
        o = filet(o, 0.5, 0.610, 0.30, t - 1.2, re)
        if s.sous:
            o = mot(o, s.sous, 0.5, 0.700, 0.056, "ital", t - 1.5, re - 0.1, inter=0.03, pas=0.02, centre=True, ombre=0)
        return o


def tri(ns, pas, sens=("h", "b", "h", "b"), **k):
    """three or four vertical strips that drop into place, one per beat"""
    n = len(ns)
    return engine.Ecran([(Plein(nm, serre=1.0, pas=pas, **k), i / n, 0, 1 / n, 1, i * pas, sens[i]) for i, nm in enumerate(ns)], fond=(8, 6, 4), j=0.004)


# ---------- transitions
def luma(A, B, e):
    """the light breaks through: the bright areas of the new image arrive first"""
    g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(B, (B.shape[1] // 4, B.shape[0] // 4)), cv2.COLOR_BGR2GRAY), (0, 0), 3)
    g = cv2.resize(g, (B.shape[1], B.shape[0])).astype(np.float32) / 255
    m = np.clip((g - (1 - lisse(e) * 1.35) + 0.18) / 0.22, 0, 1)
    return coller(A.copy(), B, (m * 255).astype(np.uint8), 0, 0)


@functools.lru_cache(2)
def _cellules(W, H, n=30):
    r = np.random.default_rng(4)
    P = np.c_[r.uniform(0, W, n), r.uniform(0, H, n)]
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w]
    d = (xx[..., None] * 4 - P[:, 0]) ** 2 + (yy[..., None] * 4 - P[:, 1]) ** 2
    lab = cv2.resize(d.argmin(2).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    C = []
    for i in range(n):
        m = (lab == i).astype(np.uint8) * 255
        x, y, bw, bh = cv2.boundingRect(m)
        if bw:
            C.append((x, y, m[y : y + bh, x : x + bw].copy(), (P[i, 0] - W / 2) / W, (P[i, 1] - H / 2) / H, r.uniform(0.6, 1.4)))
    return C


def brise(A, B, e):
    """the ice shatters: the image bursts into pieces that spread apart and fall"""
    H, W = A.shape[:2]
    o = B.copy() if e > 0.10 else cv2.addWeighted(B, e / 0.10, np.full_like(B, 235), 1 - e / 0.10, 0)
    x = e**1.6
    for cx, cy, m, dx, dy, v in _cellules(W, H):
        h, w = m.shape
        al = max(0.0, 1 - x * 1.15 * v)
        if al <= 0:
            continue
        coller(
            o,
            A[cy : cy + h, cx : cx + w],
            cv2.convertScaleAbs(m, alpha=min(1.0, al * 1.6)),
            cx + int(dx * W * 1.1 * x * v),
            cy + int((dy * 0.9 * x + 0.55 * x * x) * H * v),
        )
    return o


def aile(A, B, e):
    """a black wing passes in front of the lens"""
    H, W = A.shape[:2]
    x = np.linspace(0, 1, W, dtype=np.float32)[None]
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    c = x * 0.8 + y * 0.28
    p = lisse(e) * 1.5 - 0.2
    m = np.clip((p - c) / 0.03, 0, 1)
    dk = np.exp(-(((c - p) / 0.16) ** 2))[..., None]
    o = coller(A.copy(), B, (m * 255).astype(np.uint8), 0, 0)
    return (o * (1 - 0.96 * dk)).astype(np.uint8)


def noir(A, B, e):
    return cv2.convertScaleAbs(A, alpha=1 - lisse(e * 2)) if e < 0.5 else cv2.convertScaleAbs(B, alpha=lisse(e * 2 - 1))


engine.EXTRA.update(luma=luma, brise=brise, aile=aile, noir=noir)

# ---------- videos
import os, subprocess
from atelier.core.photos import FICH

# names from before the translation, for montages that star-import this module
moteur = engine


class Film(engine.Video):
    """video clip (1080p), lightly stabilised, same look as the photos"""

    def __init__(s, n, debut, duree, vitesse=1.0, k=1.0, dit=None, haut=False, cy=0.5):
        s.n, s.debut, s.duree, s.vitesse, s.k, s.dit, s.haut, s.cy = n, debut, duree, vitesse, k, dit, haut, cy

    def dossier(s):
        return f"{D}/work/video/{s.n}_{s.debut:g}_{s.duree:g}"

    def prep(s):
        d = s.dossier()
        if os.path.exists(d + "/ok"):
            return
        os.makedirs(d, exist_ok=True)
        f = FICH[s.n]
        vf = ("yadif," if f.lower().endswith("mts") else "") + f"fps={engine.FPS},deshake=rx=32:ry=32,crop=iw*0.94:ih*0.94,scale=1920:-2"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-ss",
                str(s.debut),
                "-t",
                str(s.duree + 0.4),
                "-i",
                f"{D}/originaux/{f}",
                "-an",
                "-vf",
                vf,
                "-q:v",
                "2",
                d + "/%05d.jpg",
            ],
            check=True,
        )
        open(d + "/ok", "w").close()

    def image(s, t, d, W, H, dessous=None):
        i = int(t * s.vitesse * engine.FPS) + 1
        p = f"{s.dossier()}/{i:05d}.jpg"
        while not os.path.exists(p) and i > 1:
            i -= 1
            p = f"{s.dossier()}/{i:05d}.jpg"
        a = cv2.imread(p)
        o = sombre(
            vue(a, W, H, 0.5, s.cy, 1.0, int((H - W / engine.BANDES) / 2) if abs(W / H - 16 / 9) < 0.02 else 0), s.k
        )  # cy < .5: the image goes down under the bottom band to keep the heads
        if s.dit:
            o = dire(o, s.dit, t, d - t, 0.26 + (len(s.dit) - 1) * 0.08 if s.haut else 0.780)
        return o
