"""annapurna.py (Nepal): giant mountain. Views: Suite (3D scene prepared by suites.py), Vue (full-frame photo, slow drift), Haut (vertical photo travelled from bottom to top: the height), Cote (vertical photos side by side), Large (panorama), Profil (elevation profile of the trek), Mur (giant wall of photos: the camera pulls back from one photo to the whole wall, then dives into another).
Transitions: nuage (the mist passes), moulin (the photo turns on a large gilded cylinder). lieu(nom, altitude): the only text allowed."""

import cv2, numpy as np, functools, glob, json, math
from atelier import project
from atelier.core import photos
from atelier.core import engine
from atelier.core.engine import lisse, sort, D, FPS
from atelier.views import sequence

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
from PIL import Image, ImageDraw, ImageFont

DIN = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
CIN = project.A + "/fonts/Cinzel.ttf"


@functools.lru_cache(300)
def _mot(t, pol, T):
    f = ImageFont.truetype(pol, T)
    if pol == CIN:
        f.set_variation_by_axes([800])
    b = f.getbbox(t)
    im = Image.new("L", (b[2] + 8, int(T * 1.35)), 0)
    ImageDraw.Draw(im).text((4, 0), t, font=f, fill=255)
    return np.asarray(im)


def poser(o, t, x, y, T, coul=(255, 255, 255), al=1.0, ancre="g", pol=DIN):
    """sharp text with a soft shadow; x, y (top of the text) and T as fractions of the height/width; ancre (anchor) g = left, d = right, c = centre"""
    if al <= 0.004:
        return o
    H, W = o.shape[:2]
    m = _mot(t, pol, max(8, round(T * H)))
    h, w = m.shape
    X = int(x * W - (0 if ancre == "g" else w if ancre == "d" else w / 2))
    Y = int(y * H)
    q = int(T * H * 0.5) + 2
    x0, y0, x1, y1 = max(0, X - q), max(0, Y - q), min(W, X + w + q), min(H, Y + h + q)
    c = np.zeros((h + 2 * q, w + 2 * q), np.float32)
    c[q : q + h, q : q + w] = m / 255.0
    om = cv2.GaussianBlur(c, (0, 0), max(1.0, q * 0.32))
    c = c[y0 - Y + q : y1 - Y + q, x0 - X + q : x1 - X + q, None]
    om = om[y0 - Y + q : y1 - Y + q, x0 - X + q : x1 - X + q, None]
    r = o[y0:y1, x0:x1].astype(np.float32)
    r = r * (1 - np.clip(om * 1.5, 0, 0.72) * al)
    o[y0:y1, x0:x1] = (r * (1 - c * al) + np.float32(coul) * c * al + 0.5).astype(np.uint8)
    return o


def lieu(nom, alt=None, pol=DIN, coul=(255, 255, 255), cote="g"):
    """to pass as dessus=: the place name and its altitude, bottom left"""

    def f(o, t, reste):
        o = o if o.flags.writeable else o.copy()
        a = lisse((t - 0.35) / 0.5) * lisse(reste / 0.35)
        T = 0.085 if pol == DIN else 0.075
        w0 = sum(_mot(x, pol, max(8, round(T * o.shape[0]))).shape[1] for x in (nom, alt) if x) / o.shape[1] + 0.012
        x0 = 0.05 if cote == "g" else 0.95 - w0
        o = poser(o, nom, x0, 0.82, T, coul, a, "g", pol)
        if alt:
            w = _mot(nom, pol, max(8, round(T * o.shape[0]))).shape[1] / o.shape[1]
            o = poser(o, alt, x0 + w + 0.012, 0.82, T, (96, 208, 255), a, "g", pol)
        return o

    return f


def _suite(n):
    return sequence.frame_files(f"{D}/visuels/suites/{n}", "glob")


class Suite(sequence.FrameSequence):
    """frames computed beforehand in visuels/suites/<nom>/, played from the second `debut`; texte(image, seconds) draws over them"""

    root, listing, rounding, enlarge = "visuels/suites", "glob", "round", cv2.INTER_CUBIC

    def __init__(s, nom, debut=0.0, texte=None):
        s.nom, s.debut, s.texte = nom, debut, texte

    def fps(s):
        return FPS

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        a, _, _, x = s.frame(t, W, H, offset=s.debut)
        return s.texte(a, x / FPS) if s.texte else a


class Vue:
    """full frame; the camera drifts without ever cutting a face; sens (direction): avant (forward), arriere (backward), gauche (left), droite (right), monte (up)"""

    def __init__(s, n, sens="avant", cy=None, force=1.0):
        s.n, s.sens, s.cy, s.force = n, sens, cy, force

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        a = photos.photo(s.n, min(4896, int(W * 1.35)))
        cx, cy, zm = photos.cadre(s.n, a.shape[1] / a.shape[0])
        cy = s.cy if s.cy is not None else cy
        u = min(1.0, t / d)
        z1 = min(1.09, max(1.0, zm)) if s.sens in ("avant", "arriere") else min(1.07, max(1.0, zm))
        k = (z1 - 1) * s.force
        z = 1.002 + k * (u if s.sens != "arriere" else 1 - u) if s.sens in ("avant", "arriere") else 1.002 + k
        h, w = a.shape[:2]
        S = max(W / w, H / h) * z
        mx, my = S * w - W, S * h - H
        fx, fy = np.clip((cx * S * w - W / 2) / max(mx, 1e-6), 0, 1), np.clip((cy * S * h - H / 2) / max(my, 1e-6), 0, 1)
        q = (u - 0.5) * s.force
        if s.sens == "droite":
            fx = 0.5 + q
        if s.sens == "gauche":
            fx = 0.5 - q
        if s.sens == "monte":
            fy = np.clip(fy - q * 0.5, 0, 1)
        return cv2.warpAffine(
            a, np.float32([[S, 0, -fx * mx], [0, S, -fy * my]]), (W, H), flags=cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )


class Haut:
    """vertical photo at full width, travelled from bottom to top"""

    def __init__(s, n, y0=1.0, y1=0.0):
        s.n, s.y0, s.y1 = n, y0, y1

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        a = photos.photo(s.n, min(4896, int(W * 1.6)))
        h, w = a.shape[:2]
        S = W / w * 1.002
        u = t / d
        u = 0.35 * u + 0.65 * lisse(u)
        y = s.y0 + (s.y1 - s.y0) * u
        return cv2.warpAffine(
            a, np.float32([[S, 0, 0], [0, S, -y * (S * h - H)]]), (W, H), flags=cv2.INTER_LINEAR if S > 0.6 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
        )


class Cote:
    """whole vertical photos, side by side, rising one after the other"""

    def __init__(s, *ns, fond=(18, 16, 15), debut=0.0):
        s.ns, s.fond, s.debut = ns, fond, debut

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        t += s.debut
        o = np.empty((H, W, 3), np.uint8)
        f = cv2.resize(cv2.GaussianBlur(cv2.resize(photos.photo(s.ns[0], int(W * 0.7)), (160, 90)), (0, 0), 14), (W, H), interpolation=cv2.INTER_CUBIC)
        o[:] = (f * 0.38).astype(np.uint8)
        k = len(s.ns)
        g = 0.012 * W
        A = [photos.photo(n, int(H * 1.1)) for n in s.ns]
        r = [a.shape[1] / a.shape[0] for a in A]
        h = min(H * 0.94, (W * 0.97 - g * (k - 1)) / sum(r))
        X = (W - h * sum(r) - g * (k - 1)) / 2
        for i, (a, q) in enumerate(zip(A, r)):
            e = sort((t - 0.05 - 0.16 * i) / 0.8, 3)
            w = int(h * q)
            im = cv2.resize(a, (w, int(h)), interpolation=cv2.INTER_AREA)
            y = int((H - h) / 2 + (1 - e) * H * 0.98)
            y1 = min(H, y + int(h))
            if y1 > y:
                o[y:y1, int(X) : int(X) + w] = im[: y1 - y]
            X += w + g
        return o


class Large:
    """panorama: crossed slowly, at full height"""

    def __init__(s, n, sens=1, x0=0.0, x1=1.0):
        s.n, s.sens, s.x0, s.x1 = n, sens, x0, x1

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        a = photos.photo(s.n, int(H * 5))
        h, w = a.shape[:2]
        S = H / h * 1.01
        u = t / d
        u = 0.5 * u + 0.5 * lisse(u)
        u = u if s.sens > 0 else 1 - u
        return cv2.warpAffine(
            a,
            np.float32([[S, 0, -(s.x0 + (s.x1 - s.x0) * u) * (S * w - W)], [0, S, -(S * h - H) / 2]]),
            (W, H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


@functools.lru_cache(1)
def _coupe():
    T = json.load(open(project.DATA + "/annapurna/trace.json"))
    P = [p for j in T["jours"] for p in j["trace"]]
    P = np.array(P)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P[:, :2], axis=0).T))] / 1000
    L = {}
    for n, (x, y, z) in T["lieux"].items():
        i = int(np.hypot(P[:, 0] - x, P[:, 1] - y).argmin())
        L[n] = (s[i], P[i, 2])
    return s, cv2.GaussianBlur(P[:, 2].astype(np.float32)[None], (0, 0), 2)[0], L


class Profil:
    """the 80 km elevation profile: the line advances, the summit of Annapurna stays far above"""

    def __init__(s, fond, duree, noms):
        s.fond, s.duree, s.noms = fond, duree, noms

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        o = s.fond.image(t, d, W, H)
        o = cv2.convertScaleAbs(o, alpha=0.42)
        dk, z, L = _coupe()
        X = lambda k: (0.06 + 0.88 * k / dk[-1]) * W
        Y = lambda a: (0.90 - 0.72 * (a - 800) / 7300) * H
        u = lisse((t - 0.3) / (s.duree - 1.8))
        km = u * dk[-1]
        i = int(np.searchsorted(dk, km))
        a0 = lisse(t / 0.5)
        for al in (2000, 4000, 6000, 8000):
            c = o[int(Y(al))]
            c[int(0.06 * W) : int(0.94 * W)] = (c[int(0.06 * W) : int(0.94 * W)] * 0.7 + 60).astype(np.uint8)
            o = poser(o, f"{al:,}".replace(",", " "), 0.055, Y(al) / H - 0.018, 0.03, (200, 200, 200), a0, "d")
        if i > 2:
            pts = np.stack([X(dk[:i]), Y(z[:i])], 1)
            po = np.int32(np.r_[pts, [[pts[-1, 0], Y(800)], [pts[0, 0], Y(800)]]])
            m = o.copy()
            cv2.fillPoly(m, [po], (225, 222, 215), cv2.LINE_AA)
            o = cv2.addWeighted(m, 0.80, o, 0.20, 0)
            cv2.polylines(o, [np.int32(pts * 16)], False, (40, 40, 235), max(2, round(H / 170)), cv2.LINE_AA, 4)
            cv2.circle(o, tuple(int(v) for v in pts[-1]), round(H / 80), (40, 40, 235), -1, cv2.LINE_AA)
        for n, dy in s.noms:
            k, a = L[n]
            e = lisse((km - k) / 1.5)
            if e > 0:
                x, y = X(k), Y(a)
                cv2.line(o, (int(x), int(y - 0.012 * H)), (int(x), int(y - dy * H + 0.045 * H)), (255, 255, 255), max(1, H // 700), cv2.LINE_AA)
                o = poser(o, n.upper().replace("ANNAPURNA BASE CAMP", "CAMP DE BASE"), x / W, y / H - dy, 0.046, (255, 255, 255), e, "c")
        ys = int(Y(8091))
        o[ys - max(1, H // 500) : ys + max(1, H // 500), int(0.06 * W) : int(0.06 * W + 0.88 * W * a0)] = (40, 40, 235)
        o = poser(o, "ANNAPURNA  8 091 m", 0.065, ys / H + 0.012, 0.055, (70, 80, 255), a0)
        o = poser(o, f"{km:.0f} km", 0.94, 0.22, 0.13, (70, 80, 255), a0, "d")
        return o


@functools.lru_cache(4)
def _brouillard(W, H):
    r = np.random.default_rng(4)
    w, h = 640, 360
    n = np.zeros((h, w * 2), np.float32)
    for k in range(2, 8):
        s = 2**k
        n += (
            cv2.resize(r.random((max(2, h * s // 512 + 2), max(2, w * 2 * s // 512 + 2))).astype(np.float32), (w * 2, h), interpolation=cv2.INTER_CUBIC)
            / s**0.85
        )
    n -= n.min()
    return cv2.resize(n / n.max(), (W * 2, H), interpolation=cv2.INTER_CUBIC)


def nuage(A, B, e):
    H, W = A.shape[:2]
    f = _brouillard(W, H)[:, int(0.35 * W * e) : int(0.35 * W * e) + W]
    k = lisse(min(1, e * 2.3)) if e < 0.5 else lisse(min(1, (1 - e) * 2.3))
    m = np.clip((f - 1 + k * 1.75) / 0.45, 0, 1)[..., None]
    bl = np.float32((226, 214, 206)) * (0.70 + 0.34 * f[..., None])
    return np.clip((A if e < 0.5 else B) * (1 - m) + bl * m, 0, 255).astype(np.uint8)


def moulin(A, B, e):
    """both images are fixed on a cylinder with gold hoops that turns by a quarter turn"""
    H, W = A.shape[:2]
    u = lisse(e)
    c = math.sin(math.pi * e) ** 0.7
    th = u * math.pi * 0.56
    x = np.linspace(-1, 1, W, dtype=np.float32)
    R = 1.0 + 0.06 * c
    an = np.arcsin(np.clip(x / R, -1, 1))
    lar = math.pi / 2 * 0.97
    plat = x * math.pi / 4 * 1.0
    an = an * c + plat * (1 - c)

    def tir(I, dec):
        g = (an - dec) / (math.pi / 2) + 0.5
        return g

    g1, g2 = (an + th) / (math.pi / 2) + 0.5, (an + th - math.pi * 0.56) / (math.pi / 2) + 0.5
    y = np.linspace(-0.5, 0.5, H, dtype=np.float32)[:, None]
    bomb = 1 + 0.10 * c * (1 - np.sqrt(np.clip(1 - (x * 0.98) ** 2, 0, 1)))[None]
    my = ((y * bomb * (1 + 0.05 * c) + 0.5) * H).astype(np.float32)

    def lire(I, g):
        return cv2.remap(I, np.repeat((g * W).astype(np.float32)[None], H, 0), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)

    in1, in2 = (g1 >= 0) & (g1 <= 1), (g2 >= 0) & (g2 <= 1)
    o = np.zeros((H, W, 3), np.float32)
    br = np.float32((40, 120, 190)) * (0.55 + 0.45 * np.cos((an * 9)[None, :, None]) ** 2)
    o[:] = br
    if in1.any():
        o[:, in1] = lire(A, g1)[:, in1]
    if in2.any():
        o[:, in2] = lire(B, g2)[:, in2]
    o *= (1 - c * (1 - np.sqrt(np.clip(1 - (x * 0.97) ** 2, 0, 1))) * 0.85)[None, :, None]
    b = max(1, int(0.045 * H * c))
    for z in (slice(0, b), slice(H - b, H)):
        o[z] = (
            np.float32((45, 135, 205)) * (0.5 + 0.5 * np.sin(np.linspace(0, math.pi, b))[:, None, None]) * (1 - 0.5 * x**2)[None, :, None] if c > 0.02 else o[z]
        )
    return np.clip(o, 0, 255).astype(np.uint8)


engine.EXTRA.update(nuage=nuage, moulin=moulin)


class Mur:
    """giant wall of photos: it starts on one full-screen photo, the camera pulls back to the whole wall, then dives into another. noms = list ordered by rows of `col`; de, vers = indices (from, to)"""

    def __init__(s, noms, col, de, vers):
        s.noms, s.col, s.de, s.vers = noms, col, de, vers

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        T = 640
        h = 360
        g = 14
        m = _mur(tuple(s.noms), s.col, T, h, g)
        nl = len(s.noms) // s.col
        MW, MH = m.shape[1], m.shape[0]
        u = t / d
        c = lambda i: (g + (i % s.col) * (T + g) + T / 2, g + (i // s.col) * (h + g) + h / 2)
        z0 = W / T
        zf = max(W / MW, H / MH) * 1.0
        a, b = lisse(u / 0.46), lisse((u - 0.56) / 0.44)
        (x0, y0), (x1, y1) = c(s.de), c(s.vers)
        X, Y = MW / 2, MH / 2
        if u < 0.51:
            k = a
            z = z0 * (zf / z0) ** k
            q = (1 / z - 1 / z0) / (1 / zf - 1 / z0)
            x, y = x0 + (X - x0) * q, y0 + (Y - y0) * q
        else:
            z = zf * (z0 / zf) ** b
            q = (1 / z - 1 / zf) / (1 / z0 - 1 / zf)
            x, y = X + (x1 - X) * q, Y + (y1 - Y) * q
        o = cv2.warpAffine(
            m,
            np.float32([[z, 0, W / 2 - x * z], [0, z, H / 2 - y * z]]),
            (W, H),
            flags=cv2.INTER_AREA if z < 0.7 else cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        if z > 1.05:  # up close: the original photo, sharp, in place of its thumbnail
            i = s.de if u < 0.51 else s.vers
            cx, cy = c(i)
            p = _tuile(s.noms[i], min(3840, W), min(2160, W * 9 // 16))
            k = z * T / p.shape[1]
            M = np.float32([[k, 0, W / 2 + (cx - T / 2 - x) * z], [0, k, H / 2 + (cy - h / 2 - y) * z]])
            f = cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR)
            ma = cv2.warpAffine(np.full(p.shape[:2], 255, np.uint8), M, (W, H))
            w = (ma / 255.0 * min(1.0, (z - 1.05) / 0.3))[..., None]
            o = (o * (1 - w) + f * w).astype(np.uint8)
        return o


def _tuile(n, w, h):
    a = photos.photo(n, int(w * 1.2))
    cx, cy, _ = photos.cadre(n, a.shape[1] / a.shape[0])
    return photos.vue(a, w, h, cx, cy)


@functools.lru_cache(2)
def _mur(noms, col, T, h, g):
    nl = len(noms) // col
    m = np.empty((nl * (h + g) + g, col * (T + g) + g, 3), np.uint8)
    m[:] = (28, 62, 96)
    for i, n in enumerate(noms):
        y, x = g + (i // col) * (h + g), g + (i % col) * (T + g)
        m[y : y + h, x : x + T] = _tuile(n, T, h)
    return m
