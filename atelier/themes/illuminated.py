"""mini.py: « la miniature ottomane » ("the Ottoman miniature"; Cappadocia, version C). The film is a travel notebook illuminated in the Turkish manner.
Everything is drawn here, in code (no external image, no AI): paper, Iznik tiles (tulips, carnations, rosettes), kilims (hooked lozenges), nazar, gilded cartouches,
şemse (radiating medallion), and a map painted in the manner of Matrakçı Nasuh (scale-like hills, villages in three-quarter view, fairy chimneys, hot-air balloons).

Views:
- Plein: full-screen photo, place name on a paper label;
- Page: photos laid on an illuminated page;
- Titre: chapter page (Turkish cartouche + French translation);
- Carte: the painted map fills in, stage by stage;
- Medaillons: the girls, in illuminated round medallions;
- Semse: the guide's page, her portrait in a şemse;
- Frise: the friends parade between two kilims;
- Mur: wall of tiles that flip over to reveal the faces;
- Derviche: the ring of heads that turns.
Transitions: carreaux (the tiles flip over one by one), kilim (a kilim unrolls), page (the page turns), rideau (the red curtain), ebru (muted marbling, in small doses),
nazar (the blue eye opens on the next image)."""

import cv2, numpy as np, math, functools, os
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.image import enhance
from atelier.grading import enhance_cache
from atelier.text import casing
from atelier.views import full_frame
from atelier.core.engine import lisse, sort, ecrire, largeur
from atelier.core.photos import photo, vue, cadre, IDX, D
from atelier.themes.bright import Mosaique, Vrac, Coup, vif, debout

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
ameliorer = enhance

BRUT = set()  # photos that must not be enhanced


def _mieux(a, n):
    return enhance_cache.enhanced(a, n, f"{D}/work/mieux", BRUT)


photos.MIEUX = _mieux

CHAUD = {}  # photos taken in the shade, bluish: name -> (warming, gamma); (8, .85) warms and brightens a little
SOIR = {}  # flash photos whose skin tones turn pink-magenta: name -> strength of soir() (1 = full correction)


def soir(a, force=1.0):
    """evening flash photos: pink or magenta skin is brought back towards a flesh tone (less red, a little yellow), the blue shadows are warmed, the whole is slightly desaturated. Nothing is distorted: only the color changes."""
    lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, A, B = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
    w = np.clip((A - 7) / 9, 0, 1) * np.clip((46 - A) / 10, 0, 1) * np.clip((L - 60) / 40, 0, 1) * np.clip((A * 1.25 - B) / 8, 0, 1) * force
    w = cv2.GaussianBlur(w, (0, 0), max(1.0, a.shape[0] / 500))
    B2 = B + w * np.clip(A * 1.02 - B, 0, 26) * 0.78
    A2 = A * (1 - 0.30 * w)
    B2 = B2 + 3.5 * force * np.clip((150 - L) / 110, 0, 1)
    lab[..., 1] = A2 * 0.92 + 128
    lab[..., 2] = B2 * 0.92 + 128
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


_photo0 = photo


@functools.lru_cache(12)
def photo(n, L):
    """photo from the atelier; the evening photos listed in SOIR also get their skin tones corrected"""
    a = _photo0(n, L)
    if n in CHAUD:
        k, ga = CHAUD[n]
        lab = cv2.cvtColor(a, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] = 255 * (lab[..., 0] / 255) ** ga
        lab[..., 2] += k
        lab[..., 1] += k * 0.25
        a = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return soir(a, SOIR[n]) if n in SOIR else a


def C(h):
    """color "#rrggbb" -> (b, g, r)"""
    h = h.lstrip("#")
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


COBALT, TURQ, TOMATE, VERT, EMAIL = C("#1f3d8c"), C("#2e9a9c"), C("#bf4630"), C("#3f7d55"), C("#f3efe3")
OR, OR_CLAIR, OR_SOMBRE, ENCRE, PAPIER = C("#c39a3c"), C("#ecd58a"), C("#8a6420"), C("#2a1c12"), C("#eee2c4")
GARANCE, INDIGO, OCRE, IVOIRE, BRUN, OLIVE = C("#9a3226"), C("#27365c"), C("#c88f3e"), C("#e8dbbd"), C("#3a2618"), C("#6f7443")


maj = casing.turkish_upper


# ---------------------------------------------------------------- drawing tools
def poly(o, pts, coul):
    cv2.fillPoly(o, [np.int32(np.round(np.asarray(pts, np.float64) * 16))], coul, cv2.LINE_AA, 4)


def trait(o, pts, coul, ep=1.0, ferme=False):
    cv2.polylines(o, [np.int32(np.round(np.asarray(pts, np.float64) * 16))], ferme, coul, max(1, int(round(ep))), cv2.LINE_AA, 4)


def rond(o, x, y, r, coul, ep=-1):
    cv2.circle(o, (int(round(x * 16)), int(round(y * 16))), max(1, int(round(r * 16))), coul, ep if ep < 0 else max(1, int(round(ep))), cv2.LINE_AA, 4)


def ovale(o, x, y, rx, ry, coul, ang=0.0, ep=-1, a0=0, a1=360):
    cv2.ellipse(
        o,
        (int(round(x * 16)), int(round(y * 16))),
        (max(1, int(round(rx * 16))), max(1, int(round(ry * 16)))),
        ang,
        a0,
        a1,
        coul,
        ep if ep < 0 else max(1, int(round(ep))),
        cv2.LINE_AA,
        4,
    )


def bez(p0, p1, p2, n=14):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(p0, float) + 2 * t * (1 - t) * np.asarray(p1, float) + t * t * np.asarray(p2, float)


def lisser(pts, n=8, ferme=True):
    """Catmull-Rom curve through the points"""
    p = np.asarray(pts, float)
    q = np.vstack([p[-1:], p, p[:2]]) if ferme else np.vstack([p[:1], p, p[-1:], p[-1:]])
    o = []
    for i in range(len(p) if ferme else len(p) - 1):
        a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            o.append(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t**3))
    if not ferme:
        o.append(p[-1])
    return np.array(o)


def lame(p0, p1, p2, larg, n=16, dents=0, pointe=0.8):
    """blade-shaped leaf along a curve (tulip petal, saz leaf); dents = serrated leaf"""
    s = bez(p0, p1, p2, n)
    d = np.gradient(s, axis=0)
    nn = np.stack([-d[:, 1], d[:, 0]], 1)
    nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
    t = np.linspace(0, 1, n)
    w = larg * np.sin(np.pi * t**pointe) ** 0.8
    if dents:
        w = w * (1 + 0.28 * np.abs(np.sin(t * np.pi * dents)))
    return np.vstack([s + nn * w[:, None], (s - nn * w[:, None])[::-1]])


def place(pts, x, y, s, ang=0.0):
    """points in local units (y upwards) -> pixels: scale s, rotation ang (degrees, 0 = upwards)"""
    a = math.radians(ang)
    p = np.asarray(pts, float)
    return np.stack([x + s * (p[:, 0] * math.cos(a) + p[:, 1] * math.sin(a)), y - s * (-p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a))], 1)


def bruit(W, H, k, g=0):
    r = np.random.default_rng(g)
    return cv2.resize(r.random((max(2, H // k + 2), max(2, W // k + 2)), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) - 0.5


def pil_texte(o, s, x, y, T, nom="lum", coul=ENCRE, ancre="mm", inter=0.0, halo=None, alpha=1.0):
    """text placed all at once (map, labels); x, y in pixels, T font height in pixels; halo = light color around the letters"""
    f = engine.police(nom, max(4, int(round(T))))
    av = [f.getlength(c) + inter * T for c in s]
    L = sum(av) - inter * T
    x0 = x - (L / 2 if ancre[0] == "m" else (L if ancre[0] == "r" else 0))
    m = int(T * 0.9) + 6
    X0, Y0, X1, Y1 = int(x0) - m, int(y - T) - m, int(x0 + L) + m, int(y + T) + m
    H, W = o.shape[:2]
    X0c, Y0c, X1c, Y1c = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
    if X1c <= X0c or Y1c <= Y0c:
        return o
    from PIL import Image, ImageDraw

    im = Image.new("L", (X1 - X0, Y1 - Y0), 0)
    dr = ImageDraw.Draw(im)
    xx = x0 - X0
    for c, a in zip(s, av):
        dr.text((xx, y - Y0), c, 255, font=f, anchor="ls" if ancre[1] == "s" else "lm")
        xx += a
    k = np.asarray(im, np.float32)[Y0c - Y0 : Y1c - Y0, X0c - X0 : X1c - X0] / 255 * alpha
    r = o[Y0c:Y1c, X0c:X1c].astype(np.float32)
    if halo is not None:
        hk = np.clip(cv2.GaussianBlur(k, (0, 0), max(1.2, T * 0.10)) * 2.6, 0, 1)[..., None] * 0.82
        r = r * (1 - hk) + np.array(halo, np.float32) * hk
    r = r * (1 - k[..., None]) + np.array(coul, np.float32) * k[..., None]
    o[Y0c:Y1c, X0c:X1c] = np.clip(r, 0, 255).astype(np.uint8)
    return o


def larg_px(s, T, nom="lum", inter=0.0):
    f = engine.police(nom, max(4, int(round(T))))
    return sum(f.getlength(c) for c in s) + inter * T * (len(s) - 1)


# ---------------------------------------------------------------- paper, gold
@functools.lru_cache(6)
def papier(W, H, g=1):
    """grained cream paper: pale clouds, fibers, slightly warmer edges"""
    o = np.empty((H, W, 3), np.float32)
    o[:] = PAPIER
    n = bruit(W, H, max(8, H // 5), g) * 0.07 + bruit(W, H, max(4, H // 28), g + 1) * 0.045 + bruit(W, H, 2, g + 2) * 0.035
    r = np.random.default_rng(g + 3)
    f = np.zeros((H, W), np.float32)
    for _ in range(int(260 * W * H / (1280 * 720)) if W * H < 4e6 else 700):
        x, y, a, l = r.uniform(0, W), r.uniform(0, H), r.uniform(0, math.pi), r.uniform(0.006, 0.022) * H
        cv2.line(f, (int(x), int(y)), (int(x + l * math.cos(a)), int(y + l * math.sin(a))), float(r.uniform(-0.05, 0.035)), 1, cv2.LINE_AA)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bord = np.clip(np.minimum(np.minimum(xx, W - xx), np.minimum(yy, H - yy)) / (H * 0.16), 0, 1)
    o *= (1 + n + f)[..., None]
    o *= (0.90 + 0.10 * bord**0.7)[..., None] * np.array((0.985, 1.0, 1.0), np.float32)
    return np.clip(o, 0, 255).astype(np.uint8)


def dorer(o, m, g=4):
    """fills the mask m (0-1) with gold: flat golden ochre, cloudy highlights and shadows, a small sparkle"""
    H, W = o.shape[:2]
    n = bruit(W, H, max(3, H // 14), g) * 0.55 + bruit(W, H, max(2, H // 240), g + 1) * 0.30
    c = np.array(OR, np.float32) * (1 + 0.30 * n[..., None])
    hi = np.clip((n - 0.12) / 0.2, 0, 1)[..., None] * 0.75
    c = c * (1 - hi) + np.array(OR_CLAIR, np.float32) * hi
    m = m[..., None] if m.ndim == 2 else m
    return np.clip(o * (1 - m) + c * m, 0, 255).astype(np.uint8)


def vernir(a, g=7, force=1.0):
    """makes a flat-color drawing look more "painted": uneven pigment, grain, slight softening of the edges"""
    H, W = a.shape[:2]
    n = bruit(W, H, max(3, H // 30), g) * 0.10 + bruit(W, H, 2, g + 1) * 0.06
    f = cv2.GaussianBlur(a, (0, 0), 0.55).astype(np.float32)
    lum = f.mean(2, keepdims=True) / 255
    return np.clip(f * (1 + force * n[..., None] * (1.25 - lum)), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- Iznik flowers
def tulipe(o, x, y, s, ang=0.0, coul=TOMATE, bord=COBALT):
    """Iznik tulip: three blade-shaped petals, the two outer ones spread apart; s = height"""
    P = [
        lame((0, 0.02), (-0.46, 0.40), (-0.30, 1.0), 0.15, pointe=0.62),
        lame((0, 0.02), (0.46, 0.40), (0.30, 1.0), 0.15, pointe=0.62),
        lame((0, 0.0), (0, 0.5), (0, 1.06), 0.19, pointe=0.7),
    ]
    for p in P:
        poly(o, place(p, x, y, s, ang), coul)
    for p in P:
        trait(o, place(p, x, y, s, ang), bord, max(1.0, s * 0.028), True)
    trait(o, place(bez((0, 0.16), (0, 0.4), (0, 0.78)), x, y, s, ang), EMAIL, max(1.0, s * 0.03))
    for sg in (-1, 1):
        poly(o, place(lame((0, 0.0), (sg * 0.16, 0.02), (sg * 0.24, 0.22), 0.055), x, y, s, ang), VERT)


def oeillet(o, x, y, s, ang=0.0, coul=TOMATE, bord=COBALT):
    """Iznik carnation: fan of serrated petals on a green calyx"""
    for a in (-56, -28, 0, 28, 56):
        r = math.radians(a)
        c = (math.sin(r), math.cos(r))
        b = (0.05 * c[0], 0.22 + 0.05 * c[1])
        e = 14
        p = [b] + [
            (
                b[0] + (0.70 + (0.10 if k % 2 else 0)) * math.sin(r + math.radians(-e + 2 * e * k / 4)),
                b[1] + (0.70 + (0.10 if k % 2 else 0)) * math.cos(r + math.radians(-e + 2 * e * k / 4)),
            )
            for k in range(5)
        ]
        poly(o, place(p, x, y, s, ang), coul)
        trait(o, place(p, x, y, s, ang), bord, max(1.0, s * 0.022), True)
    p = lame((0, -0.02), (0, 0.15), (0, 0.36), 0.12, pointe=1.0)
    poly(o, place(p, x, y, s, ang), VERT)
    trait(o, place(p, x, y, s, ang), bord, max(1.0, s * 0.022), True)


def rosette(o, x, y, r, n=8, coul=COBALT, coeur=TOMATE, bord=None, ang=0.0):
    for k in range(n):
        a = ang + 360 * k / n
        p = lame((0, 0.22), (0, 0.6), (0, 1.0), 0.30, pointe=1.25)
        poly(o, place(p, x, y, r, a), coul)
        if bord is not None:
            trait(o, place(p, x, y, r, a), bord, max(1.0, r * 0.035), True)
    rond(o, x, y, r * 0.30, EMAIL)
    rond(o, x, y, r * 0.20, coeur)


def saz(o, p0, p1, p2, larg, coul=VERT, bord=COBALT, dents=5):
    p = lame(p0, p1, p2, larg, n=26, dents=dents, pointe=0.75)
    poly(o, p, coul)
    if bord is not None:
        trait(o, p, bord, max(1.0, larg * 0.12), True)


def _email(W, H, g=3):
    o = np.empty((H, W, 3), np.float32)
    o[:] = EMAIL
    o *= (1 + bruit(W, H, max(4, H // 3), g) * 0.035)[..., None]
    return o.astype(np.uint8)


@functools.lru_cache(8)
def carreau(S, g=0):
    """an Iznik tile of S pixels: cobalt rosette in the center, four red tulips towards the corners, saz leaves, quarter turquoise rosettes in the corners (they close up from tile to tile)"""
    q = 3 if S < 400 else 2
    s = S * q
    o = _email(s, s, 3 + g)
    for cx, cy in ((0, 0), (s, 0), (0, s), (s, s)):
        rosette(o, cx, cy, s * 0.20, 8, TURQ, COBALT, COBALT, 22.5)
    for cx, cy in ((s / 2, 0), (s / 2, s), (0, s / 2), (s, s / 2)):
        rond(o, cx, cy, s * 0.055, COBALT)
        rond(o, cx, cy, s * 0.028, EMAIL)
    c = s / 2
    for k in range(4):
        a = 45 + 90 * k
        r = math.radians(a)
        dx, dy = math.sin(r), -math.cos(r)
        trait(o, [(c + dx * s * 0.10, c + dy * s * 0.10), (c + dx * s * 0.23, c + dy * s * 0.23)], VERT, s * 0.016)
        tulipe(o, c + dx * s * 0.20, c + dy * s * 0.20, s * 0.22, a)
        r2 = math.radians(90 * k)
        ex, ey = math.sin(r2), -math.cos(r2)
        for sg in (-1, 1):
            px, py = -ey * sg, ex * sg
            saz(
                o,
                (c + ex * s * 0.10, c + ey * s * 0.10),
                (c + ex * s * 0.27 + px * s * 0.02, c + ey * s * 0.27 + py * s * 0.02),
                (c + ex * s * 0.36 + px * s * 0.13, c + ey * s * 0.36 + py * s * 0.13),
                s * 0.034,
                TURQ if g % 2 else VERT,
            )
    rosette(o, c, c, s * 0.135, 8, COBALT, TOMATE, None, 0)
    o = cv2.resize(o, (S, S), interpolation=cv2.INTER_AREA)
    o = vernir(o, 11 + g, 0.8)
    e = max(1, S // 90)
    cv2.rectangle(o, (0, 0), (S - 1, S - 1), C("#b9ae96"), e)
    return o


@functools.lru_cache(16)
def frise_iznik(L, h, g=0):
    """tile band of length L and height h: wavy stem, alternating tulips and carnations, cobalt and turquoise rules"""
    q = 3
    hh = h * q
    n = max(2, int(round(L / (h * 1.55))))
    LL = L * q
    pas = LL / n
    o = _email(LL, hh, 5 + g)
    xs = np.linspace(0, LL, n * 24 + 1)
    ys = hh / 2 + np.sin(xs / pas * math.pi) * hh * 0.13
    trait(o, np.stack([xs, ys], 1), VERT, hh * 0.035)
    for k in range(n):
        x = (k + 0.5) * pas
        haut = k % 2 == 0
        y = hh / 2 + (hh * 0.13 if not haut else -hh * 0.13) * -1
        sg = -1 if haut else 1
        yb = hh / 2 - sg * hh * 0.12
        if (k // 2 + g) % 2 == 0 or not haut:
            (tulipe if haut else oeillet)(
                o,
                x,
                yb - sg * hh * 0.0,
                hh * 0.46,
                0 if sg < 0 else 180,
                TOMATE if haut else (COBALT if (k // 2) % 2 else TOMATE),
                COBALT if haut or (k // 2) % 2 == 0 else TURQ,
            )
        else:
            rosette(o, x, hh / 2 - sg * hh * -0.02 - hh * 0.16, hh * 0.20, 8, COBALT, TOMATE)
        for d in (-1, 1):
            saz(
                o,
                (x + d * pas * 0.16, hh / 2 - sg * hh * 0.02),
                (x + d * pas * 0.30, hh / 2 + sg * hh * 0.26),
                (x + d * pas * 0.44, hh / 2 + sg * hh * 0.12),
                hh * 0.05,
                TURQ,
                None,
                0,
            )
    e = max(q, int(hh * 0.055))
    for y0, c in ((0, COBALT), (hh - e, COBALT)):
        o[y0 : y0 + e] = c
    o[e : e + max(1, e // 2)] = TURQ
    o[hh - e - max(1, e // 2) : hh - e] = TURQ
    o = cv2.resize(o, (L, h), interpolation=cv2.INTER_AREA)
    return vernir(o, 21 + g, 0.7)


@functools.lru_cache(16)
def coin_iznik(h, g=0):
    q = 3
    s = h * q
    o = _email(s, s, 9)
    o[:] = COBALT
    rond(o, s / 2, s / 2, s * 0.40, EMAIL)
    rosette(o, s / 2, s / 2, s * 0.36, 8, TOMATE, TURQ, COBALT)
    return vernir(cv2.resize(o, (h, h), interpolation=cv2.INTER_AREA), 5, 0.7)


# ---------------------------------------------------------------- kilim
KILIM = [OCRE, GARANCE, INDIGO, IVOIRE, BRUN, OLIVE]  # indices 0..5


def _losange(n, fond=1, g=0):
    """a kilim motif on an n x n grid: stepped lozenge with nested colors, hooks (ram's horns) at the four tips, small lozenges in the corners"""
    a = np.full((n, n), fond, np.uint8)
    c = n // 2
    R = c - 3
    pal = [(3, 4), (0, 2), (2, 3), (1, 0)][g % 4]
    for y in range(n):
        for x in range(n):
            dx, dy = abs(x - c), abs(y - c)
            d = dx + dy
            if d <= R:
                a[y, x] = 4 if d == R else (pal[0] if d >= R - 2 else (pal[1] if d >= R - 5 else (3 if d >= 2 else 1)))
            if (dx == R + 2 - dy and dx > 0 and dy > 0 and (dx % 3 == 1)) and d <= R + 2:
                a[y, x] = 4
            for ox, oy in ((0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1)):
                e = abs(x - ox) + abs(y - oy)
                if e <= 2:
                    a[y, x] = 3 if e < 2 else 4
    for sx, sy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
        bx, by = c + sx * R, c + sy * R
        for k, (u, v) in enumerate(((1, 0), (2, 0), (2, 1), (2, 2), (1, 2))):
            for m in (-1, 1):
                x, y = (bx + sx * u + m * v * (1 if sx == 0 else 0), by + sy * u + m * v * (1 if sy == 0 else 0)) if True else (0, 0)
                if 0 <= x < n and 0 <= y < n:
                    a[y, x] = 4
    return a


@functools.lru_cache(8)
def kilim(L, h, g=0, rangs=1):
    """kilim band of L x h pixels: field of hooked lozenges between two sawtooth selvedges; weave (weft ribs), uneven dye (abrash)"""
    n = 17
    bord = 4
    cells_h = n * rangs + 2 * bord
    k = max(1, h / cells_h)
    cells_w = int(math.ceil(L / k)) + n
    a = np.full((cells_h, cells_w), 1, np.uint8)
    for x in range(cells_w):
        ph = x % 6
        t = ph if ph < 3 else 5 - ph
        for j in range(3):
            v = 3 if j <= t else 2
            a[1 + j, x] = v
            a[cells_h - 2 - j, x] = v
        a[0, x] = a[cells_h - 1, x] = 4
    for r in range(rangs):
        for i in range(cells_w // n + 1):
            m = _losange(n, [1, 2, 1, 5][(i + r + g) % 4] if (i + r) % 2 else 1, i + r + g)
            w = min(n, cells_w - i * n)
            a[bord + r * n : bord + (r + 1) * n, i * n : i * n + w] = m[:, :w]
    img = np.array(KILIM, np.uint8)[a]
    img = cv2.resize(img, (int(round(cells_w * k)), h), interpolation=cv2.INTER_NEAREST)[:, :L].astype(np.float32)
    H_, W_ = img.shape[:2]
    yy = np.arange(H_, dtype=np.float32)[:, None]
    cote = 1 + 0.05 * np.sin(yy * (2 * math.pi / max(2.0, k / 1.5)))
    ab = 1 + 0.10 * cv2.resize(
        np.random.default_rng(g + 2).random((max(2, H_ // max(2, int(k * 2))), 1), dtype=np.float32) - 0.5, (1, H_), interpolation=cv2.INTER_LINEAR
    )
    img *= (cote * ab)[..., None]
    img *= (1 + bruit(W_, H_, 2, g + 5) * 0.12 + bruit(W_, H_, max(3, int(k * 5)), g + 6) * 0.08)[..., None]
    img = cv2.GaussianBlur(img, (0, 0), max(0.4, k * 0.10))
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- nazar, cartouche, şemse
def nazar(o, x, y, r):
    """the blue glass eye: cobalt, white, light blue, pupil; a highlight"""
    rond(o, x, y, r, C("#16307c"))
    rond(o, x + r * 0.03, y + r * 0.04, r * 0.60, C("#f4f4ee"))
    rond(o, x + r * 0.05, y + r * 0.05, r * 0.40, C("#56b4dc"))
    rond(o, x + r * 0.06, y + r * 0.06, r * 0.19, C("#10141e"))
    ovale(o, x - r * 0.42, y - r * 0.52, r * 0.26, r * 0.11, C("#7f9ad8"), -38)


def forme_cartouche(x0, y0, x1, y1, n=10):
    """outline of an Ottoman cartouche: rectangle whose two ends finish in a brace shape (point in the middle, two lobes)"""
    h = y1 - y0
    cy = (y0 + y1) / 2
    r = h * 0.5
    D_ = []
    for sg, xb in ((1, x1), (-1, x0)):
        pts = [
            (xb - sg * r * 0.95, y0),
            (xb - sg * r * 0.55, y0),
            (xb - sg * r * 0.40, y0 + h * 0.16),
            (xb - sg * r * 0.12, y0 + h * 0.20),
            (xb - sg * r * 0.02, y0 + h * 0.36),
            (xb + sg * r * 0.30, cy),
            (xb - sg * r * 0.02, y1 - h * 0.36),
            (xb - sg * r * 0.12, y1 - h * 0.20),
            (xb - sg * r * 0.40, y1 - h * 0.16),
            (xb - sg * r * 0.55, y1),
            (xb - sg * r * 0.95, y1),
        ]
        c = lisser(pts, n, False)
        D_.append(c if sg > 0 else c[::-1])
    return np.vstack([D_[0], D_[1]])


def cartouche(o, x0, y0, x1, y1, fond=None, ep=None, g=3):
    """draws a cartouche: light paper background, gilded border between two ink rules, inner cobalt rule"""
    H, W = o.shape[:2]
    ep = ep or max(2.0, (y1 - y0) * 0.055)
    f = forme_cartouche(x0, y0, x1, y1)
    m = np.zeros((H, W), np.uint8)
    poly(m, f, 255)
    mi = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(ep * 2) | 1, int(ep * 2) | 1)))
    sh = cv2.GaussianBlur(np.roll(np.roll(m, int(ep * 0.8), 0), int(ep * 0.5), 1), (0, 0), ep * 1.2).astype(np.float32)[..., None] / 255
    o = (o * (1 - 0.30 * sh)).astype(np.uint8)
    o = dorer(o, m.astype(np.float32) / 255, g)
    c = np.array(fond if fond is not None else C("#f6eed8"), np.float32)
    k = (mi.astype(np.float32) / 255)[..., None]
    o = (o * (1 - k) + c * (1 + bruit(W, H, 3, g)[..., None] * 0.05) * k).astype(np.uint8)
    cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cn, -1, OR_SOMBRE, max(1, int(ep * 0.22)), cv2.LINE_AA)
    cn, _ = cv2.findContours(mi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cn, -1, OR_SOMBRE, max(1, int(ep * 0.22)), cv2.LINE_AA)
    mj = cv2.erode(mi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(ep * 1.3) | 1, int(ep * 1.3) | 1)))
    cn, _ = cv2.findContours(mj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cn, -1, COBALT, max(1, int(ep * 0.16)), cv2.LINE_AA)
    return o


def semse(o, x, y, r, lobes=20, g=2):
    """şemse: the sun medallion of illuminated books. Scalloped gold crown, cobalt ring strewn with gold dots, fine rays all around; the inside (radius r) stays free for a portrait"""
    H, W = o.shape[:2]
    R = r * 1.30
    for k in range(lobes * 2):
        a = 2 * math.pi * k / (lobes * 2)
        l = R * (1.36 if k % 2 == 0 else 1.20)
        trait(
            o, [(x + R * math.cos(a), y + R * math.sin(a)), (x + l * math.cos(a), y + l * math.sin(a))], COBALT if k % 2 == 0 else TOMATE, max(1.0, r * 0.010)
        )
        if k % 2 == 0:
            rond(o, x + (l + r * 0.03) * math.cos(a), y + (l + r * 0.03) * math.sin(a), r * 0.018, COBALT)
    t = np.linspace(0, 2 * math.pi, lobes * 24, endpoint=False)
    rr = R * (1 + 0.045 * np.abs(np.cos(t * lobes / 2)) ** 0.6)
    m = np.zeros((H, W), np.uint8)
    poly(m, np.stack([x + rr * np.cos(t), y + rr * np.sin(t)], 1), 255)
    o = dorer(o, m.astype(np.float32) / 255, g)
    cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cn, -1, OR_SOMBRE, max(1, int(r * 0.012)), cv2.LINE_AA)
    rond(o, x, y, r * 1.20, COBALT)
    for k in range(lobes * 2):
        a = 2 * math.pi * (k + 0.5) / (lobes * 2)
        if k % 2:
            rond(o, x + r * 1.125 * math.cos(a), y + r * 1.125 * math.sin(a), r * 0.020, OR_CLAIR)
        else:
            p = place(
                lame((0, -0.05), (0, 0), (0, 0.05), 0.022, n=8, pointe=1.0), x + r * 1.125 * math.cos(a), y + r * 1.125 * math.sin(a), r, 90 + math.degrees(a)
            )
            poly(o, p, EMAIL)
    m2 = np.zeros((H, W), np.uint8)
    rond(m2, x, y, r * 1.05, 255)
    o = dorer(o, m2.astype(np.float32) / 255, g + 1)
    rond(o, x, y, r * 1.05, OR_SOMBRE, max(1.0, r * 0.012))
    return o


# ---------------------------------------------------------------- the painted map (in the manner of Matrakçı Nasuh)
SEPIA = C("#5b4130")
TERRES = [C("#dcb7a4"), C("#bfa9bb"), C("#dcc48f"), C("#adb98f"), C("#aebac2"), C("#e4d4ae"), C("#d3a488")]


def _clair(c, k):
    return tuple(int(min(255, v + (255 - v) * k)) if k > 0 else int(v * (1 + k)) for v in c)


def colline(o, x, y, w, h, coul, g=0, ep=1.0):
    """a rock hump as in the miniatures: rounded tongue, light highlight at the top left, sepia outline"""
    r = np.random.default_rng(g)
    j = lambda a: (r.random() - 0.5) * a
    c = lisser(
        [
            (x - w / 2, y),
            (x - w * (0.44 + j(0.06)), y - h * 0.50),
            (x - w * (0.16 + j(0.1)), y - h * (0.95 + j(0.1))),
            (x + w * (0.14 + j(0.1)), y - h * (0.90 + j(0.12))),
            (x + w * (0.42 + j(0.06)), y - h * 0.48),
            (x + w / 2, y),
        ],
        8,
        False,
    )
    poly(o, c, coul)
    c2 = (c - (x, y)) * (0.62, 0.66) + (x - w * 0.10, y - h * 0.22)
    poly(o, c2, _clair(coul, 0.30))
    trait(o, c, _clair(coul, -0.42), ep)


def massif(o, x, y, w, h, n, g=0, teintes=None, ep=1.0):
    """a cluster of humps, those at the back first"""
    r = np.random.default_rng(g)
    T = teintes or TERRES
    L = sorted([(r.uniform(-0.5, 0.5), r.uniform(0, 1), r.uniform(0.6, 1.0), int(r.integers(0, len(T)))) for _ in range(n)], key=lambda a: a[1])
    for i, (dx, dy, k, t) in enumerate(L):
        colline(o, x + dx * w, y - (1 - dy) * h * 0.55, w * 0.34 * k, h * 0.62 * k, T[t], g * 31 + i, ep)


def volcan(o, x, y, w, h, coul, g=0, ep=1.0):
    """large volcano: furrowed slopes, snow-capped summit with a jagged edge, lava ridges"""
    r = np.random.default_rng(g)
    G = np.vstack(
        [
            bez((x - w / 2, y), (x - w * 0.16, y - h * 0.30), (x - w * 0.035, y - h)),
            bez((x + w * 0.04, y - h * 0.985), (x + w * 0.15, y - h * 0.34), (x + w / 2, y)),
        ]
    )
    poly(o, G, coul)
    poly(
        o,
        np.vstack([bez((x + w * 0.04, y - h * 0.985), (x + w * 0.15, y - h * 0.34), (x + w / 2, y)), [(x + w * 0.10, y), (x + w * 0.02, y - h * 0.5)]]),
        _clair(coul, -0.16),
    )
    hn = h * 0.36
    N = [(x - w * 0.035, y - h), (x + w * 0.04, y - h * 0.985)]
    b = (
        [(x + w * 0.115, y - h + hn * 1.0)]
        + [(x + w * (0.09 - 0.033 * k), y - h + hn * (0.72 + (0.34 if k % 2 else 0) + r.uniform(-0.06, 0.06))) for k in range(7)]
        + [(x - w * 0.125, y - h + hn * 1.0)]
    )
    poly(o, N + b, C("#f6f3ea"))
    for k in range(5):
        x0 = x + w * (-0.30 + 0.15 * k)
        trait(o, bez((x + w * (-0.02 + 0.012 * k), y - h * 0.58), (x0 * 0.5 + x * 0.5, y - h * 0.25), (x0, y)), _clair(coul, -0.30), ep)
    trait(o, G, _clair(coul, -0.5), ep * 1.3)


def cheminee(o, x, y, h, corps=None, chapeau=None, ep=1.0, porte=True):
    """fairy chimney: light cone, darker rock cap, a black door"""
    corps = corps or C("#e6d3b0")
    chapeau = chapeau or C("#8f7663")
    c = [
        (x - h * 0.22, y),
        (x - h * 0.13, y - h * 0.40),
        (x - h * 0.085, y - h * 0.64),
        (x + h * 0.085, y - h * 0.64),
        (x + h * 0.13, y - h * 0.40),
        (x + h * 0.22, y),
    ]
    poly(o, c, corps)
    poly(
        o,
        [(x + h * 0.02, y - h * 0.64), (x + h * 0.085, y - h * 0.64), (x + h * 0.13, y - h * 0.40), (x + h * 0.22, y), (x + h * 0.08, y)],
        _clair(corps, -0.13),
    )
    trait(o, c, SEPIA, ep)
    k = lisser([(x - h * 0.15, y - h * 0.60), (x - h * 0.10, y - h * 0.78), (x, y - h), (x + h * 0.10, y - h * 0.78), (x + h * 0.15, y - h * 0.60)], 6, False)
    poly(o, k, chapeau)
    trait(o, k, SEPIA, ep, True)
    if porte:
        ovale(o, x - h * 0.01, y - h * 0.16, h * 0.045, h * 0.075, C("#2b1f18"))
        rond(o, x + h * 0.03, y - h * 0.42, h * 0.028, C("#2b1f18"))


def maison(o, x, y, s, coul=None, ep=1.0, toit=None):
    """cubic house in three-quarter view: front, side in shadow, flat roof"""
    coul = coul or C("#ecdcb8")
    dx, dy = s * 0.38, -s * 0.22
    h = s * 0.72
    poly(o, [(x, y), (x + s, y), (x + s, y - h), (x, y - h)], coul)
    poly(o, [(x + s, y), (x + s + dx, y + dy), (x + s + dx, y + dy - h), (x + s, y - h)], _clair(coul, -0.22))
    poly(o, [(x, y - h), (x + s, y - h), (x + s + dx, y - h + dy), (x + dx, y - h + dy)], toit or _clair(coul, 0.35))
    for p in (
        [(x, y), (x + s, y), (x + s, y - h), (x, y - h)],
        [(x + s, y), (x + s + dx, y + dy), (x + s + dx, y + dy - h), (x + s, y - h)],
        [(x, y - h), (x + s, y - h), (x + s + dx, y - h + dy), (x + dx, y - h + dy)],
    ):
        trait(o, p, SEPIA, ep, True)
    poly(o, [(x + s * 0.40, y), (x + s * 0.40, y - h * 0.42), (x + s * 0.62, y - h * 0.42), (x + s * 0.62, y)], C("#3a2a20"))
    for wx in (0.14, 0.74):
        poly(
            o, [(x + s * wx, y - h * 0.52), (x + s * wx, y - h * 0.78), (x + s * (wx + 0.13), y - h * 0.78), (x + s * (wx + 0.13), y - h * 0.52)], C("#3a2a20")
        )


def minaret(o, x, y, h, ep=1.0):
    w = h * 0.055
    poly(o, [(x - w, y), (x - w * 0.8, y - h * 0.78), (x + w * 0.8, y - h * 0.78), (x + w, y)], C("#f0e6cc"))
    trait(o, [(x - w, y), (x - w * 0.8, y - h * 0.78), (x + w * 0.8, y - h * 0.78), (x + w, y)], SEPIA, ep)
    poly(o, [(x - w * 1.9, y - h * 0.60), (x + w * 1.9, y - h * 0.60), (x + w * 1.5, y - h * 0.66), (x - w * 1.5, y - h * 0.66)], C("#c9b48a"))
    trait(o, [(x - w * 1.9, y - h * 0.60), (x + w * 1.9, y - h * 0.60), (x + w * 1.5, y - h * 0.66), (x - w * 1.5, y - h * 0.66)], SEPIA, ep, True)
    poly(o, [(x - w * 1.1, y - h * 0.78), (x, y - h), (x + w * 1.1, y - h * 0.78)], C("#6f8fa8"))
    trait(o, [(x - w * 1.1, y - h * 0.78), (x, y - h), (x + w * 1.1, y - h * 0.78)], SEPIA, ep, True)


def coupole(o, x, y, r, coul=None, ep=1.0):
    """dome on a drum (mosque, church)"""
    coul = coul or C("#9fb3bd")
    poly(o, [(x - r, y), (x + r, y), (x + r, y - r * 0.5), (x - r, y - r * 0.5)], C("#ecdcb8"))
    trait(o, [(x - r, y), (x + r, y), (x + r, y - r * 0.5), (x - r, y - r * 0.5)], SEPIA, ep, True)
    t = np.linspace(math.pi, 2 * math.pi, 24)
    c = np.stack([x + r * 1.08 * np.cos(t), y - r * 0.5 + r * 1.0 * np.sin(t)], 1)
    poly(o, c, coul)
    poly(o, np.stack([x - r * 0.25 + r * 0.55 * np.cos(t), y - r * 0.62 + r * 0.62 * np.sin(t)], 1), _clair(coul, 0.30))
    trait(o, c, SEPIA, ep, True)
    trait(o, [(x, y - r * 1.5), (x, y - r * 1.78)], SEPIA, ep)


def arbre(o, x, y, h, genre="cypres", ep=1.0):
    if genre == "cypres":
        p = place(lame((0, 0.12), (0, 0.5), (0, 1.0), 0.13, pointe=0.55), x, y, h)
        poly(o, p, C("#3f6a4a"))
        poly(o, place(lame((-0.03, 0.2), (-0.04, 0.5), (-0.01, 0.9), 0.05, pointe=0.6), x, y, h), C("#5b8a5e"))
        trait(o, p, C("#27402e"), ep, True)
    elif genre == "peuplier":
        p = place(lame((0, 0.15), (0, 0.5), (0, 1.0), 0.09, pointe=0.7), x, y, h)
        poly(o, p, C("#8aa35c"))
        trait(o, p, C("#4f6638"), ep, True)
    else:
        rond(o, x, y - h * 0.62, h * 0.34, C("#6f9a5a"))
        rond(o, x - h * 0.08, y - h * 0.70, h * 0.17, C("#93b874"))
        rond(o, x, y - h * 0.62, h * 0.34, C("#3f5d36"), ep)
    trait(o, [(x, y), (x, y - h * (0.16 if genre != "rond" else 0.30))], C("#5a3d28"), max(1.0, ep * 1.4))


def ballon(o, x, y, r, c1=TOMATE, c2=OCRE, ep=1.0):
    """hot-air balloon: envelope with gores in two colors, basket"""
    t = np.linspace(0, 2 * math.pi, 60)

    def env(k):
        xs = np.sin(t) * r * k
        ys = -np.cos(t) * r
        ys = np.where(ys > 0, ys * 1.38, ys)
        xs = np.where(ys > 0, xs * (1 - 0.62 * (np.maximum(ys, 0) / (r * 1.38)) ** 1.5), xs)
        return np.stack([x + xs, y + ys], 1)

    for i, k in enumerate((1.0, 0.72, 0.40, 0.12)):
        poly(o, env(k), c1 if i % 2 == 0 else c2)
    trait(o, env(1.0), SEPIA, ep, True)
    b = r * 0.20
    for sg in (-1, 1):
        trait(o, [(x + sg * r * 0.30, y + r * 1.30), (x + sg * b * 0.8, y + r * 1.66)], SEPIA, ep)
    poly(o, [(x - b, y + r * 1.66), (x + b, y + r * 1.66), (x + b * 0.8, y + r * 1.95), (x - b * 0.8, y + r * 1.95)], C("#7a5a3a"))
    trait(o, [(x - b, y + r * 1.66), (x + b, y + r * 1.66), (x + b * 0.8, y + r * 1.95), (x - b * 0.8, y + r * 1.95)], SEPIA, ep, True)


def rocher_chateau(o, x, y, w, h, g=0, ep=1.0):
    """rock spire pierced with windows (Uçhisar, Ortahisar) above a few houses"""
    r = np.random.default_rng(g)
    c = lisser(
        [
            (x - w * 0.5, y),
            (x - w * 0.40, y - h * 0.45),
            (x - w * 0.22, y - h * 0.70),
            (x - w * 0.12, y - h * 0.98),
            (x + w * 0.06, y - h),
            (x + w * 0.16, y - h * 0.76),
            (x + w * 0.34, y - h * 0.55),
            (x + w * 0.5, y),
        ],
        7,
        False,
    )
    poly(o, c, C("#d8c29c"))
    poly(
        o,
        np.vstack([bez((x + w * 0.06, y - h), (x + w * 0.26, y - h * 0.6), (x + w * 0.5, y)), [(x + w * 0.22, y), (x + w * 0.04, y - h * 0.6)]]),
        C("#bfa783"),
    )
    trait(o, c, SEPIA, ep)
    for _ in range(16):
        a, b = r.uniform(-0.30, 0.30), r.uniform(0.18, 0.86)
        if abs(a) < 0.42 * (1 - b) + 0.08:
            ovale(o, x + a * w, y - b * h, w * 0.020, w * 0.030, C("#33251c"))
    for i, dx in enumerate((-0.52, -0.22, 0.12, 0.40)):
        maison(o, x + dx * w, y + h * (0.10 if i % 2 else 0.04), w * 0.17, ep=ep)


def eglise_rouge(o, x, y, s, ep=1.0):
    """Kızıl Kilise (the Red Church): red stone nave, octagonal drum and conical roof"""
    R1, R2 = C("#b4674c"), C("#93503a")
    poly(o, [(x - s * 0.5, y), (x + s * 0.3, y), (x + s * 0.3, y - s * 0.42), (x - s * 0.1, y - s * 0.62), (x - s * 0.5, y - s * 0.42)], R1)
    poly(o, [(x + s * 0.3, y), (x + s * 0.58, y - s * 0.12), (x + s * 0.58, y - s * 0.50), (x + s * 0.3, y - s * 0.42)], R2)
    for p in (
        [(x - s * 0.5, y), (x + s * 0.3, y), (x + s * 0.3, y - s * 0.42), (x - s * 0.1, y - s * 0.62), (x - s * 0.5, y - s * 0.42)],
        [(x + s * 0.3, y), (x + s * 0.58, y - s * 0.12), (x + s * 0.58, y - s * 0.50), (x + s * 0.3, y - s * 0.42)],
    ):
        trait(o, p, SEPIA, ep, True)
    poly(o, [(x - s * 0.02, y - s * 0.48), (x + s * 0.30, y - s * 0.48), (x + s * 0.30, y - s * 0.80), (x - s * 0.02, y - s * 0.80)], R1)
    poly(o, [(x - s * 0.06, y - s * 0.80), (x + s * 0.34, y - s * 0.80), (x + s * 0.14, y - s * 1.08)], R2)
    trait(
        o,
        [
            (x - s * 0.02, y - s * 0.48),
            (x - s * 0.02, y - s * 0.80),
            (x - s * 0.06, y - s * 0.80),
            (x + s * 0.14, y - s * 1.08),
            (x + s * 0.34, y - s * 0.80),
            (x + s * 0.30, y - s * 0.80),
            (x + s * 0.30, y - s * 0.48),
        ],
        SEPIA,
        ep,
    )
    for wx in (-0.34, -0.12, 0.10):
        ovale(o, x + s * wx, y - s * 0.20, s * 0.045, s * 0.10, C("#33251c"))
    ovale(o, x + s * 0.14, y - s * 0.64, s * 0.04, s * 0.08, C("#33251c"))


def caravanserail(o, x, y, s, ep=1.0):
    """Sarıhan: square enclosure in three-quarter view, large carved portal, courtyard"""
    P1, P2, P3 = C("#e2c690"), C("#c6a56c"), C("#f0deb0")
    dx, dy = s * 0.45, -s * 0.26
    h = s * 0.34
    poly(o, [(x + dx - s * 0.5, y + dy - h), (x + s * 0.5 + dx, y + dy - h), (x + s * 0.5 + dx, y + dy), (x - s * 0.5 + dx, y + dy)], P2)
    poly(o, [(x - s * 0.5, y - h), (x + s * 0.5, y - h), (x + s * 0.5 + dx, y - h + dy), (x - s * 0.5 + dx, y - h + dy)], P3)
    poly(
        o,
        [
            (x - s * 0.38, y - h * 0.96),
            (x + s * 0.40, y - h * 0.96),
            (x + s * 0.40 + dx * 0.72, y - h * 0.96 + dy * 0.72),
            (x - s * 0.38 + dx * 0.72, y - h * 0.96 + dy * 0.72),
        ],
        C("#cdb88c"),
    )
    poly(o, [(x - s * 0.5, y), (x + s * 0.5, y), (x + s * 0.5, y - h), (x - s * 0.5, y - h)], P1)
    poly(o, [(x + s * 0.5, y), (x + s * 0.5 + dx, y + dy), (x + s * 0.5 + dx, y + dy - h), (x + s * 0.5, y - h)], P2)
    for p in (
        [(x - s * 0.5, y), (x + s * 0.5, y), (x + s * 0.5, y - h), (x - s * 0.5, y - h)],
        [(x + s * 0.5, y), (x + s * 0.5 + dx, y + dy), (x + s * 0.5 + dx, y + dy - h), (x + s * 0.5, y - h)],
        [(x - s * 0.5, y - h), (x + s * 0.5, y - h), (x + s * 0.5 + dx, y - h + dy), (x - s * 0.5 + dx, y - h + dy)],
    ):
        trait(o, p, SEPIA, ep, True)
    poly(o, [(x - s * 0.13, y), (x - s * 0.13, y - h * 1.28), (x + s * 0.13, y - h * 1.28), (x + s * 0.13, y)], P3)
    trait(o, [(x - s * 0.13, y), (x - s * 0.13, y - h * 1.28), (x + s * 0.13, y - h * 1.28), (x + s * 0.13, y)], SEPIA, ep)
    a = lisser([(x - s * 0.07, y), (x - s * 0.07, y - h * 0.62), (x, y - h * 0.95), (x + s * 0.07, y - h * 0.62), (x + s * 0.07, y)], 6, False)
    poly(o, a, C("#4a3526"))
    trait(o, [(x - s * 0.10, y - h * 1.10), (x + s * 0.10, y - h * 1.10)], TOMATE, ep * 1.5)
    for k in range(-4, 5):
        if abs(k) > 1:
            trait(o, [(x + k * s * 0.1, y - h * 0.98), (x + k * s * 0.1, y - h * 0.72)], P2, ep)


def tente(o, x, y, s, ep=1.0):
    c = [(x - s * 0.5, y), (x - s * 0.12, y - s * 0.52), (x, y - s * 0.80), (x + s * 0.12, y - s * 0.52), (x + s * 0.5, y)]
    poly(o, c, C("#f1ead8"))
    poly(o, [(x, y - s * 0.80), (x + s * 0.12, y - s * 0.52), (x + s * 0.5, y), (x + s * 0.1, y)], C("#d9cfb8"))
    trait(o, c, SEPIA, ep)
    poly(o, [(x - s * 0.06, y), (x, y - s * 0.36), (x + s * 0.07, y)], C("#4a3526"))
    trait(o, [(x, y - s * 0.80), (x, y - s * 0.98)], SEPIA, ep)
    poly(o, [(x - s * 0.02, y - s * 0.98), (x + s * 0.16, y - s * 0.93), (x - s * 0.02, y - s * 0.88)], TOMATE)


def mouton(o, x, y, s, ep=1.0):
    for dx, dy in ((-0.25, 0), (0, -0.08), (0.25, 0), (-0.1, 0.06), (0.12, 0.06)):
        rond(o, x + dx * s, y - s * 0.35 + dy * s, s * 0.22, C("#f3eee0"))
    trait(
        o,
        lisser(
            [
                (x - s * 0.45, y - s * 0.30),
                (x - s * 0.25, y - s * 0.58),
                (x, y - s * 0.64),
                (x + s * 0.28, y - s * 0.56),
                (x + s * 0.44, y - s * 0.30),
                (x + s * 0.2, y - s * 0.10),
                (x - s * 0.25, y - s * 0.10),
            ],
            6,
        ),
        SEPIA,
        ep,
        True,
    )
    ovale(o, x + s * 0.50, y - s * 0.42, s * 0.13, s * 0.10, C("#2b1f18"), 25)
    for dx in (-0.22, 0.2):
        trait(o, [(x + dx * s, y - s * 0.12), (x + dx * s, y)], C("#2b1f18"), max(1.0, ep * 1.3))


def jarre(o, x, y, s, coul=None, ep=1.0):
    """red clay jar from Avanos"""
    coul = coul or C("#b8603f")
    c = lisser(
        [
            (x - s * 0.12, y),
            (x - s * 0.30, y - s * 0.30),
            (x - s * 0.26, y - s * 0.62),
            (x - s * 0.10, y - s * 0.80),
            (x - s * 0.13, y - s * 0.96),
            (x + s * 0.13, y - s * 0.96),
            (x + s * 0.10, y - s * 0.80),
            (x + s * 0.26, y - s * 0.62),
            (x + s * 0.30, y - s * 0.30),
            (x + s * 0.12, y),
        ],
        6,
    )
    poly(o, c, coul)
    poly(o, place(lame((-0.14, 0.25), (-0.20, 0.45), (-0.12, 0.68), 0.035, pointe=1.0), x, y, s), _clair(coul, 0.35))
    trait(o, c, SEPIA, ep, True)
    trait(o, [(x - s * 0.25, y - s * 0.52), (x + s * 0.25, y - s * 0.52)], _clair(coul, -0.3), ep)


def pigeonnier(o, x, y, s, ep=1.0):
    """section of cliff with dovecotes: small square windows outlined in red paint"""
    c = lisser(
        [
            (x - s * 0.6, y),
            (x - s * 0.55, y - s * 0.55),
            (x - s * 0.30, y - s * 0.80),
            (x + s * 0.05, y - s * 0.72),
            (x + s * 0.35, y - s * 0.86),
            (x + s * 0.58, y - s * 0.50),
            (x + s * 0.6, y),
        ],
        7,
        False,
    )
    poly(o, c, C("#e9dcc0"))
    poly(
        o,
        np.vstack([bez((x + s * 0.35, y - s * 0.86), (x + s * 0.56, y - s * 0.5), (x + s * 0.6, y)), [(x + s * 0.38, y), (x + s * 0.30, y - s * 0.5)]]),
        C("#d2c2a0"),
    )
    trait(o, c, SEPIA, ep)
    R = C("#a5402f")
    for wx, wy in ((-0.36, 0.40), (-0.08, 0.46), (0.22, 0.44), (-0.22, 0.16), (0.08, 0.18)):
        cx, cy, a = x + wx * s, y - wy * s, s * 0.075
        poly(o, [(cx - a, cy - a), (cx + a, cy - a), (cx + a, cy + a), (cx - a, cy + a)], C("#f4ecd8"))
        trait(o, [(cx - a, cy - a), (cx + a, cy - a), (cx + a, cy + a), (cx - a, cy + a)], R, max(1.0, ep * 1.4), True)
        trait(o, [(cx - a * 1.5, cy + a * 1.5), (cx + a * 1.5, cy + a * 1.5)], R, ep)
        for k in (-1, 0, 1):
            trait(o, [(cx + k * a, cy + a), (cx + k * a, cy + a * 1.5)], R, ep)
        poly(o, [(cx - a * 0.4, cy - a * 0.4), (cx + a * 0.4, cy - a * 0.4), (cx + a * 0.4, cy + a * 0.4), (cx - a * 0.4, cy + a * 0.4)], C("#2b1f18"))


def souterrain(o, x, y, s, ep=1.0):
    """Derinkuyu: the underground city in cross-section, light galleries in the dark earth, ladders"""
    t = np.linspace(0, math.pi, 30)
    c = np.stack([x + s * 0.62 * np.cos(t), y - s * 0.10 + s * 0.62 * np.sin(t)], 1)
    poly(o, c, C("#7a5a44"))
    trait(o, c, SEPIA, ep, True)
    G = C("#e8d6b0")
    for x0, x1, yy in ((-0.42, 0.40, 0.02), (-0.34, 0.12, 0.17), (-0.08, 0.30, 0.32), (-0.14, 0.10, 0.44)):
        cv2.line(o, (int(x + x0 * s), int(y + yy * s)), (int(x + x1 * s), int(y + yy * s)), G, max(2, int(s * 0.075)), cv2.LINE_AA)
    for xx, y0, y1 in ((-0.25, 0.02, 0.17), (0.06, 0.17, 0.32), (0.30, 0.02, 0.32), (0, 0.32, 0.44)):
        cv2.line(o, (int(x + xx * s), int(y + y0 * s)), (int(x + xx * s), int(y + y1 * s)), G, max(2, int(s * 0.045)), cv2.LINE_AA)
    poly(o, [(x - s * 0.66, y - s * 0.10), (x + s * 0.66, y - s * 0.10), (x + s * 0.66, y - s * 0.15), (x - s * 0.66, y - s * 0.15)], C("#cdb98f"))
    trait(o, [(x - s * 0.66, y - s * 0.15), (x + s * 0.66, y - s * 0.15)], SEPIA, ep)
    maison(o, x - s * 0.40, y - s * 0.15, s * 0.22, ep=ep)
    maison(o, x + s * 0.10, y - s * 0.15, s * 0.26, ep=ep)


def fleuve(o, pts, larg, coul=None, ep=1.0, g=0):
    """painted river: muted blue ribbon, inked banks, small white scale-like waves"""
    coul = coul or C("#6f9fb8")
    c = lisser(pts, 14, False)
    cv2.polylines(o, [np.int32(c)], False, _clair(coul, -0.35), int(larg + 2 * max(1, ep)), cv2.LINE_AA)
    cv2.polylines(o, [np.int32(c)], False, coul, int(larg), cv2.LINE_AA)
    cv2.polylines(o, [np.int32(c)], False, _clair(coul, 0.25), max(1, int(larg * 0.35)), cv2.LINE_AA)
    r = np.random.default_rng(g)
    for i in range(4, len(c) - 4, max(3, int(len(c) / 60))):
        d = c[i + 1] - c[i - 1]
        d /= max(1e-6, np.linalg.norm(d))
        nn = np.array([-d[1], d[0]])
        p = c[i] + nn * larg * r.uniform(-0.25, 0.25)
        trait(o, bez(p - d * larg * 0.28, p + nn * larg * 0.16, p + d * larg * 0.28, 6), C("#eef2ee"), ep)


def route(o, pts, coul, ep, pas):
    """route: small spaced red dashes, along a smooth curve"""
    c = lisser(pts, 16, False)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    d = 0.0
    while d < L[-1]:
        a = np.array([np.interp(d, L, c[:, 0]), np.interp(d, L, c[:, 1])])
        b = np.array([np.interp(min(L[-1], d + pas * 0.55), L, c[:, 0]), np.interp(min(L[-1], d + pas * 0.55), L, c[:, 1])])
        cv2.line(o, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), coul, int(max(2, ep)), cv2.LINE_AA)
        d += pas


def rose_vents(o, x, y, r, ep=1.0):
    for k in range(8):
        a = math.radians(45 * k)
        l = r * (1.0 if k % 2 == 0 else 0.58)
        for sg, c in ((-1, COBALT if k % 2 == 0 else TOMATE), (1, OR)):
            b = a + sg * math.radians(22.5)
            p = [(x, y), (x + l * math.sin(a), y - l * math.cos(a)), (x + r * 0.20 * math.sin(b), y - r * 0.20 * math.cos(b))]
            poly(o, p, c)
            trait(o, p, SEPIA, ep, True)
    rond(o, x, y, r * 0.10, EMAIL)
    rond(o, x, y, r * 0.10, SEPIA, ep)
    rond(o, x, y, r * 1.12, SEPIA, ep)
    rond(o, x, y, r * 1.18, OR_SOMBRE, ep * 1.5)


# places of the map, in screen units (x from 0 to 1.778; y from 0 to 1). Schematic map, like painted maps: the relative positions are right, the distances are stretched so that everything is readable.
# name: (point of the route, foot of the drawing, center of the name)
LIEUX = {
    "Güzelyurt": ((0.60, 0.815), (0.67, 0.80), (0.685, 0.842)),
    "Kızıl Kilise": ((0.695, 0.678), (0.75, 0.602), (0.755, 0.639)),
    "Nar Gölü": ((0.90, 0.735), (0.975, 0.755), (0.98, 0.800)),
    "Ihlara": ((0.455, 0.875), (0.525, 0.885), (0.54, 0.922)),
    "Belisırma": ((0.315, 0.668), (0.225, 0.672), (0.20, 0.712)),
    "Selime": ((0.232, 0.572), (0.135, 0.555), (0.125, 0.595)),
    "Derinkuyu": ((1.15, 0.795), (1.15, 0.845), (1.15, 0.945)),
    "Çat Vadisi": ((0.89, 0.455), (0.77, 0.432), (0.775, 0.470)),
    "Mustafapaşa": ((1.355, 0.765), (1.455, 0.752), (1.47, 0.795)),
    "Ortahisar": ((1.31, 0.585), (1.395, 0.555), (1.40, 0.607)),
    "Kamp": ((1.195, 0.675), (1.135, 0.665), (1.14, 0.708)),
    "Uçhisar": ((1.075, 0.55), (0.995, 0.52), (0.985, 0.577)),
    "Aşk Vadisi": ((1.24, 0.34), (1.12, 0.33), (1.115, 0.367)),
    "Çavuşin": ((1.42, 0.265), (1.33, 0.218), (1.335, 0.252)),
    "Güllüdere": ((1.395, 0.415), (1.475, 0.40), (1.485, 0.442)),
    "Sarıhan": ((1.50, 0.218), (1.575, 0.205), (1.60, 0.242)),
    "Avanos": ((1.075, 0.168), (0.975, 0.158), (0.965, 0.205)),
}
TRAJET = [
    ["Güzelyurt", "Kızıl Kilise", "Nar Gölü"],
    ["Ihlara", (0.385, 0.775), "Belisırma", "Selime"],
    ["Derinkuyu", (1.08, 0.68), (0.90, 0.605), "Çat Vadisi"],
    ["Mustafapaşa", "Ortahisar", "Kamp"],
    ["Kamp", "Uçhisar", (1.19, 0.44), "Aşk Vadisi", "Çavuşin", "Güllüdere"],
    ["Sarıhan", (1.40, 0.125), (1.22, 0.108), "Avanos"],
]
# camera framings: (center x, center y, zoom)
CADRES = {
    "tout": (0.889, 0.5, 1.0),
    "titre": (0.62, 0.40, 1.45),
    1: (0.78, 0.72, 2.25),
    2: (0.34, 0.685, 1.95),
    3: (0.98, 0.665, 1.65),
    4: (1.42, 0.62, 2.6),
    5: (1.33, 0.375, 1.95),
    6: (1.30, 0.20, 2.15),
}


def _nom(o, S, nom, T=0.0275, coul=ENCRE, pol="lum", inter=0.06, pos=None):
    x, y = pos or LIEUX[nom][2]
    pil_texte(o, maj(nom), x * S, y * S, T * S, pol, coul, "mm", inter, halo=PAPIER)


def _trembler(a, S, g=9):
    """very slight wobble of the whole drawing: lines drawn with a ruler become lines drawn by hand"""
    H, W = a.shape[:2]
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    k = S * 0.0016
    return cv2.remap(
        a, x + bruit(W, H, max(4, S // 26), g) * 2 * k, y + bruit(W, H, max(4, S // 26), g + 1) * 2 * k, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
    )


def _peindre(S):
    """paints the map S pixels high: -> (background, complete map, stage number of each pixel)"""
    W, H = int(round(S * 16 / 9)), S
    ep = max(1.0, S * 0.0013)
    o = papier(W, H, 11).copy()
    P = lambda n: (LIEUX[n][0][0] * S, LIEUX[n][0][1] * S)
    V = lambda n: (LIEUX[n][1][0] * S, LIEUX[n][1][1] * S)
    r = np.random.default_rng(3)
    for _ in range(170):
        x, y = r.uniform(0.04, 1.74) * S, r.uniform(0.06, 0.96) * S
        for k in (-1, 0, 1):
            trait(o, [(x + k * S * 0.004, y), (x + k * S * 0.007, y - S * 0.008)], C("#b9b58a"), ep)
    for x, y, w, h, n, g in (
        (0.42, 0.36, 0.28, 0.11, 8, 1),
        (0.80, 0.95, 0.22, 0.07, 6, 2),
        (1.36, 0.93, 0.30, 0.08, 8, 3),
        (0.17, 0.29, 0.20, 0.09, 6, 4),
        (1.67, 0.76, 0.14, 0.07, 4, 5),
        (0.62, 0.22, 0.16, 0.07, 4, 6),
        (1.70, 0.33, 0.10, 0.06, 3, 8),
        (0.60, 0.52, 0.14, 0.07, 4, 9),
        (1.24, 0.86, 0.12, 0.06, 3, 14),
    ):
        massif(o, x * S, y * S, w * S, h * S, n, g, ep=ep)
    o = (o.astype(np.float32) * 0.50 + papier(W, H, 11).astype(np.float32) * 0.50).astype(np.uint8)  # the background relief stays pale: the names come first
    fleuve(
        o,
        [
            (0.60 * S, -0.02 * S),
            (0.72 * S, 0.05 * S),
            (0.88 * S, 0.085 * S),
            (1.03 * S, 0.06 * S),
            (1.18 * S, 0.075 * S),
            (1.36 * S, 0.055 * S),
            (1.56 * S, 0.09 * S),
            (1.80 * S, 0.04 * S),
        ],
        S * 0.022,
        ep=ep,
        g=1,
    )
    fleuve(
        o,
        [
            (0.50 * S, 1.02 * S),
            (0.44 * S, 0.91 * S),
            (0.37 * S, 0.79 * S),
            (0.30 * S, 0.67 * S),
            (0.225 * S, 0.545 * S),
            (0.12 * S, 0.44 * S),
            (-0.02 * S, 0.40 * S),
        ],
        S * 0.011,
        ep=ep,
        g=2,
    )
    volcan(o, 0.125 * S, 0.955 * S, 0.25 * S, 0.185 * S, C("#a99aa8"), 1, ep)
    massif(o, 0.125 * S, 0.972 * S, 0.26 * S, 0.045 * S, 6, 12, [C("#b9ab9c"), C("#a8b08c"), C("#c9b69a")], ep)
    volcan(o, 1.655 * S, 0.585 * S, 0.21 * S, 0.175 * S, C("#9ea6b4"), 2, ep)
    massif(o, 1.655 * S, 0.60 * S, 0.22 * S, 0.04 * S, 5, 13, [C("#b4b0a8"), C("#a8b08c"), C("#c2b6a0")], ep)
    rose_vents(o, 1.65 * S, 0.895 * S, 0.045 * S, ep)
    o = _trembler(o, S)
    pil_texte(o, "K", 1.65 * S, 0.828 * S, 0.022 * S, "lum", ENCRE)
    o = cartouche(o, int(0.07 * S), int(0.085 * S), int(0.56 * S), int(0.185 * S))
    pil_texte(o, "KAPADOKYA", 0.315 * S, 0.137 * S, 0.050 * S, "lum", ENCRE, "mm", 0.10)
    _nom(o, S, "Hasan Dağı", 0.021, ENCRE, pos=(0.29, 0.925))
    _nom(o, S, "Erciyes Dağı", 0.019, ENCRE, pos=(1.60, 0.650))
    pil_texte(o, "Kızılırmak", 0.80 * S, 0.135 * S, 0.027 * S, "ital", C("#2f5d7a"), "mm", 0.04, halo=PAPIER)
    b = int(S * 0.030)
    o[:b] = frise_iznik(W, b, 0)
    o[H - b :] = frise_iznik(W, b, 1)[::-1]
    o[:, :b] = cv2.rotate(frise_iznik(H, b, 1), cv2.ROTATE_90_CLOCKWISE)
    o[:, W - b :] = cv2.rotate(frise_iznik(H, b, 0), cv2.ROTATE_90_COUNTERCLOCKWISE)
    for yy, xx in ((0, 0), (0, W - b), (H - b, 0), (H - b, W - b)):
        o[yy : yy + b, xx : xx + b] = coin_iznik(b)
    cv2.rectangle(o, (b, b), (W - b - 1, H - b - 1), OR_SOMBRE, max(2, int(S * 0.0028)))
    fond = vernir(o, 3, 0.6)
    et = np.zeros((H, W), np.uint8)
    RT = C("#a83a2a")
    E = [None]

    def debut(k):
        E[0] = np.full((H, W, 3), (255, 0, 255), np.uint8)  # layer of the stage, on a key-color background
        route(E[0], [(P(p) if isinstance(p, str) else (p[0] * S, p[1] * S)) for p in TRAJET[k - 1]], RT, S * 0.0036, S * 0.012)
        for p in TRAJET[k - 1]:
            if isinstance(p, str):
                rond(E[0], *P(p), S * 0.0068, RT)
                rond(E[0], *P(p), S * 0.0030, EMAIL)
        return E[0]

    def fin(k, noms):
        nonlocal o
        c = _trembler(E[0], S, 20 + k)
        m = np.abs(c.astype(np.int16) - np.array((255, 0, 255), np.int16)).sum(2) > 90
        m = cv2.erode(m.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        mm = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.6)[..., None]
        o = (o * (1 - mm) + np.where(m[..., None], c, o) * mm).astype(np.uint8)
        av = o.copy()
        for n in noms:
            _nom(o, S, n)
        d = m | (np.abs(o.astype(np.int16) - av.astype(np.int16)).max(2) > 0)
        d = cv2.dilate(d.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        et[d] = k

    o = fond.copy()
    # 1: Güzelyurt, the Red Church, the crater lake
    c = debut(1)
    x, y = V("Güzelyurt")
    for i, (dx, dy, s) in enumerate(((-0.075, -0.004, 0.028), (-0.040, -0.012, 0.034), (0.012, -0.006, 0.030), (-0.058, 0.008, 0.0))):
        if s:
            maison(c, x + dx * S, y + dy * S, s * S, ep=ep)
    coupole(c, x - 0.002 * S, y - 0.050 * S, 0.017 * S, ep=ep)
    minaret(c, x + 0.062 * S, y - 0.004 * S, 0.082 * S, ep)
    arbre(c, x - 0.092 * S, y - 0.002 * S, 0.05 * S, "cypres", ep)
    x, y = V("Kızıl Kilise")
    eglise_rouge(c, x, y, 0.078 * S, ep)
    x, y = V("Nar Gölü")
    massif(c, x, y - 0.018 * S, 0.15 * S, 0.055 * S, 5, 21, [C("#d9c7a0"), C("#cdb596"), C("#b9ab9c")], ep)
    ovale(c, x, y - 0.020 * S, 0.052 * S, 0.020 * S, C("#4fa6a8"))
    ovale(c, x - 0.01 * S, y - 0.024 * S, 0.030 * S, 0.008 * S, C("#8fcfc9"))
    ovale(c, x, y - 0.020 * S, 0.052 * S, 0.020 * S, SEPIA, ep=ep)
    colline(c, x - 0.045 * S, y + 0.006 * S, 0.05 * S, 0.028 * S, C("#d9c7a0"), 5, ep)
    colline(c, x + 0.040 * S, y + 0.008 * S, 0.06 * S, 0.030 * S, C("#cdb596"), 6, ep)
    fin(1, ["Güzelyurt", "Kızıl Kilise", "Nar Gölü"])
    # 2: the Ihlara valley, Belisırma, Selime
    c = debut(2)
    for fx, fy, g_ in ((0.335, 0.835, 1), (0.445, 0.705, 2), (0.395, 0.625, 4), (0.31, 0.56, 3)):
        colline(c, fx * S, fy * S, 0.055 * S, 0.045 * S, [C("#d9c7a0"), C("#d3a488"), C("#cdb596"), C("#bfa9bb")][g_ - 1], 40 + g_, ep)
    for i, (fx, fy) in enumerate(((0.345, 0.795), (0.405, 0.745), (0.265, 0.668), (0.345, 0.640), (0.275, 0.575), (0.19, 0.60))):
        arbre(c, fx * S, fy * S, 0.040 * S, ("peuplier", "rond", "cypres")[i % 3], ep)
    xe, ye = V("Ihlara")
    a2 = 0.020 * S
    f = lisser([(xe - a2 * 1.5, ye), (xe - a2 * 1.5, ye - a2 * 1.6), (xe, ye - a2 * 2.6), (xe + a2 * 1.5, ye - a2 * 1.6), (xe + a2 * 1.5, ye)], 6, False)
    poly(c, f, C("#e9dcc0"))
    trait(c, f, SEPIA, ep, True)
    f = lisser([(xe - a2 * 0.8, ye), (xe - a2 * 0.8, ye - a2 * 1.2), (xe, ye - a2 * 1.9), (xe + a2 * 0.8, ye - a2 * 1.2), (xe + a2 * 0.8, ye)], 6, False)
    poly(c, f, C("#b4674c"))
    rond(c, xe, ye - a2 * 1.15, a2 * 0.30, OR)
    trait(c, [(xe, ye - a2 * 0.1), (xe, ye - a2 * 0.8)], OR, ep * 1.4)
    trait(c, [(xe - a2 * 0.35, ye - a2 * 0.55), (xe + a2 * 0.35, ye - a2 * 0.55)], OR, ep * 1.4)
    x, y = V("Belisırma")
    maison(c, x - 0.010 * S, y, 0.028 * S, ep=ep)
    maison(c, x - 0.052 * S, y + 0.006 * S, 0.024 * S, ep=ep)
    x, y = V("Selime")
    for dx, dy, h in ((-0.045, -0.020, 0.070), (-0.010, -0.032, 0.095), (0.033, -0.022, 0.078), (-0.030, 0.004, 0.060), (0.015, 0.006, 0.066)):
        cheminee(c, x + dx * S, y + dy * S, h * S, ep=ep)
    fin(2, ["Ihlara", "Belisırma", "Selime"])
    # 3: Derinkuyu, the dovecotes of Çat, the shepherd
    c = debut(3)
    x, y = V("Derinkuyu")
    souterrain(c, x, y, 0.085 * S, ep)
    x, y = V("Çat Vadisi")
    pigeonnier(c, x, y, 0.075 * S, ep)
    arbre(c, x + 0.062 * S, y + 0.002 * S, 0.04 * S, "rond", ep)
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.040, 0.014), (-0.036, 0.018))):
        mouton(c, (0.585 + dx) * S, (0.615 + dy) * S, 0.028 * S, ep)
    fin(3, ["Derinkuyu", "Çat Vadisi"])
    # 4: Mustafapaşa, Ortahisar, the bivouac
    c = debut(4)
    x, y = V("Mustafapaşa")
    for i, (dx, dy, s) in enumerate(((-0.065, -0.002, 0.032), (-0.025, -0.010, 0.040), (0.030, -0.002, 0.032))):
        maison(c, x + dx * S, y + dy * S, s * S, [C("#ecdcb8"), C("#e6cfa0"), C("#ecdcb8")][i], ep)
    coupole(c, x - 0.002 * S, y - 0.050 * S, 0.015 * S, ep=ep)
    minaret(c, x + 0.082 * S, y - 0.004 * S, 0.074 * S, ep)
    x, y = V("Ortahisar")
    rocher_chateau(c, x, y, 0.085 * S, 0.085 * S, 4, ep)
    x, y = V("Kamp")
    tente(c, x - 0.028 * S, y, 0.050 * S, ep)
    kk = kilim(int(0.050 * S), int(0.016 * S), 2)
    c[int(y - 0.012 * S) : int(y - 0.012 * S) + kk.shape[0], int(x + 0.004 * S) : int(x + 0.004 * S) + kk.shape[1]] = kk
    fin(4, ["Mustafapaşa", "Ortahisar", "Kamp"])
    # 5: the hot-air balloons, Uçhisar, Love Valley, Rose Valley, Çavuşin
    c = debut(5)
    x, y = V("Uçhisar")
    rocher_chateau(c, x, y, 0.090 * S, 0.095 * S, 7, ep)
    x, y = V("Aşk Vadisi")
    for dx, dy, h in (
        (-0.050, -0.022, 0.075),
        (-0.022, -0.030, 0.100),
        (0.010, -0.024, 0.082),
        (0.040, -0.018, 0.066),
        (-0.034, -0.004, 0.058),
        (0.022, -0.002, 0.060),
    ):
        cheminee(c, x + dx * S, y + (dy + 0.006) * S, h * S, C("#efe6d2"), C("#b7a892"), ep, False)
    x, y = V("Güllüdere")
    massif(c, x, y, 0.15 * S, 0.075 * S, 9, 33, [C("#e3b3a6"), C("#d9a093"), C("#ecc9b8"), C("#cf8f84")], ep)
    x, y = V("Çavuşin")
    for dx, dy, h in ((-0.045, 0.0, 0.058), (-0.005, -0.008, 0.074)):
        cheminee(c, x + dx * S, y + dy * S, h * S, ep=ep)
    maison(c, x + 0.020 * S, y, 0.028 * S, ep=ep)
    for bx, by, br, c1, c2 in (
        (1.29, 0.44, 0.020, TOMATE, OCRE),
        (0.915, 0.27, 0.020, COBALT, EMAIL),
        (1.60, 0.355, 0.016, TURQ, OCRE),
        (0.745, 0.245, 0.014, OCRE, TOMATE),
    ):
        ballon(c, bx * S, by * S, br * S, c1, c2, ep)
    fin(5, ["Uçhisar", "Aşk Vadisi", "Güllüdere", "Çavuşin"])
    # 6: the Sarıhan caravanserai, Avanos and its potters
    c = debut(6)
    x, y = V("Sarıhan")
    caravanserail(c, x, y, 0.078 * S, ep)
    x, y = V("Avanos")
    for i, (dx, dy, s) in enumerate(((-0.070, 0.006, 0.028), (-0.034, 0.0, 0.032))):
        maison(c, x + dx * S, y + dy * S, s * S, ep=ep)
    for i, (dx, s) in enumerate(((0.022, 0.040), (0.048, 0.030), (0.070, 0.036))):
        jarre(c, x + dx * S, y + 0.004 * S, s * S, [C("#b8603f"), C("#c9794f"), C("#a8553a")][i], ep)
    fin(6, ["Sarıhan", "Avanos"])
    return fond, vernir(o, 3, 0.6), et


@functools.lru_cache(1)
def _carte(S):
    d = f"{D}/work/mini"
    f = f"{d}/carte_{S}"
    if not os.path.exists(f + "_c.png"):
        os.makedirs(d, exist_ok=True)
        a, b, e = _peindre(S)
        t = f".{os.getpid()}.png"
        cv2.imwrite(f + "_a" + t, a)
        cv2.imwrite(f + "_e" + t, e)
        cv2.imwrite(f + "_c" + t, b)
        os.replace(f + "_a" + t, f + "_a.png")
        os.replace(f + "_e" + t, f + "_e.png")
        os.replace(f + "_c" + t, f + "_c.png")
    a, b, e = cv2.imread(f + "_a.png"), cv2.imread(f + "_c.png"), cv2.imread(f + "_e.png", 0)
    return a, b, e, bruit(a.shape[1], a.shape[0], max(6, S // 18), 5) + 0.5


class Carte:
    """the painted map, backbone of the film: the camera slowly glides from the framing `de` to the framing `a` (keys of CADRES); the stage `etape` gets painted during the shot (route, drawings, names); stages 1..vu are already there"""

    def __init__(s, de, a, etape=None, vu=None, arrive=0.55, quand=(0.18, 0.42)):
        s.de, s.a, s.etape, s.vu, s.arrive, s.quand = de, a, etape, (vu if vu is not None else ((etape or 1) - 1)), arrive, quand

    def image(s, t, d, W, H, dessous=None):
        S = min(3 * H, 4320)
        A, Cc, E, N = _carte(S)
        Wm, Hm = A.shape[1], A.shape[0]
        u = min(1.0, t / max(d, 0.1))
        k = engine._va(min(1.0, u / s.arrive)) if s.arrive < 1 else engine._va(u)
        (x0, y0, z0), (x1, y1, z1) = CADRES[s.de], CADRES[s.a]
        z = math.exp(math.log(z0) + (math.log(z1) - math.log(z0)) * k) * (1 + 0.03 * u)
        cx, cy = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
        w, h = Wm / z, Hm / z
        X0 = int(min(max(0, cx * S - w / 2), Wm - w))
        Y0 = int(min(max(0, cy * S - h / 2), Hm - h))
        X1, Y1 = int(X0 + w), int(Y0 + h)
        it = cv2.INTER_AREA if w > W * 1.05 else cv2.INTER_LINEAR
        a = cv2.resize(A[Y0:Y1, X0:X1], (W, H), interpolation=it)
        c = cv2.resize(Cc[Y0:Y1, X0:X1], (W, H), interpolation=it)
        e = cv2.resize(E[Y0:Y1, X0:X1], (W, H), interpolation=cv2.INTER_NEAREST)
        al = (e <= s.vu).astype(np.float32)
        al[e == 0] = 0
        if s.etape:
            n = cv2.resize(N[Y0:Y1, X0:X1], (W, H), interpolation=cv2.INTER_LINEAR)
            p = lisse((u - s.quand[0]) / s.quand[1])
            al = np.where(e == s.etape, np.clip((p * 1.5 - n) / 0.22, 0, 1), al)
        al = cv2.GaussianBlur(al, (0, 0), 1.2)[..., None]
        return (a * (1 - al) + c * al).astype(np.uint8)


# ---------------------------------------------------------------- photos: framing, label, framed blocks
@functools.lru_cache(40)
def _fit(n, w, h, z=1.0, ancre=None):
    a = photo(n, int(max(max(w, h) * 1.5, 1400)))
    cx, cy, zm = cadre(n, a.shape[1] / a.shape[0])
    if ancre:
        cx, cy = ancre
    return vif(vue(a, w, h, cx, cy, z))


@functools.lru_cache(400)
def ratio(n):
    from PIL import Image, ImageOps

    im = ImageOps.exif_transpose(Image.open(f"{D}/originaux/{photos.FICH[n]}"))
    return im.width / im.height


@functools.lru_cache(64)
def _plaque(tr, fr, H, T=0.050):
    """cartouche label: the Turkish name in capitals, its French translation in italics below; -> (image, alpha)"""
    T1, T2 = T * H, T * 0.98 * H
    w1 = larg_px(maj(tr), T1, "lum", 0.08) if tr else 0
    w2 = larg_px(fr, T2, "ital", 0.01) if fr else 0
    h = int((T1 * 1.12 if tr else 0) + (T2 * 1.02 if fr else 0) + T1 * 0.80)
    w = int(max(w1, w2) + h * 1.15)
    m = int(T1 * 0.5)
    o = np.zeros((h + 2 * m, w + 2 * m, 3), np.uint8)
    o[:] = PAPIER
    o = cartouche(o, m, m, m + w, m + h, ep=max(2.0, H * 0.0055))
    al = np.zeros(o.shape[:2], np.uint8)
    poly(al, forme_cartouche(m, m, m + w, m + h), 255)
    y = m + T1 * 0.40
    if tr:
        pil_texte(o, maj(tr), m + w / 2, y + T1 * 0.52, T1, "lum", ENCRE, "mm", 0.08)
        y += T1 * 1.12
    if fr:
        pil_texte(o, fr, m + w / 2, y + T2 * 0.42, T2, "ital", C("#3a2416"), "mm", 0.01)
    return o, al


def poser(o, img, al, x, y, e=1.0, ombre=0.35):
    """pastes img (alpha al, 0-255) with its top-left corner at (x, y), opacity e, soft drop shadow"""
    H, W = o.shape[:2]
    h, w = img.shape[:2]
    x, y = int(x), int(y)
    a0, b0, a1, b1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if a1 <= a0 or b1 <= b0 or e <= 0:
        return o
    if ombre:
        d = max(2, int(H * 0.008))
        sh = cv2.GaussianBlur(al, (0, 0), d * 1.1).astype(np.float32) / 255 * ombre * e
        c0, d0, c1, d1 = max(0, x + d // 2), max(0, y + d), min(W, x + d // 2 + w), min(H, y + d + h)
        if c1 > c0 and d1 > d0:
            r = o[d0:d1, c0:c1]
            o[d0:d1, c0:c1] = (r * (1 - sh[d0 - y - d : d1 - y - d, c0 - x - d // 2 : c1 - x - d // 2, None])).astype(np.uint8)
    k = (al[b0 - y : b1 - y, a0 - x : a1 - x].astype(np.float32) / 255 * e)[..., None]
    r = o[b0:b1, a0:a1]
    o[b0:b1, a0:a1] = (r * (1 - k) + img[b0 - y : b1 - y, a0 - x : a1 - x] * k).astype(np.uint8)
    return o


def etiqueter(o, tr, fr, t, re, cote="g", haut=False, T=0.050):
    """the place-name label slides into a corner and stays until the end of the shot"""
    if not (tr or fr):
        return o
    H, W = o.shape[:2]
    img, al = _plaque(tr, fr, H, T)
    e = sort((t - 0.30) / 0.40, 3) * min(1.0, max(0.0, (re + 0.05) / 0.25))
    h, w = img.shape[:2]
    x = int(W * 0.030 - (1 - e) * W * 0.03) if cote == "g" else int(W * 0.970 - w + (1 - e) * W * 0.03)
    y = int(H * 0.045) if haut else int(H * 0.955 - h)
    return poser(o, img, al, x, y, e)


class Plein(full_frame.ClampedFrame):
    """full-screen photo that slowly moves forward, framed on its subject; place name in Turkish and in French on a paper label. z = start and end zoom; pan = (x0, x1); ancre = (cx, cy)"""

    def __init__(s, n, tr=None, fr=None, z=(1.0, 1.07), ancre=None, pan=None, tilt=None, cote="g", haut=False):
        s.n, s.tr, s.fr, s.z, s.ancre, s.pan, s.tilt, s.cote, s.haut = n, tr, fr, z, ancre, pan, tilt, cote, haut

    def read(s, L):
        return photo(s.n, L)  # the reading of this style: evening and shade photos corrected

    def image(s, t, d, W, H, dessous=None):
        return etiqueter(vif(s.frame(t, d, W, H)), s.tr, s.fr, t, d - t, s.cote, s.haut)


def _encadrer(p, style, H):
    """surrounds the photo p with a border: "iznik" (tile frieze), "kilim" (woven selvedge), "or" (gold: ivory mat and gilded rule)"""
    h, w = p.shape[:2]
    if style == "iznik":
        b = int(H * 0.038)
        o = np.zeros((h + 2 * b, w + 2 * b, 3), np.uint8)
        o[:b, b : b + w] = frise_iznik(w, b, 0)
        o[b + h :, b : b + w] = frise_iznik(w, b, 1)[::-1]
        o[b : b + h, :b] = cv2.rotate(frise_iznik(h, b, 1), cv2.ROTATE_90_CLOCKWISE)
        o[b : b + h, b + w :] = cv2.rotate(frise_iznik(h, b, 0), cv2.ROTATE_90_COUNTERCLOCKWISE)
        for yy, xx in ((0, 0), (0, b + w), (b + h, 0), (b + h, b + w)):
            o[yy : yy + b, xx : xx + b] = coin_iznik(b)
    elif style == "kilim":
        b = int(H * 0.046)
        o = np.zeros((h + 2 * b, w + 2 * b, 3), np.uint8)
        k = kilim(w + 2 * b, b, 1)
        o[:b] = k
        o[b + h :] = k[::-1]
        k = cv2.rotate(kilim(h, b, 3), cv2.ROTATE_90_CLOCKWISE)
        o[b : b + h, :b] = k
        o[b : b + h, b + w :] = k[:, ::-1]
    else:
        b = int(H * 0.024)
        o = np.zeros((h + 2 * b, w + 2 * b, 3), np.uint8)
        o[:] = C("#f4ecd6")
        o = (o * (1 + bruit(w + 2 * b, h + 2 * b, 3, 4)[..., None] * 0.04)).astype(np.uint8)
        m = np.zeros(o.shape[:2], np.float32)
        e = max(2, int(H * 0.005))
        cv2.rectangle(m, (b // 2 - e // 2, b // 2 - e // 2), (w + 2 * b - b // 2 + e // 2 - 1, h + 2 * b - b // 2 + e // 2 - 1), 1.0, e)
        o = dorer(o, m, 6)
    o[b : b + h, b : b + w] = p
    e = max(1, int(H * 0.0022))
    cv2.rectangle(o, (b - e, b - e), (b + w + e - 1, b + h + e - 1), OR_SOMBRE, e)
    cv2.rectangle(o, (0, 0), (o.shape[1] - 1, o.shape[0] - 1), BRUN, e)
    return o


@functools.lru_cache(40)
def _bloc(n, w, h, style, H, ancre=None, z=1.0):
    return _encadrer(_fit(n, w, h, z, ancre), style, H)


def bouquet(o, x, y, s, g=0):
    """Iznik bouquet: a tulip in the middle, two carnations, two blue rosettes, saz leaves; (x, y) = foot of the stems, s = height"""
    ep = max(1.5, s * 0.012)
    T = [(0, 0.60, 0, "t", 0.34), (-0.30, 0.46, -24, "o", 0.26), (0.30, 0.46, 24, "o", 0.26), (-0.36, 0.16, -60, "r", 0.11), (0.36, 0.16, 60, "r", 0.11)]
    for dx, dy, a, k, h in T:
        trait(o, bez((x, y), (x + dx * s * 0.15, y - dy * s * 0.6), (x + dx * s, y - dy * s)), VERT, ep * 1.6)
    for sg in (-1, 1):
        saz(o, (x, y - s * 0.02), (x + sg * s * 0.34, y - s * 0.12), (x + sg * s * 0.46, y - s * 0.42), s * 0.042, VERT if g % 2 == 0 else TURQ, COBALT, 5)
        saz(o, (x, y - s * 0.04), (x + sg * s * 0.10, y - s * 0.30), (x + sg * s * 0.17, y - s * 0.50), s * 0.030, TURQ if g % 2 == 0 else VERT, COBALT, 0)
    for dx, dy, a, k, h in T:
        px, py = x + dx * s, y - dy * s
        if k == "t":
            tulipe(o, px, py, s * h, a)
        elif k == "o":
            oeillet(o, px, py, s * h, a, TOMATE if g % 2 == 0 else COBALT, COBALT if g % 2 == 0 else TURQ)
        else:
            rosette(o, px, py, s * h, 8, COBALT, TOMATE, None)
    rond(o, x, y, s * 0.028, COBALT)


@functools.lru_cache(8)
def _colonne(w, h, genre, g=0):
    """ornament of a page margin: panel of Iznik tiles, upright kilim band, or painted bouquet"""
    if genre == "carreaux":
        n = max(2, int(round(h / w)))
        S = h // n
        o = np.vstack([carreau(S, (i + g) % 2) for i in range(n)])
        o = cv2.copyMakeBorder(o, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=COBALT)
        return o, np.full(o.shape[:2], 255, np.uint8)
    if genre == "kilim":
        o = cv2.rotate(kilim(h, w, g, 1), cv2.ROTATE_90_CLOCKWISE)
        return o, np.full(o.shape[:2], 255, np.uint8)
    q = 2
    c = np.full((h * q, w * q, 3), (255, 0, 255), np.uint8)
    s = min(w * q * 1.05, h * q * 0.46)
    bouquet(c, w * q / 2, h * q * 0.50, s, g)
    c2 = cv2.flip(c, 0)
    c[h * q // 2 + int(s * 0.04) :] = c2[h * q // 2 + int(s * 0.04) :]
    m = (np.abs(c.astype(np.int16) - np.array((255, 0, 255), np.int16)).sum(2) > 110).astype(np.uint8) * 255
    c = cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.erode(cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA), np.ones((2, 2), np.uint8))
    return vernir(c, 4, 0.8), m


def _page_vide(W, H, g=1):
    o = papier(W, H, g).copy()
    e = max(1, int(H * 0.003))
    m = int(H * 0.028)
    cv2.rectangle(o, (m, m), (W - m - 1, H - m - 1), OR_SOMBRE, e)
    cv2.rectangle(o, (m + 3 * e, m + 3 * e), (W - m - 3 * e - 1, H - m - 3 * e - 1), COBALT, max(1, e // 2))
    return o


class Page:
    """illuminated page: one to three whole photos (never cropped: a face cannot be cut) laid on the paper in a border of tiles, kilim or gold;
    the place name on a plate straddling the bottom edge; an ornamented margin (orn = "carreaux" (tiles), "kilim", "bouquet") when there is only one photo; cote = side of the margin"""

    def __init__(s, ns, tr=None, fr=None, bord="iznik", orn="bouquet", cote="d", g=0):
        s.ns = [ns] if isinstance(ns, str) else list(ns)
        s.n = s.ns[0]
        s.tr, s.fr, s.bord, s.orn, s.cote, s.g = tr, fr, bord, orn, cote, g

    def _plan(s, W, H):
        R = [ratio(n) for n in s.ns]
        b = {"iznik": 0.038, "kilim": 0.046}.get(s.bord, 0.024) * H
        bas = 0.11 * H if (s.tr or s.fr) else 0.0
        L = []
        if len(s.ns) == 1:
            col = 0.17 * W if R[0] > 1 else 0.22 * W
            zone = W - col - 0.085 * W
            h = min(0.87 * H - 2 * b - bas * 0.35, (zone - 2 * b) / R[0])
            w = h * R[0]
            xc = (0.055 * W + zone / 2) if s.cote == "d" else (W - 0.055 * W - zone / 2)
            yc = (H - bas * 0.35) / 2
            L.append((int(xc - w / 2 - b), int(yc - h / 2 - b), int(w), int(h)))
            cw = int(min(col, 0.17 * W))
            ch = int(0.80 * H)
            cx = (xc + w / 2 + b + (W - 0.035 * W - (xc + w / 2 + b)) / 2) if s.cote == "d" else ((xc - w / 2 - b + 0.035 * W) / 2)
            return L, (int(cx - cw / 2), int((H - ch) / 2), cw, ch), (xc, yc + h / 2 + b)
        gap = 0.028 * W
        h = min(0.80 * H - 2 * b - bas * 0.5, (0.90 * W - gap * (len(R) - 1) - 2 * b * len(R)) / sum(R))
        tot = sum(h * r + 2 * b for r in R) + gap * (len(R) - 1)
        x = (W - tot) / 2
        yc = (H - bas * 0.5) / 2
        for i, r in enumerate(R):
            dy = (0.018 * H * (1 if i % 2 else -1)) if len(R) == 2 else 0
            L.append((int(x), int(yc - h / 2 - b + dy), int(h * r), int(h)))
            x += h * r + 2 * b + gap
        return L, None, (W / 2, yc + h / 2 + b + 0.012 * H)

    def _prep(s, W, H):
        return _page(tuple(s.ns), s.tr, s.fr, s.bord, s.orn, s.cote, s.g, W, H, s)

    def image(s, t, d, W, H, dessous=None):
        vide, blocs, fini = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        if t > 0.45 + 0.12 * len(blocs):
            o = fini
        else:
            o = vide.copy()
            for i, (bl, x, y) in enumerate(blocs):
                e = sort((t - i * 0.12) / 0.36, 3)
                if e <= 0:
                    continue
                k = 1 + 0.07 * (1 - e)
                b2 = cv2.resize(bl, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) if e < 1 else bl
                o = poser(
                    o, b2, np.full(b2.shape[:2], 255, np.uint8), x - (b2.shape[1] - bl.shape[1]) // 2, y - (b2.shape[0] - bl.shape[0]) // 2, min(1.0, e * 1.5)
                )
            o = s._plaque(o, W, H)
        return engine.zoomer(o, 1.0 + 0.030 * u)

    def _plaque(s, o, W, H):
        if s.tr or s.fr:
            img, al = _plaque(s.tr, s.fr, H)
            _, _, (px, py) = s._plan(W, H)
            o = poser(o, img, al, px - img.shape[1] / 2, min(py - img.shape[0] * 0.50, H * 0.975 - img.shape[0]))
        return o


@functools.lru_cache(6)
def _page(ns, tr, fr, bord, orn, cote, g, W, H, s):
    L, col, _ = s._plan(W, H)
    vide = _page_vide(W, H, 1 + g % 3)
    if col:
        ci, cm = _colonne(col[2], col[3], orn, g)
        vide = poser(vide, ci, cm, col[0] + (col[2] - ci.shape[1]) // 2, col[1] + (col[3] - ci.shape[0]) // 2, 1.0, 0.30 if orn != "bouquet" else 0)
    blocs = [(_bloc(n, w, h, bord, H), x, y) for n, (x, y, w, h) in zip(ns, L)]
    fini = vide.copy()
    for bl, x, y in blocs:
        fini = poser(fini, bl, np.full(bl.shape[:2], 255, np.uint8), x, y)
    return vide, blocs, s._plaque(fini, W, H)


# ---------------------------------------------------------------- title pages, medallions, şemse
def _arc(w, h):
    """mask of an ogee arcade (Ottoman arch) of w x h"""
    g = [(0, h), (0, h * 0.30), (w * 0.03, h * 0.19), (w * 0.16, h * 0.105), (w * 0.34, h * 0.062), (w * 0.44, h * 0.035), (w * 0.5, 0)]
    c = lisser(g, 8, False)
    c = np.vstack([c, (c * (-1, 1) + (w, 0))[::-1]])
    m = np.zeros((h, w), np.uint8)
    poly(m, c, 255)
    return m, c


@functools.lru_cache(8)
def _titre(tr, fr, n, date, ancre, g, W, H):
    o = _page_vide(W, H, 2).copy()
    w, h = int(0.335 * W), int(0.80 * H)
    p = _fit(n, w, h, 1.0, ancre).copy()
    m, c = _arc(w, h)
    ecoin = np.empty_like(p)
    ecoin[:] = COBALT
    ecoin = (ecoin * (1 + bruit(w, h, 3, 2)[..., None] * 0.16)).astype(np.uint8)
    for sg in (0, 1):
        x = w * 0.10 if sg == 0 else w * 0.90
        rosette(ecoin, x, h * 0.055, w * 0.070, 8, EMAIL, TOMATE, None)
        rond(ecoin, w * (0.26 if sg == 0 else 0.74), h * 0.030, w * 0.016, OR_CLAIR)
        rond(ecoin, w * (0.035 if sg == 0 else 0.965), h * 0.150, w * 0.016, OR_CLAIR)
    k = (m.astype(np.float32) / 255)[..., None]
    p = (p * k + ecoin * (1 - k)).astype(np.uint8)
    lig = np.zeros((h, w), np.float32)
    cv2.polylines(lig, [np.int32(c)], False, 1.0, max(3, int(H * 0.007)), cv2.LINE_AA)
    p = dorer(p, lig, 3)
    bl = _encadrer(p, "iznik", H)
    x0 = int(0.075 * W) if g % 2 == 0 else int(W - 0.075 * W - bl.shape[1])
    o = poser(o, bl, np.full(bl.shape[:2], 255, np.uint8), x0, (H - bl.shape[0]) // 2)
    xc = (x0 + bl.shape[1] + W * 0.965) / 2 if g % 2 == 0 else (x0 + W * 0.035) / 2
    larg = (W * 0.965 - x0 - bl.shape[1]) if g % 2 == 0 else (x0 - W * 0.035)
    s = H * 0.27
    c2 = np.full((H, W, 3), (255, 0, 255), np.uint8)
    bouquet(c2, xc, H * 0.375, s, g)
    mm = (np.abs(c2.astype(np.int16) - np.array((255, 0, 255), np.int16)).sum(2) > 110)[..., None]
    o = np.where(mm, vernir(c2, 5, 0.8), o)
    T = 0.092
    while larg_px(maj(tr), T * H, "lum", 0.08) > larg * 0.76:
        T *= 0.96
    cw = min(larg * 0.94, larg_px(maj(tr), T * H, "lum", 0.08) + H * 0.20)
    o = cartouche(o, int(xc - cw / 2), int(H * 0.435), int(xc + cw / 2), int(H * 0.435 + max(T, 0.07) * H * 1.75))
    yt = H * 0.435 + max(T, 0.07) * H * 1.75
    e = max(1, int(H * 0.003))
    cv2.line(o, (int(xc - larg * 0.22), int(H * 0.835)), (int(xc - H * 0.03), int(H * 0.835)), OR_SOMBRE, e, cv2.LINE_AA)
    cv2.line(o, (int(xc + H * 0.03), int(H * 0.835)), (int(xc + larg * 0.22), int(H * 0.835)), OR_SOMBRE, e, cv2.LINE_AA)
    rosette(o, xc, H * 0.835, H * 0.018, 8, COBALT, TOMATE, None)
    return o, xc, T, yt


class Titre:
    """title page of a chapter: a photo under an Ottoman arcade bordered with tiles; opposite, an Iznik bouquet, the Turkish name in a gilded cartouche, its French translation, the date in both languages"""

    def __init__(s, tr, fr, n, date=None, ancre=None, g=0):
        s.tr, s.fr, s.n, s.date, s.ancre, s.g = tr, fr, n, date, ancre, g

    def image(s, t, d, W, H, dessous=None):
        o, xc, T, yt = _titre(s.tr, s.fr, s.n, s.date, s.ancre, s.g, W, H)
        o = o.copy()
        re = d - t
        hc = max(T, 0.07) * 1.75
        o = ecrire(o, maj(s.tr), xc / W, 0.435 + hc / 2 + T * 0.22, T, "lum", coul=ENCRE, t=t - 0.15, sortie=9.0, inter=0.08, pas=0.035)
        o = ecrire(o, s.fr, xc / W, yt / H + 0.085, 0.066, "ital", coul=C("#3a2416"), t=t - 0.55, sortie=9.0, pas=0.014)
        if s.date:
            o = ecrire(o, s.date, xc / W, 0.905, 0.040, "bask", coul=SEPIA, t=t - 0.9, sortie=9.0, inter=0.04, pas=0.008)
        return engine.zoomer(o, 1.0 + 0.028 * min(1.0, t / max(d, 0.1)))


def _rond_photo(n, r, cx, cy, k):
    """round portrait: disc of radius r pixels taken from the photo n, centered on (cx, cy) (fractions of the photo), k = share of the height of the photo covered by the diameter"""
    a = photo(n, 2400)
    h, w = a.shape[:2]
    R = k * h / 2
    S = r / R
    M = np.float32([[S, 0, r - cx * w * S], [0, S, r - cy * h * S]])
    p = cv2.warpAffine(a, M, (2 * r, 2 * r), flags=cv2.INTER_AREA if S < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return vif(p)


def anneau_pigeonnier(o, x, y, r, g=0):
    """crown painted in red, by hand, as around the dovecotes of the Çat valley: two circles, cells, a hook in each cell"""
    R = C("#a23c2c")
    rg = np.random.default_rng(g)
    ep = max(2.0, r * 0.022)
    t = np.linspace(0, 2 * math.pi, 120)
    for k, rr in enumerate((1.06, 1.30)):
        w = 1 + 0.008 * np.sin(t * 5 + g + k) + 0.006 * np.sin(t * 11 + 2 * g)
        trait(o, np.stack([x + r * rr * w * np.cos(t), y + r * rr * w * np.sin(t)], 1), R, ep * (1.15 if k == 0 else 1.0), True)
    n = 18
    for i in range(n):
        a = 2 * math.pi * (i + rg.uniform(-0.08, 0.08)) / n
        trait(o, [(x + r * 1.07 * math.cos(a), y + r * 1.07 * math.sin(a)), (x + r * 1.30 * math.cos(a), y + r * 1.30 * math.sin(a))], R, ep * 0.9)
        b = a + math.pi / n
        u = np.array([math.cos(b), math.sin(b)])
        v = np.array([-u[1], u[0]])
        c0 = np.array([x, y]) + u * r * 1.18
        s_ = r * 0.042
        if i % 2 == 0:
            trait(o, [c0 - v * s_ + u * s_, c0 - v * s_ - u * s_, c0 + v * s_ - u * s_, c0 + v * s_ + u * s_], R, ep * 0.8)
        else:
            trait(o, [c0 - v * s_ - u * s_, c0 + v * s_ - u * s_, c0 + v * s_ + u * s_, c0 - v * s_ + u * s_], R, ep * 0.8, True)


@functools.lru_cache(4)
def _medaillons(P, W, H, g):
    o = _page_vide(W, H, 3).copy()
    n = len(P)
    r = int(min(H * 0.235, W * 0.78 / n / 2.45))
    L = []
    for i, (nn, cx, cy, k) in enumerate(P):
        x = int(W * (0.5 + (i - (n - 1) / 2) * (0.90 / n)))
        y = int(H * (0.415 + (0.03 if i % 2 else -0.02)))
        c = np.full((H, W, 3), (255, 0, 255), np.uint8)
        anneau_pigeonnier(c, x, y, r, g + i)
        mm = np.abs(c.astype(np.int16) - np.array((255, 0, 255), np.int16)).sum(2) > 110
        c = _trembler(c, H * 2, 30 + i)
        mm = cv2.GaussianBlur((np.abs(c.astype(np.int16) - np.array((255, 0, 255), np.int16)).sum(2) > 110).astype(np.float32), (0, 0), 0.7)[..., None]
        ov = o * (1 - mm) + np.array(C("#a23c2c"), np.float32) * (1 + bruit(W, H, 2, i)[..., None] * 0.25) * mm
        ov = np.clip(ov, 0, 255).astype(np.uint8)
        p = _rond_photo(nn, r, cx, cy, k)
        al = np.zeros((2 * r, 2 * r), np.uint8)
        cv2.circle(al, (r, r), r - 1, 255, -1, cv2.LINE_AA)
        ov = poser(ov, p, al, x - r, y - r, 1.0, 0.0)
        lig = np.zeros((H, W), np.float32)
        cv2.circle(lig, (x, y), r, 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        ov = dorer(ov, lig, 3 + i)
        cv2.circle(ov, (x, y), r + max(2, int(H * 0.004)), OR_SOMBRE, max(1, int(H * 0.002)), cv2.LINE_AA)
        zone = np.zeros((H, W), np.float32)
        cv2.circle(zone, (x, y), int(r * 1.42), 1.0, -1)
        L.append((ov, x, y, zone))
    return o, L, r


class Medaillons:
    """the girls in illuminated medallions: round portraits ringed with gold, in the red crown of the painted dovecotes; they open one by one, in time with the music. P = [(photo, cx, cy, share of the height), …]"""

    def __init__(s, P, tr=None, fr=None, pas=0.6, g=0):
        s.P, s.tr, s.fr, s.pas, s.g = tuple(P), tr, fr, pas, g
        s.ns = [p[0] for p in P]

    def image(s, t, d, W, H, dessous=None):
        o, L, r = _medaillons(s.P, W, H, s.g)
        o = o.copy()
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        for i, (ov, cx, cy, zone) in enumerate(L):
            e = sort((t - 0.15 - i * s.pas) / 0.40, 3)
            if e <= 0:
                continue
            k = (np.clip((r * 1.5 * e - np.hypot(x - cx, y - cy)) / (r * 0.04) + (40 if e >= 1 else 0), 0, 1) * zone)[..., None]
            o = (o * (1 - k) + ov * k).astype(np.uint8)
        if s.tr or s.fr:
            img, al = _plaque(s.tr, s.fr, H, 0.056)
            e = sort((t - 0.2) / 0.4)
            o = poser(o, img, al, W / 2 - img.shape[1] / 2, H * 0.955 - img.shape[0], e)
        return engine.zoomer(o, 1.0 + 0.025 * min(1.0, t / max(d, 0.1)))


@functools.lru_cache(2)
def _semse_page(n, cx, cy, k, W, H, cote):
    o = _page_vide(W, H, 2).copy()
    r = int(H * 0.255)
    x, y = int(W * 0.37), int(H * 0.50)
    o = semse(o, x, y, r)
    for sg in (-1, 1):
        yy = y + sg * r * 1.86
        c = np.zeros((H, W), np.uint8)
        poly(c, place(lame((0, -0.5), (0, 0), (0, 0.5), 0.26, n=20, pointe=1.0), x, yy, r * 0.34), 255)
        o = dorer(o, c.astype(np.float32) / 255, 5)
        poly(o, place(lame((0, -0.5), (0, 0), (0, 0.5), 0.26, n=20, pointe=1.0), x, yy, r * 0.22), COBALT)
        rond(o, x, yy, r * 0.028, OR_CLAIR)
    p = _rond_photo(n, r, cx, cy, k)
    al = np.zeros((2 * r, 2 * r), np.uint8)
    cv2.circle(al, (r, r), r - 1, 255, -1, cv2.LINE_AA)
    o = poser(o, p, al, x - r, y - r, 1.0, 0.0)
    cv2.circle(o, (x, y), r, OR_SOMBRE, max(2, int(H * 0.004)), cv2.LINE_AA)
    return o


class Semse:
    """the guide's page: her portrait at the heart of a şemse, the gilded sun medallion of illuminated books. No other page of the film has this ornament."""

    def __init__(s, n, cx, cy, k, tr=None, fr=None):
        s.n, s.cx, s.cy, s.k, s.tr, s.fr = n, cx, cy, k, tr, fr

    def image(s, t, d, W, H, dessous=None):
        o = _semse_page(s.n, s.cx, s.cy, s.k, W, H, "m").copy()
        if s.tr or s.fr:
            img, al = _plaque(s.tr, s.fr, H, 0.064)
            o = poser(o, img, al, W * 0.775 - img.shape[1] / 2, H * 0.50 - img.shape[0] / 2, sort((t - 0.5) / 0.5))
        return engine.zoomer(o, 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))


# ---------------------------------------------------------------- the finale: frieze of friends, wall of tiles, ring of heads
@functools.lru_cache(2)
def _frise(ns, hp, H):
    T = []
    for n in ns:
        T.append(_encadrer(_fit(n, int(hp * ratio(n)), hp), "or", H))
    return T


class Frise:
    """the friends parade: the evening photos pass in procession between two kilims sliding in opposite directions, each one sways in time with the music"""

    def __init__(s, ns, tr=None, fr=None, pas=0.6, hauteur=0.60):
        s.ns, s.tr, s.fr, s.pas, s.hh = tuple(ns), tr, fr, pas, hauteur

    def image(s, t, d, W, H, dessous=None):
        T = _frise(s.ns, int(H * s.hh), H)
        hk = int(H * 0.135)
        K = kilim(W * 2, hk, 0, 1)
        o = papier(W, H, 2).copy()
        u = min(1.0, t / max(d, 0.1))
        per = 17 * hk / (17 + 8)
        dx = int((t * H * 0.05) % (per * 4))
        o[:hk] = K[:, dx : dx + W]
        o[H - hk :] = K[::-1, W - dx : 2 * W - dx]
        gap = int(H * 0.09)
        tot = sum(a.shape[1] for a in T) + gap * (len(T) - 1)
        x = W * 0.5 - T[0].shape[1] / 2 - (tot - T[0].shape[1] / 2 - T[-1].shape[1] / 2) * engine._va(u)
        for i, a in enumerate(T):
            h, w = a.shape[:2]
            if -w * 1.2 < x < W + w * 0.2:
                ph = t / s.pas * math.pi + i * 1.3
                ang = 3.2 * math.sin(ph)
                saut = abs(math.sin(ph)) * H * 0.022
                M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
                M[0, 2] += x
                M[1, 2] += (H - h) / 2 - saut
                al = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
                sh = cv2.GaussianBlur(
                    cv2.warpAffine(np.full((h, w), 255, np.uint8), M + np.float32([[0, 0, H * 0.006], [0, 0, H * 0.014 + saut * 0.5]]), (W, H)),
                    (0, 0),
                    H * 0.012,
                )
                o = (o * (1 - 0.40 * sh[..., None].astype(np.float32) / 255)).astype(np.uint8)
                photos.coller(o, cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR), al, 0, 0)
            x += w + gap
        if s.tr or s.fr:
            img, al = _plaque(s.tr, s.fr, H, 0.056)
            e = sort((t - 0.3) / 0.4) * min(1.0, max(0.0, (d - t - 1.2) / 0.3)) if d > 4 else sort((t - 0.3) / 0.4)
            o = poser(o, img, al, W / 2 - img.shape[1] / 2, H - hk * 0.5 - img.shape[0] / 2, e)
        return o


def _visage(n, i, S, k=2.1):
    """square of S pixels around the i-th face of the photo n (from left to right), with hair, chin and a little room: k = side of the square in face heights"""
    V = sorted(IDX[n]["visages"], key=lambda b: b[0])
    b = V[i]
    a = photo(n, 2400)
    h, w = a.shape[:2]
    c = k * max(b[3] * h, b[2] * w)
    cx, cy = (b[0] + b[2] / 2) * w, (b[1] + b[3] * 0.42) * h
    c = min(c, 2 * min(cx, w - cx), 2 * min(cy, h - cy) * 1.0)
    M = np.float32([[S / c, 0, S / 2 - cx * S / c], [0, S / c, S / 2 - cy * S / c]])
    return vif(cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))


@functools.lru_cache(2)
def _mur(F, cols, rangs, W, H):
    S = int(min(W * 0.94 / cols, H * 0.90 / rangs))
    T, V = [], []
    for i in range(cols * rangs):
        T.append(carreau(S, (i % cols + i // cols) % 2))
        f = F[i % len(F)]
        v = _visage(f[0], f[1], S, f[2] if len(f) > 2 else 2.1).copy()
        e = max(2, S // 40)
        cv2.rectangle(v, (0, 0), (S - 1, S - 1), COBALT, e)
        cv2.rectangle(v, (e, e), (S - 1 - e, S - 1 - e), EMAIL, max(1, e // 2))
        V.append(v)
    fond = np.empty((H, W, 3), np.uint8)
    fond[:] = C("#1a2f66")
    fond = (fond * (1 + bruit(W, H, 3, 2)[..., None] * 0.2)).astype(np.uint8)
    return S, T, V, fond


class Mur:
    """the tile wall: Iznik tiles flip over one by one, in time with the music, and behind each one there is a friend. F = [(photo, number of the face from left to right), …]"""

    def __init__(s, F, cols=5, rangs=3, pas=0.6, tous=0.5, tr=None, fr=None, g=0):
        s.F, s.cols, s.rangs, s.pas, s.tous, s.tr, s.fr, s.g = tuple(tuple(f) for f in F), cols, rangs, pas, tous, tr, fr, g
        s.ns = [f[0] for f in F]

    def image(s, t, d, W, H, dessous=None):
        S, T, V, fond = _mur(s.F, s.cols, s.rangs, W, H)
        o = fond.copy()
        n = s.cols * s.rangs
        ordre = np.random.default_rng(4 + s.g).permutation(n)
        x0, y0 = (W - S * s.cols) // 2, (H - S * s.rangs) // 2
        for j, i in enumerate(ordre):
            p = min(1.0, max(0.0, (t - 0.35 - j * s.pas * s.tous) / 0.38))
            face = T[i] if p < 0.5 else V[i]
            k = abs(math.cos(p * math.pi))
            w = max(1, int(S * k))
            xx, yy = x0 + (i % s.cols) * S, y0 + (i // s.cols) * S
            if w < S:
                f2 = cv2.resize(face, (w, S), interpolation=cv2.INTER_AREA)
                f2 = cv2.convertScaleAbs(f2, alpha=0.55 + 0.45 * k)
                o[yy : yy + S, xx + (S - w) // 2 : xx + (S - w) // 2 + w] = f2
            else:
                o[yy : yy + S, xx : xx + S] = face
        if s.tr or s.fr:
            img, al = _plaque(s.tr, s.fr, H, 0.066)
            e = sort((t - 0.35 - n * s.pas * s.tous - 0.2) / 0.35)
            o = poser(o, img, al, W / 2 - img.shape[1] / 2, H / 2 - img.shape[0] / 2, e, 0.6)
        return engine.zoomer(o, 1.0 + 0.02 * min(1.0, t / max(d, 0.1)))


class Derviche:
    """the ring: the photo of the heads in a circle slowly turns on a large kilim, like a dervish; the photo stays whole, nobody is cut"""

    def __init__(s, n, pas=0.6, tours=1.0, hauteur=0.56, tr=None, fr=None):
        s.n, s.pas, s.tours, s.hh, s.tr, s.fr = n, pas, tours, hauteur, tr, fr

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        K = kilim(int(W * 1.3), int(H * 1.3), 1, 5)
        o = cv2.convertScaleAbs(engine.zoomer(K[int(H * 0.15) : int(H * 0.15) + H, int(W * 0.15) : int(W * 0.15) + W], 1.02 + 0.05 * u), alpha=0.62)
        hp = int(H * s.hh)
        a = _encadrer(_fit(s.n, int(hp * ratio(s.n)), hp), "or", H)
        h, w = a.shape[:2]
        ang = -360 * s.tours * engine._va(u)
        k = 1 + 0.05 * abs(math.sin(t / s.pas * math.pi))
        e = sort(t / 0.5, 3)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k * (0.6 + 0.4 * e) * (1 + 0.45 * lisse((u - 0.86) / 0.14)))
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H / 2 - h / 2
        al = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
        sh = cv2.GaussianBlur(cv2.warpAffine(np.full((h, w), 255, np.uint8), M + np.float32([[0, 0, H * 0.008], [0, 0, H * 0.018]]), (W, H)), (0, 0), H * 0.016)
        o = (o * (1 - 0.55 * sh[..., None].astype(np.float32) / 255)).astype(np.uint8)
        photos.coller(o, cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR), al, 0, 0)
        return etiqueter(o, s.tr, s.fr, t, d - t)


# ---------------------------------------------------------------- transitions
def carreaux(A, B, e):
    """the tiles flip over one by one, diagonally: the image leaves tile by tile, the whole screen becomes an Iznik wall, then each tile flips over to the new image"""
    H, W = A.shape[:2]
    cols = 8
    S = W // cols
    rangs = int(math.ceil(H / S))
    o = np.empty_like(A)
    o[:] = C("#b7ab90")
    T = [carreau(S, 0), carreau(S, 1)]
    rg = np.random.default_rng(2).random((rangs, cols))
    for j in range(rangs):
        for i in range(cols):
            dl = i / cols * 0.66 + j / rangs * 0.26 + rg[j, i] * 0.08
            p1 = min(1.0, max(0.0, (e - dl * 0.30) / 0.20))
            p2 = min(1.0, max(0.0, (e - 0.50 - dl * 0.30) / 0.20))
            y0, x0 = j * S, i * S
            hh = min(S, H - y0)
            tile = T[(i + j) % 2][:hh]
            if p2 > 0:
                face, kk = (tile, math.cos(p2 * math.pi)) if p2 < 0.5 else (B[y0 : y0 + hh, x0 : x0 + S], -math.cos(p2 * math.pi))
            else:
                face, kk = (A[y0 : y0 + hh, x0 : x0 + S], math.cos(p1 * math.pi)) if p1 < 0.5 else (tile, -math.cos(p1 * math.pi))
            w = max(1, int(S * kk))
            if w >= S - 1:
                o[y0 : y0 + hh, x0 : x0 + S] = face
            else:
                f2 = cv2.convertScaleAbs(cv2.resize(face, (w, hh), interpolation=cv2.INTER_AREA), alpha=0.62 + 0.38 * kk)
                o[y0 : y0 + hh, x0 + (S - w) // 2 : x0 + (S - w) // 2 + w] = f2
    return o


def kilim_tr(A, B, e):
    """a kilim unrolls across the screen: the roll moves forward, leaving the new image behind it"""
    H, W = A.shape[:2]
    bw = int(W * 0.15)
    K = cv2.rotate(kilim(H, bw, 1, 1), cv2.ROTATE_90_CLOCKWISE)
    x = int(-bw + (W + bw) * lisse(e))
    o = A.copy()
    c = max(0, min(W, x))
    o[:, :c] = B[:, :c]
    xs = np.linspace(-1, 1, bw, dtype=np.float32)
    cyl = (0.45 + 0.65 * np.sqrt(np.clip(1 - xs * xs, 0, 1)))[None, :, None]
    Kc = np.clip(K * cyl, 0, 255).astype(np.uint8)
    a0, a1 = max(0, x), min(W, x + bw)
    if a1 > a0:
        o[:, a0:a1] = Kc[:, a0 - x : a1 - x]
    s0, s1 = max(0, x - bw // 3), max(0, min(W, x))
    if s1 > s0:
        g = (
            np.linspace(1.0, 0.55, s1 - s0, dtype=np.float32)[None, :, None]
            if s0 > 0
            else np.linspace(1.0, 0.55, bw // 3, dtype=np.float32)[None, -(s1 - s0) :, None]
        )
        o[:, s0:s1] = (o[:, s0:s1] * g).astype(np.uint8)
    return o


def page_tr(A, B, e):
    """the page turns: the fold moves from right to left, the paper back of the page is visible, the next page is underneath"""
    H, W = A.shape[:2]
    xf = int(W * (1 - lisse(e) * 1.0) * 1.0)
    xf = int(W - (W * 1.0) * lisse(e))
    o = A.copy()
    if xf < W:
        o[:, xf:] = B[:, xf:]
        l = min(W - xf, W // 3)
        g = np.linspace(0.55, 1.0, l, dtype=np.float32)[None, :, None]
        o[:, xf : xf + l] = (o[:, xf : xf + l] * g).astype(np.uint8)
    lw = min(W - xf, int(W * 0.5 * (1 - abs(2 * lisse(e) - 1)) + 2))
    x0 = max(0, xf - lw)
    if xf > x0:
        dos = papier(W, H, 3)[:, : xf - x0].astype(np.float32)
        g = np.linspace(0.80, 1.06, xf - x0, dtype=np.float32) ** 1.5
        o[:, x0:xf] = np.clip(dos * g[None, :, None], 0, 255).astype(np.uint8)
        s0 = max(0, x0 - W // 14)
        if x0 > s0:
            o[:, s0:x0] = (o[:, s0:x0] * np.linspace(1.0, 0.62, x0 - s0, dtype=np.float32)[None, :, None]).astype(np.uint8)
    return o


@functools.lru_cache(2)
def _rideau(W, H):
    lw = W // 2 + 2
    xs = np.arange(lw, dtype=np.float32)
    plis = (0.55 + 0.45 * np.cos(xs / lw * math.pi * 13.0)) * (0.70 + 0.30 * np.cos(xs / lw * math.pi * 3.1 + 1.0))
    r = np.array(C("#8f1f24"), np.float32)[None, None, :] * (0.42 + 0.75 * plis)[None, :, None] * np.ones((H, 1, 1), np.float32)
    r *= np.linspace(1.05, 0.80, H, dtype=np.float32)[:, None, None]
    r = np.clip(r, 0, 255).astype(np.uint8)
    e = max(3, H // 90)
    m = np.zeros((H, lw), np.float32)
    m[:, lw - 3 * e : lw - e] = 1
    m[H - 5 * e : H - 3 * e, :] = 1
    r = dorer(r, m, 4)
    return r


def rideau(A, B, e):
    """the red theater curtain closes on the image then opens on the next one"""
    H, W = A.shape[:2]
    R = _rideau(W, H)
    lw = R.shape[1]
    f = lisse(e / 0.42) if e < 0.5 else 1 - lisse((e - 0.58) / 0.42)
    o = (A if e < 0.5 else B).copy()
    k = int(lw * f)
    if k > 0:
        o[:, :k] = R[:, lw - k :]
        o[:, W - k :] = R[:, lw - k :][:, ::-1]
    return o


@functools.lru_cache(2)
def _champ(W, H):
    q = max(1, H // 720)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    u = x / W + 0.9 * bruit(W, H, 180 * q, 1) + 0.25 * bruit(W, H, 60 * q, 2)
    v = y / H + 0.9 * bruit(W, H, 180 * q, 3) + 0.25 * bruit(W, H, 60 * q, 4)
    for i in range(3):
        u, v = u + 0.07 * np.sin(v * (14 + 6 * i) + i), v + 0.05 * np.sin(u * (11 + 5 * i) + 2 * i)
    f = (np.sin(u * 16) * np.cos(v * 13) + 1) / 2
    pap = np.array(PAPIER, np.float32)
    P = np.array([pap, pap, C("#5d6f86"), pap, C("#a9805a"), pap, C("#8a5a50"), pap, C("#7f9a94"), pap], np.float32)
    idx = f * (len(P) - 1)
    i0 = np.clip(idx.astype(int), 0, len(P) - 2)
    tt = (idx - i0)[..., None]
    marbre = P[i0] * (1 - tt) + P[i0 + 1] * tt
    marbre = pap + (marbre - pap) * 0.55
    front = x / W + 0.35 * bruit(W, H, 220 * q, 5) + 0.08 * bruit(W, H, 40 * q, 6)
    return marbre, front


def ebru(A, B, e):
    """marbled paper, in muted tones: the marbling passes across, carries A away and leaves B behind (only once in the film)"""
    H, W = A.shape[:2]
    marbre, front = _champ(W, H)
    a = np.clip((front - (e * 2.0 - 0.45)) / 0.05, 0, 1)[..., None]
    b = np.clip((front - (e * 2.0 - 0.80)) / 0.05, 0, 1)[..., None]
    return (A * a + marbre * (b - a) + B * (1 - b)).astype(np.uint8)


def nazar_tr(A, B, e):
    """the blue eye: a nazar grows in the middle of the image, its pupil opens on the next one"""
    H, W = A.shape[:2]
    x, y = W / 2, H / 2
    R = H * 0.30 * sort(e / 0.38, 3) if e < 0.42 else H * 0.30 * math.exp((e - 0.42) / 0.58 * math.log(19.0))
    o = A.copy()
    if R < 2:
        return o
    sh = np.zeros((H, W), np.uint8)
    if R < H:
        cv2.circle(sh, (int(x + R * 0.04), int(y + R * 0.07)), int(R * 1.03), 255, -1, cv2.LINE_AA)
        o = (o * (1 - 0.35 * cv2.GaussianBlur(sh, (0, 0), H * 0.012)[..., None].astype(np.float32) / 255)).astype(np.uint8)
    for rr, c in ((1.0, C("#16307c")), (0.62, C("#f4f4ee")), (0.42, C("#56b4dc"))):
        cv2.circle(o, (int(x), int(y)), int(min(R * rr, 3 * W)), c, -1, cv2.LINE_AA)
    if R < H * 1.5:
        ovale(o, x - R * 0.46, y - R * 0.56, R * 0.24, R * 0.10, C("#7f9ad8"), -38)
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (int(x), int(y)), int(min(R * 0.20, 3 * W)), 255, -1, cv2.LINE_AA)
    if e < 0.42:
        cv2.circle(o, (int(x), int(y)), int(R * 0.20), C("#10141e"), -1, cv2.LINE_AA)
        return o
    k = lisse((e - 0.42) / 0.10)
    mm = (m.astype(np.float32) / 255)[..., None]
    return (o * (1 - mm) + (B * k + np.array(C("#10141e"), np.float32) * (1 - k)) * mm).astype(np.uint8)


engine.EXTRA.update(nazar=nazar_tr, carreaux=carreaux, kilim=kilim_tr, page=page_tr, rideau=rideau, ebru=ebru)
