"""mini.py: « la miniature ottomane » ("the Ottoman miniature"; Cappadocia, version C). The film is a travel notebook illuminated in the Turkish manner.
Everything is drawn here, in code (no external image, no AI): paper, Iznik tiles (tulips, carnations, rosettes), kilims (hooked lozenges), nazar, gilded cartouches,
şemse (radiating medallion), and a map painted in the manner of Matrakçı Nasuh (scale-like hills, villages in three-quarter view, fairy chimneys, hot-air balloons).

Views:
- FullFrame: full-screen photo, place name on a paper label;
- Page: photos laid on an illuminated page;
- Titre: chapter page (Turkish cartouche + French translation);
- Carte: the painted map fills in, stage by stage;
- Medallions: the girls, in illuminated round medallions;
- Semse: the guide's page, her portrait in a şemse;
- Frieze: the friends parade between two kilims;
- Wall: wall of tiles that flip over to reveal the faces;
- Dervish: the ring of heads that turns.
Transitions: tiles (the tiles flip over one by one), kilim (a kilim unrolls), page (the page turns), rideau (the red curtain), ebru (muted marbling, in small doses),
nazar (the blue eye opens on the next image)."""

import cv2, numpy as np, math, functools, os
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.image import enhance
from atelier.grading import enhance_cache, palette, per_photo, skin
from atelier.textures import noise, paper, pigment
from atelier.text import casing, glyphs, plates
from atelier.views import flip_tiles, framed_page, full_frame, medallions, parade, whirl
from atelier.framing import window
from atelier.compose import spline, subpixel
from atelier.maps import painted_map, pictograms
from atelier.core.engine import smooth, ease_out, write_text, text_width
from atelier.core.photos import photo, view, framing, IDX, D
from atelier.themes.bright import Mosaic, Scatter, Punch, bright_grade, upright

# names from before the translation, for montages that star-import this module

RAW = set()  # photos that must not be enhanced


def _enhanced(a, n):
    return enhance_cache.enhanced(a, n, f"{D}/work/enhanced", RAW)


photos.IMPROVE = _enhanced

WARMTH = {}  # photos taken in the shade, bluish: name -> (warming, gamma); (8, .85) warms and brightens a little
EVENING = {}  # flash photos whose skin tones turn pink-magenta: name -> strength of evening() (1 = full correction)


evening = skin.evening  # evening flash photos: pink or magenta skin brought back towards a flesh tone


_photo0 = photo


@functools.lru_cache(12)
def photo(n, L):
    """photo from the atelier; the photos listed in WARMTH are warmed, the evening photos listed in EVENING get their skin tones corrected"""
    return per_photo.adjust(_photo0(n, L), n, warmth=WARMTH, evenings=EVENING)


C = palette.bgr  # color "#rrggbb" -> (b, g, r)


COBALT, TURQ, TOMATO, GREEN, ENAMEL = C("#1f3d8c"), C("#2e9a9c"), C("#bf4630"), C("#3f7d55"), C("#f3efe3")
GOLD, GOLD_LIGHT, GOLD_DARK, INK, PAPER = C("#c39a3c"), C("#ecd58a"), C("#8a6420"), C("#2a1c12"), C("#eee2c4")
MADDER, INDIGO, OCHRE, IVORY, BROWN, OLIVE = C("#9a3226"), C("#27365c"), C("#c88f3e"), C("#e8dbbd"), C("#3a2618"), C("#6f7443")


upper_case = casing.turkish_upper


# ---------------------------------------------------------------- drawing tools
poly, stroke, disc, oval = subpixel.fill, subpixel.stroke, subpixel.disc, subpixel.ellipse  # shapes drawn to a sixteenth of a pixel
bez = subpixel.quadratic  # bez(p0, p1, p2, n=14): quadratic curve


def smoothed(pts, n=8, closed=True):
    """Catmull-Rom curve through the points (closed unless closed=False)"""
    return spline.catmull_rom(pts, n, "closed" if closed else "clamp")


blade = subpixel.blade  # blade-shaped leaf along a curve (tulip petal, saz leaf); teeth = serrated leaf
place = subpixel.placed  # points in local units (y upwards) -> pixels: scale s, rotation ang (degrees, 0 = upwards)


def cell_noise(W, H, k, g=0):
    return noise.cells(W, H, k, g)


def pil_text(o, s, x, y, T, name="lum", colour=INK, anchor="mm", spacing=0.0, halo=None, alpha=1.0):
    """text placed all at once (map, labels); x, y in pixels, T font height in pixels; halo = light color around the letters"""
    return glyphs.spaced(o, s, x, y, T, name, colour, anchor, spacing, halo, alpha)


spaced_width = glyphs.spaced_width  # spaced_width(s, T, name="lum", spacing=0.0): width in pixels


# ---------------------------------------------------------------- paper, gold
def paper_stock(W, H, g=1):
    """grained cream paper of this look: pale clouds, fibers, slightly warmer edges (kept in memory: copy it before drawing)"""
    return paper.grained(W, H, g, PAPER)


def gild(o, m, g=4):
    """fills the mask m (0-1) with the gold of this look: flat golden ochre, cloudy highlights and shadows, a small sparkle"""
    return pigment.gild(o, m, g, GOLD, GOLD_LIGHT)


apply_varnish = pigment.uneven  # makes a flat-color drawing look more "painted"


# ---------------------------------------------------------------- Iznik flowers
def tulip(o, x, y, s, ang=0.0, colour=TOMATO, border=COBALT):
    """Iznik tulip: three blade-shaped petals, the two outer ones spread apart; s = height"""
    P = [
        blade((0, 0.02), (-0.46, 0.40), (-0.30, 1.0), 0.15, tip=0.62),
        blade((0, 0.02), (0.46, 0.40), (0.30, 1.0), 0.15, tip=0.62),
        blade((0, 0.0), (0, 0.5), (0, 1.06), 0.19, tip=0.7),
    ]
    for p in P:
        poly(o, place(p, x, y, s, ang), colour)
    for p in P:
        stroke(o, place(p, x, y, s, ang), border, max(1.0, s * 0.028), True)
    stroke(o, place(bez((0, 0.16), (0, 0.4), (0, 0.78)), x, y, s, ang), ENAMEL, max(1.0, s * 0.03))
    for sg in (-1, 1):
        poly(o, place(blade((0, 0.0), (sg * 0.16, 0.02), (sg * 0.24, 0.22), 0.055), x, y, s, ang), GREEN)


def carnation(o, x, y, s, ang=0.0, colour=TOMATO, border=COBALT):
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
        poly(o, place(p, x, y, s, ang), colour)
        stroke(o, place(p, x, y, s, ang), border, max(1.0, s * 0.022), True)
    p = blade((0, -0.02), (0, 0.15), (0, 0.36), 0.12, tip=1.0)
    poly(o, place(p, x, y, s, ang), GREEN)
    stroke(o, place(p, x, y, s, ang), border, max(1.0, s * 0.022), True)


def rosette(o, x, y, r, n=8, colour=COBALT, heart=TOMATO, border=None, ang=0.0):
    for k in range(n):
        a = ang + 360 * k / n
        p = blade((0, 0.22), (0, 0.6), (0, 1.0), 0.30, tip=1.25)
        poly(o, place(p, x, y, r, a), colour)
        if border is not None:
            stroke(o, place(p, x, y, r, a), border, max(1.0, r * 0.035), True)
    disc(o, x, y, r * 0.30, ENAMEL)
    disc(o, x, y, r * 0.20, heart)


def saz(o, p0, p1, p2, width, colour=GREEN, border=COBALT, teeth=5):
    p = blade(p0, p1, p2, width, n=26, teeth=teeth, tip=0.75)
    poly(o, p, colour)
    if border is not None:
        stroke(o, p, border, max(1.0, width * 0.12), True)


def _enamel(W, H, g=3):
    o = np.empty((H, W, 3), np.float32)
    o[:] = ENAMEL
    o *= (1 + cell_noise(W, H, max(4, H // 3), g) * 0.035)[..., None]
    return o.astype(np.uint8)


@functools.lru_cache(8)
def tile(S, g=0):
    """an Iznik tile of S pixels: cobalt rosette in the center, four red tulips towards the corners, saz leaves, quarter turquoise rosettes in the corners (they close up from tile to tile)"""
    q = 3 if S < 400 else 2
    s = S * q
    o = _enamel(s, s, 3 + g)
    for cx, cy in ((0, 0), (s, 0), (0, s), (s, s)):
        rosette(o, cx, cy, s * 0.20, 8, TURQ, COBALT, COBALT, 22.5)
    for cx, cy in ((s / 2, 0), (s / 2, s), (0, s / 2), (s, s / 2)):
        disc(o, cx, cy, s * 0.055, COBALT)
        disc(o, cx, cy, s * 0.028, ENAMEL)
    c = s / 2
    for k in range(4):
        a = 45 + 90 * k
        r = math.radians(a)
        dx, dy = math.sin(r), -math.cos(r)
        stroke(o, [(c + dx * s * 0.10, c + dy * s * 0.10), (c + dx * s * 0.23, c + dy * s * 0.23)], GREEN, s * 0.016)
        tulip(o, c + dx * s * 0.20, c + dy * s * 0.20, s * 0.22, a)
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
                TURQ if g % 2 else GREEN,
            )
    rosette(o, c, c, s * 0.135, 8, COBALT, TOMATO, None, 0)
    o = cv2.resize(o, (S, S), interpolation=cv2.INTER_AREA)
    o = apply_varnish(o, 11 + g, 0.8)
    e = max(1, S // 90)
    cv2.rectangle(o, (0, 0), (S - 1, S - 1), C("#b9ae96"), e)
    return o


@functools.lru_cache(16)
def iznik_frieze(L, h, g=0):
    """tile band of length L and height h: wavy stem, alternating tulips and carnations, cobalt and turquoise rules"""
    q = 3
    hh = h * q
    n = max(2, int(round(L / (h * 1.55))))
    LL = L * q
    step = LL / n
    o = _enamel(LL, hh, 5 + g)
    xs = np.linspace(0, LL, n * 24 + 1)
    ys = hh / 2 + np.sin(xs / step * math.pi) * hh * 0.13
    stroke(o, np.stack([xs, ys], 1), GREEN, hh * 0.035)
    for k in range(n):
        x = (k + 0.5) * step
        top = k % 2 == 0
        y = hh / 2 + (hh * 0.13 if not top else -hh * 0.13) * -1
        sg = -1 if top else 1
        yb = hh / 2 - sg * hh * 0.12
        if (k // 2 + g) % 2 == 0 or not top:
            (tulip if top else carnation)(
                o,
                x,
                yb - sg * hh * 0.0,
                hh * 0.46,
                0 if sg < 0 else 180,
                TOMATO if top else (COBALT if (k // 2) % 2 else TOMATO),
                COBALT if top or (k // 2) % 2 == 0 else TURQ,
            )
        else:
            rosette(o, x, hh / 2 - sg * hh * -0.02 - hh * 0.16, hh * 0.20, 8, COBALT, TOMATO)
        for d in (-1, 1):
            saz(
                o,
                (x + d * step * 0.16, hh / 2 - sg * hh * 0.02),
                (x + d * step * 0.30, hh / 2 + sg * hh * 0.26),
                (x + d * step * 0.44, hh / 2 + sg * hh * 0.12),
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
    return apply_varnish(o, 21 + g, 0.7)


@functools.lru_cache(16)
def iznik_corner(h, g=0):
    q = 3
    s = h * q
    o = _enamel(s, s, 9)
    o[:] = COBALT
    disc(o, s / 2, s / 2, s * 0.40, ENAMEL)
    rosette(o, s / 2, s / 2, s * 0.36, 8, TOMATO, TURQ, COBALT)
    return apply_varnish(cv2.resize(o, (h, h), interpolation=cv2.INTER_AREA), 5, 0.7)


# ---------------------------------------------------------------- kilim
KILIM = [OCHRE, MADDER, INDIGO, IVORY, BROWN, OLIVE]  # indices 0..5


def _lozenge(n, background=1, g=0):
    """a kilim motif on an n x n grid: stepped lozenge with nested colors, hooks (ram's horns) at the four tips, small lozenges in the corners"""
    a = np.full((n, n), background, np.uint8)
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
def kilim(L, h, g=0, rows=1):
    """kilim band of L x h pixels: field of hooked lozenges between two sawtooth selvedges; weave (weft ribs), uneven dye (abrash)"""
    n = 17
    border = 4
    cells_h = n * rows + 2 * border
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
    for r in range(rows):
        for i in range(cells_w // n + 1):
            m = _lozenge(n, [1, 2, 1, 5][(i + r + g) % 4] if (i + r) % 2 else 1, i + r + g)
            w = min(n, cells_w - i * n)
            a[border + r * n : border + (r + 1) * n, i * n : i * n + w] = m[:, :w]
    img = np.array(KILIM, np.uint8)[a]
    img = cv2.resize(img, (int(round(cells_w * k)), h), interpolation=cv2.INTER_NEAREST)[:, :L].astype(np.float32)
    H_, W_ = img.shape[:2]
    yy = np.arange(H_, dtype=np.float32)[:, None]
    side = 1 + 0.05 * np.sin(yy * (2 * math.pi / max(2.0, k / 1.5)))
    ab = 1 + 0.10 * cv2.resize(
        np.random.default_rng(g + 2).random((max(2, H_ // max(2, int(k * 2))), 1), dtype=np.float32) - 0.5, (1, H_), interpolation=cv2.INTER_LINEAR
    )
    img *= (side * ab)[..., None]
    img *= (1 + cell_noise(W_, H_, 2, g + 5) * 0.12 + cell_noise(W_, H_, max(3, int(k * 5)), g + 6) * 0.08)[..., None]
    img = cv2.GaussianBlur(img, (0, 0), max(0.4, k * 0.10))
    return np.clip(img, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- nazar, cartouche, şemse
def nazar(o, x, y, r):
    """the blue glass eye: cobalt, white, light blue, pupil; a highlight"""
    disc(o, x, y, r, C("#16307c"))
    disc(o, x + r * 0.03, y + r * 0.04, r * 0.60, C("#f4f4ee"))
    disc(o, x + r * 0.05, y + r * 0.05, r * 0.40, C("#56b4dc"))
    disc(o, x + r * 0.06, y + r * 0.06, r * 0.19, C("#10141e"))
    oval(o, x - r * 0.42, y - r * 0.52, r * 0.26, r * 0.11, C("#7f9ad8"), -38)


def cartouche_form(x0, y0, x1, y1, n=10):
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
        c = smoothed(pts, n, False)
        D_.append(c if sg > 0 else c[::-1])
    return np.vstack([D_[0], D_[1]])


def cartouche(o, x0, y0, x1, y1, background=None, ep=None, g=3):
    """draws a cartouche: light paper background, gilded border between two ink rules, inner cobalt rule"""
    H, W = o.shape[:2]
    ep = ep or max(2.0, (y1 - y0) * 0.055)
    f = cartouche_form(x0, y0, x1, y1)
    m = np.zeros((H, W), np.uint8)
    poly(m, f, 255)
    mi = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(ep * 2) | 1, int(ep * 2) | 1)))
    sh = cv2.GaussianBlur(np.roll(np.roll(m, int(ep * 0.8), 0), int(ep * 0.5), 1), (0, 0), ep * 1.2).astype(np.float32)[..., None] / 255
    o = (o * (1 - 0.30 * sh)).astype(np.uint8)
    o = gild(o, m.astype(np.float32) / 255, g)
    c = np.array(background if background is not None else C("#f6eed8"), np.float32)
    k = (mi.astype(np.float32) / 255)[..., None]
    o = (o * (1 - k) + c * (1 + cell_noise(W, H, 3, g)[..., None] * 0.05) * k).astype(np.uint8)
    cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cn, -1, GOLD_DARK, max(1, int(ep * 0.22)), cv2.LINE_AA)
    cn, _ = cv2.findContours(mi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cn, -1, GOLD_DARK, max(1, int(ep * 0.22)), cv2.LINE_AA)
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
        stroke(
            o, [(x + R * math.cos(a), y + R * math.sin(a)), (x + l * math.cos(a), y + l * math.sin(a))], COBALT if k % 2 == 0 else TOMATO, max(1.0, r * 0.010)
        )
        if k % 2 == 0:
            disc(o, x + (l + r * 0.03) * math.cos(a), y + (l + r * 0.03) * math.sin(a), r * 0.018, COBALT)
    t = np.linspace(0, 2 * math.pi, lobes * 24, endpoint=False)
    rr = R * (1 + 0.045 * np.abs(np.cos(t * lobes / 2)) ** 0.6)
    m = np.zeros((H, W), np.uint8)
    poly(m, np.stack([x + rr * np.cos(t), y + rr * np.sin(t)], 1), 255)
    o = gild(o, m.astype(np.float32) / 255, g)
    cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cn, -1, GOLD_DARK, max(1, int(r * 0.012)), cv2.LINE_AA)
    disc(o, x, y, r * 1.20, COBALT)
    for k in range(lobes * 2):
        a = 2 * math.pi * (k + 0.5) / (lobes * 2)
        if k % 2:
            disc(o, x + r * 1.125 * math.cos(a), y + r * 1.125 * math.sin(a), r * 0.020, GOLD_LIGHT)
        else:
            p = place(
                blade((0, -0.05), (0, 0), (0, 0.05), 0.022, n=8, tip=1.0), x + r * 1.125 * math.cos(a), y + r * 1.125 * math.sin(a), r, 90 + math.degrees(a)
            )
            poly(o, p, ENAMEL)
    m2 = np.zeros((H, W), np.uint8)
    disc(m2, x, y, r * 1.05, 255)
    o = gild(o, m2.astype(np.float32) / 255, g + 1)
    disc(o, x, y, r * 1.05, GOLD_DARK, max(1.0, r * 0.012))
    return o


# ---------------------------------------------------------------- the painted map (in the manner of Matrakçı Nasuh)
SEPIA, EARTHS = pictograms.SEPIA, pictograms.EARTHS
_shade = palette.shade

# the pictograms of a painted map (maps/pictograms.py), under the names of this look
hill, massif, volcano, chimney, castle_rock = pictograms.hill, pictograms.hills, pictograms.volcano, pictograms.chimney, pictograms.castle_rock
house, minaret, dome, tent = pictograms.house, pictograms.minaret, pictograms.dome, pictograms.tent
red_church, caravanserai, dovecote, underground_city = pictograms.red_church, pictograms.caravanserai, pictograms.dovecote, pictograms.underground_city
tree, balloon, sheep, jar = pictograms.tree, pictograms.balloon, pictograms.sheep, pictograms.jar
river, route, compass_rose = pictograms.river, pictograms.dashed_route, pictograms.compass_rose


# places of the map, in screen units (x from 0 to 1.778; y from 0 to 1). Schematic map, like painted maps: the relative positions are right, the distances are stretched so that everything is readable.
# name: (point of the route, foot of the drawing, center of the name)
MAP = painted_map.load()  # the trip of the film this look was made for: examples/maps/painted_cappadocia.json
PLACES, JOURNEY, FRAMINGS = MAP["places"], MAP["route"], MAP["framings"]  # FRAMINGS = camera framings: (center x, center y, zoom)


def _name(o, S, name, T=0.0275, colour=INK, font="lum", spacing=0.06, pos=None):
    x, y = pos or PLACES[name][2]
    pil_text(o, upper_case(name), x * S, y * S, T * S, font, colour, "mm", spacing, halo=PAPER)


def _tremble(a, S, g=9):
    """very slight wobble of the whole drawing: lines drawn with a ruler become lines drawn by hand"""
    return painted_map.tremble(a, S, cell_noise, g)


def _paint(S):
    """paints the map S pixels high: -> (background, complete map, stage number of each pixel)"""
    W, H = int(round(S * 16 / 9)), S
    ep = max(1.0, S * 0.0013)
    o = paper_stock(W, H, 11).copy()
    P = lambda n: (PLACES[n][0][0] * S, PLACES[n][0][1] * S)
    V = lambda n: (PLACES[n][1][0] * S, PLACES[n][1][1] * S)
    r = np.random.default_rng(3)
    for _ in range(170):
        x, y = r.uniform(0.04, 1.74) * S, r.uniform(0.06, 0.96) * S
        for k in (-1, 0, 1):
            stroke(o, [(x + k * S * 0.004, y), (x + k * S * 0.007, y - S * 0.008)], C("#b9b58a"), ep)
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
    o = (o.astype(np.float32) * 0.50 + paper_stock(W, H, 11).astype(np.float32) * 0.50).astype(
        np.uint8
    )  # the background relief stays pale: the names come first
    river(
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
    river(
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
    volcano(o, 0.125 * S, 0.955 * S, 0.25 * S, 0.185 * S, C("#a99aa8"), 1, ep)
    massif(o, 0.125 * S, 0.972 * S, 0.26 * S, 0.045 * S, 6, 12, [C("#b9ab9c"), C("#a8b08c"), C("#c9b69a")], ep)
    volcano(o, 1.655 * S, 0.585 * S, 0.21 * S, 0.175 * S, C("#9ea6b4"), 2, ep)
    massif(o, 1.655 * S, 0.60 * S, 0.22 * S, 0.04 * S, 5, 13, [C("#b4b0a8"), C("#a8b08c"), C("#c2b6a0")], ep)
    compass_rose(o, 1.65 * S, 0.895 * S, 0.045 * S, ep)
    o = _tremble(o, S)
    pil_text(o, "K", 1.65 * S, 0.828 * S, 0.022 * S, "lum", INK)
    o = cartouche(o, int(0.07 * S), int(0.085 * S), int(0.56 * S), int(0.185 * S))
    pil_text(o, "KAPADOKYA", 0.315 * S, 0.137 * S, 0.050 * S, "lum", INK, "mm", 0.10)
    _name(o, S, "Hasan Dağı", 0.021, INK, pos=(0.29, 0.925))
    _name(o, S, "Erciyes Dağı", 0.019, INK, pos=(1.60, 0.650))
    pil_text(o, "Kızılırmak", 0.80 * S, 0.135 * S, 0.027 * S, "ital", C("#2f5d7a"), "mm", 0.04, halo=PAPER)
    b = int(S * 0.030)
    o[:b] = iznik_frieze(W, b, 0)
    o[H - b :] = iznik_frieze(W, b, 1)[::-1]
    o[:, :b] = cv2.rotate(iznik_frieze(H, b, 1), cv2.ROTATE_90_CLOCKWISE)
    o[:, W - b :] = cv2.rotate(iznik_frieze(H, b, 0), cv2.ROTATE_90_COUNTERCLOCKWISE)
    for yy, xx in ((0, 0), (0, W - b), (H - b, 0), (H - b, W - b)):
        o[yy : yy + b, xx : xx + b] = iznik_corner(b)
    cv2.rectangle(o, (b, b), (W - b - 1, H - b - 1), GOLD_DARK, max(2, int(S * 0.0028)))
    background = apply_varnish(o, 3, 0.6)
    RT = C("#a83a2a")
    st = painted_map.Stages(background.copy(), S, lambda *a: cell_noise(*a))  # lays each stage on the map and notes which pixels it painted
    E = [None]

    def start(k):
        E[0] = st.start()  # layer of the stage, on a key-color background
        route(E[0], [(P(p) if isinstance(p, str) else (p[0] * S, p[1] * S)) for p in JOURNEY[k - 1]], RT, S * 0.0036, S * 0.012)
        for p in JOURNEY[k - 1]:
            if isinstance(p, str):
                disc(E[0], *P(p), S * 0.0068, RT)
                disc(E[0], *P(p), S * 0.0030, ENAMEL)
        return E[0]

    def end(k, names):
        st.lay(k, E[0], lambda o: [_name(o, S, n) for n in names])

    # 1: Güzelyurt, the Red Church, the crater lake
    c = start(1)
    x, y = V("Güzelyurt")
    for i, (dx, dy, s) in enumerate(((-0.075, -0.004, 0.028), (-0.040, -0.012, 0.034), (0.012, -0.006, 0.030), (-0.058, 0.008, 0.0))):
        if s:
            house(c, x + dx * S, y + dy * S, s * S, ep=ep)
    dome(c, x - 0.002 * S, y - 0.050 * S, 0.017 * S, ep=ep)
    minaret(c, x + 0.062 * S, y - 0.004 * S, 0.082 * S, ep)
    tree(c, x - 0.092 * S, y - 0.002 * S, 0.05 * S, "cypress", ep)
    x, y = V("Kızıl Kilise")
    red_church(c, x, y, 0.078 * S, ep)
    x, y = V("Nar Gölü")
    massif(c, x, y - 0.018 * S, 0.15 * S, 0.055 * S, 5, 21, [C("#d9c7a0"), C("#cdb596"), C("#b9ab9c")], ep)
    oval(c, x, y - 0.020 * S, 0.052 * S, 0.020 * S, C("#4fa6a8"))
    oval(c, x - 0.01 * S, y - 0.024 * S, 0.030 * S, 0.008 * S, C("#8fcfc9"))
    oval(c, x, y - 0.020 * S, 0.052 * S, 0.020 * S, SEPIA, ep=ep)
    hill(c, x - 0.045 * S, y + 0.006 * S, 0.05 * S, 0.028 * S, C("#d9c7a0"), 5, ep)
    hill(c, x + 0.040 * S, y + 0.008 * S, 0.06 * S, 0.030 * S, C("#cdb596"), 6, ep)
    end(1, ["Güzelyurt", "Kızıl Kilise", "Nar Gölü"])
    # 2: the Ihlara valley, Belisırma, Selime
    c = start(2)
    for fx, fy, g_ in ((0.335, 0.835, 1), (0.445, 0.705, 2), (0.395, 0.625, 4), (0.31, 0.56, 3)):
        hill(c, fx * S, fy * S, 0.055 * S, 0.045 * S, [C("#d9c7a0"), C("#d3a488"), C("#cdb596"), C("#bfa9bb")][g_ - 1], 40 + g_, ep)
    for i, (fx, fy) in enumerate(((0.345, 0.795), (0.405, 0.745), (0.265, 0.668), (0.345, 0.640), (0.275, 0.575), (0.19, 0.60))):
        tree(c, fx * S, fy * S, 0.040 * S, ("poplar", "rounded", "cypress")[i % 3], ep)
    xe, ye = V("Ihlara")
    a2 = 0.020 * S
    f = smoothed([(xe - a2 * 1.5, ye), (xe - a2 * 1.5, ye - a2 * 1.6), (xe, ye - a2 * 2.6), (xe + a2 * 1.5, ye - a2 * 1.6), (xe + a2 * 1.5, ye)], 6, False)
    poly(c, f, C("#e9dcc0"))
    stroke(c, f, SEPIA, ep, True)
    f = smoothed([(xe - a2 * 0.8, ye), (xe - a2 * 0.8, ye - a2 * 1.2), (xe, ye - a2 * 1.9), (xe + a2 * 0.8, ye - a2 * 1.2), (xe + a2 * 0.8, ye)], 6, False)
    poly(c, f, C("#b4674c"))
    disc(c, xe, ye - a2 * 1.15, a2 * 0.30, GOLD)
    stroke(c, [(xe, ye - a2 * 0.1), (xe, ye - a2 * 0.8)], GOLD, ep * 1.4)
    stroke(c, [(xe - a2 * 0.35, ye - a2 * 0.55), (xe + a2 * 0.35, ye - a2 * 0.55)], GOLD, ep * 1.4)
    x, y = V("Belisırma")
    house(c, x - 0.010 * S, y, 0.028 * S, ep=ep)
    house(c, x - 0.052 * S, y + 0.006 * S, 0.024 * S, ep=ep)
    x, y = V("Selime")
    for dx, dy, h in ((-0.045, -0.020, 0.070), (-0.010, -0.032, 0.095), (0.033, -0.022, 0.078), (-0.030, 0.004, 0.060), (0.015, 0.006, 0.066)):
        chimney(c, x + dx * S, y + dy * S, h * S, ep=ep)
    end(2, ["Ihlara", "Belisırma", "Selime"])
    # 3: Derinkuyu, the dovecotes of Çat, the shepherd
    c = start(3)
    x, y = V("Derinkuyu")
    underground_city(c, x, y, 0.085 * S, ep)
    x, y = V("Çat Vadisi")
    dovecote(c, x, y, 0.075 * S, ep)
    tree(c, x + 0.062 * S, y + 0.002 * S, 0.04 * S, "rounded", ep)
    for i, (dx, dy) in enumerate(((0.0, 0.0), (0.040, 0.014), (-0.036, 0.018))):
        sheep(c, (0.585 + dx) * S, (0.615 + dy) * S, 0.028 * S, ep)
    end(3, ["Derinkuyu", "Çat Vadisi"])
    # 4: Mustafapaşa, Ortahisar, the bivouac
    c = start(4)
    x, y = V("Mustafapaşa")
    for i, (dx, dy, s) in enumerate(((-0.065, -0.002, 0.032), (-0.025, -0.010, 0.040), (0.030, -0.002, 0.032))):
        house(c, x + dx * S, y + dy * S, s * S, [C("#ecdcb8"), C("#e6cfa0"), C("#ecdcb8")][i], ep)
    dome(c, x - 0.002 * S, y - 0.050 * S, 0.015 * S, ep=ep)
    minaret(c, x + 0.082 * S, y - 0.004 * S, 0.074 * S, ep)
    x, y = V("Ortahisar")
    castle_rock(c, x, y, 0.085 * S, 0.085 * S, 4, ep)
    x, y = V("Kamp")
    tent(c, x - 0.028 * S, y, 0.050 * S, ep)
    kk = kilim(int(0.050 * S), int(0.016 * S), 2)
    c[int(y - 0.012 * S) : int(y - 0.012 * S) + kk.shape[0], int(x + 0.004 * S) : int(x + 0.004 * S) + kk.shape[1]] = kk
    end(4, ["Mustafapaşa", "Ortahisar", "Kamp"])
    # 5: the hot-air balloons, Uçhisar, Love Valley, Rose Valley, Çavuşin
    c = start(5)
    x, y = V("Uçhisar")
    castle_rock(c, x, y, 0.090 * S, 0.095 * S, 7, ep)
    x, y = V("Aşk Vadisi")
    for dx, dy, h in (
        (-0.050, -0.022, 0.075),
        (-0.022, -0.030, 0.100),
        (0.010, -0.024, 0.082),
        (0.040, -0.018, 0.066),
        (-0.034, -0.004, 0.058),
        (0.022, -0.002, 0.060),
    ):
        chimney(c, x + dx * S, y + (dy + 0.006) * S, h * S, C("#efe6d2"), C("#b7a892"), ep, False)
    x, y = V("Güllüdere")
    massif(c, x, y, 0.15 * S, 0.075 * S, 9, 33, [C("#e3b3a6"), C("#d9a093"), C("#ecc9b8"), C("#cf8f84")], ep)
    x, y = V("Çavuşin")
    for dx, dy, h in ((-0.045, 0.0, 0.058), (-0.005, -0.008, 0.074)):
        chimney(c, x + dx * S, y + dy * S, h * S, ep=ep)
    house(c, x + 0.020 * S, y, 0.028 * S, ep=ep)
    for bx, by, br, c1, c2 in (
        (1.29, 0.44, 0.020, TOMATO, OCHRE),
        (0.915, 0.27, 0.020, COBALT, ENAMEL),
        (1.60, 0.355, 0.016, TURQ, OCHRE),
        (0.745, 0.245, 0.014, OCHRE, TOMATO),
    ):
        balloon(c, bx * S, by * S, br * S, c1, c2, ep)
    end(5, ["Uçhisar", "Aşk Vadisi", "Güllüdere", "Çavuşin"])
    # 6: the Sarıhan caravanserai, Avanos and its potters
    c = start(6)
    x, y = V("Sarıhan")
    caravanserai(c, x, y, 0.078 * S, ep)
    x, y = V("Avanos")
    for i, (dx, dy, s) in enumerate(((-0.070, 0.006, 0.028), (-0.034, 0.0, 0.032))):
        house(c, x + dx * S, y + dy * S, s * S, ep=ep)
    for i, (dx, s) in enumerate(((0.022, 0.040), (0.048, 0.030), (0.070, 0.036))):
        jar(c, x + dx * S, y + 0.004 * S, s * S, [C("#b8603f"), C("#c9794f"), C("#a8553a")][i], ep)
    end(6, ["Sarıhan", "Avanos"])
    return background, apply_varnish(st.o, 3, 0.6), st.stage


@functools.lru_cache(1)
def _map(S):
    """the map S pixels high, painted once and kept in work/illuminated: -> (background, complete map, stage of each pixel, order in which the paint appears)"""
    a, b, e = painted_map.kept(f"{D}/work/illuminated", f"carte_{S}", lambda: _paint(S))
    return a, b, e, cell_noise(a.shape[1], a.shape[0], max(6, S // 18), 5) + 0.5


class Map(painted_map.PaintedMap):
    """the painted map, backbone of the film: the camera slowly glides from the framing `de` to the framing `a` (keys of FRAMINGS); the stage `stage` gets painted during the shot (route, drawings, names); stages 1..seen are already there"""

    framings = property(lambda s: FRAMINGS)

    def painting(s, S):
        return _map(S)


# ---------------------------------------------------------------- photos: framing, label, framed blocks
@functools.lru_cache(40)
def _fit(n, w, h, z=1.0, anchor=None):
    a = photo(n, int(max(max(w, h) * 1.5, 1400)))
    cx, cy, zm = framing(n, a.shape[1] / a.shape[0])
    if anchor:
        cx, cy = anchor
    return bright_grade(view(a, w, h, cx, cy, z))


ratio = window.file_aspect  # ratio(n): width / height of the original file, turned as its EXIF says


@functools.lru_cache(64)
def _plate(tr, fr, H, T=0.050):
    """cartouche label: the Turkish name in capitals, its French translation in italics below; -> (image, alpha)"""
    T1, T2 = T * H, T * 0.98 * H
    w1 = spaced_width(upper_case(tr), T1, "lum", 0.08) if tr else 0
    w2 = spaced_width(fr, T2, "ital", 0.01) if fr else 0
    h = int((T1 * 1.12 if tr else 0) + (T2 * 1.02 if fr else 0) + T1 * 0.80)
    w = int(max(w1, w2) + h * 1.15)
    m = int(T1 * 0.5)
    o = np.zeros((h + 2 * m, w + 2 * m, 3), np.uint8)
    o[:] = PAPER
    o = cartouche(o, m, m, m + w, m + h, ep=max(2.0, H * 0.0055))
    al = np.zeros(o.shape[:2], np.uint8)
    poly(al, cartouche_form(m, m, m + w, m + h), 255)
    y = m + T1 * 0.40
    if tr:
        pil_text(o, upper_case(tr), m + w / 2, y + T1 * 0.52, T1, "lum", INK, "mm", 0.08)
        y += T1 * 1.12
    if fr:
        pil_text(o, fr, m + w / 2, y + T2 * 0.42, T2, "ital", C("#3a2416"), "mm", 0.01)
    return o, al


lay = plates.lay  # lay(o, img, al, x, y, e=1.0, shadow=0.35): paste with opacity e and a soft drop shadow


def add_label(o, tr, fr, t, re, side="g", top=False, T=0.050):
    """the place-name label slides into a corner and stays until the end of the shot"""
    if not (tr or fr):
        return o
    return plates.corner_label(o, _plate(tr, fr, o.shape[0], T), t, re, side, top, timing=(0.30, 0.40, 0.25, 0.05), centre=None)


class FullFrame(full_frame.ClampedFrame):
    """full-screen photo that slowly moves forward, framed on its subject; place name in Turkish and in French on a paper label. z = start and end zoom; pan = (x0, x1); anchor = (cx, cy)"""

    def __init__(s, n, tr=None, fr=None, z=(1.0, 1.07), anchor=None, pan=None, tilt=None, side="g", top=False):
        s.n, s.tr, s.fr, s.z, s.anchor, s.pan, s.tilt, s.side, s.top = n, tr, fr, z, anchor, pan, tilt, side, top

    def read(s, L):
        return photo(s.n, L)  # the reading of this style: evening and shade photos corrected

    def image(s, t, d, W, H, under=None):
        return add_label(bright_grade(s.frame(t, d, W, H)), s.tr, s.fr, t, d - t, s.side, s.top)


def _bordered(p, style, H):
    """surrounds the photo p with a border: "iznik" (tile frieze), "kilim" (woven selvedge), "or" (gold: ivory mat and gilded rule)"""
    h, w = p.shape[:2]
    if style == "iznik":
        b = int(H * 0.038)
        o = np.zeros((h + 2 * b, w + 2 * b, 3), np.uint8)
        o[:b, b : b + w] = iznik_frieze(w, b, 0)
        o[b + h :, b : b + w] = iznik_frieze(w, b, 1)[::-1]
        o[b : b + h, :b] = cv2.rotate(iznik_frieze(h, b, 1), cv2.ROTATE_90_CLOCKWISE)
        o[b : b + h, b + w :] = cv2.rotate(iznik_frieze(h, b, 0), cv2.ROTATE_90_COUNTERCLOCKWISE)
        for yy, xx in ((0, 0), (0, b + w), (b + h, 0), (b + h, b + w)):
            o[yy : yy + b, xx : xx + b] = iznik_corner(b)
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
        o = (o * (1 + cell_noise(w + 2 * b, h + 2 * b, 3, 4)[..., None] * 0.04)).astype(np.uint8)
        m = np.zeros(o.shape[:2], np.float32)
        e = max(2, int(H * 0.005))
        cv2.rectangle(m, (b // 2 - e // 2, b // 2 - e // 2), (w + 2 * b - b // 2 + e // 2 - 1, h + 2 * b - b // 2 + e // 2 - 1), 1.0, e)
        o = gild(o, m, 6)
    o[b : b + h, b : b + w] = p
    e = max(1, int(H * 0.0022))
    cv2.rectangle(o, (b - e, b - e), (b + w + e - 1, b + h + e - 1), GOLD_DARK, e)
    cv2.rectangle(o, (0, 0), (o.shape[1] - 1, o.shape[0] - 1), BROWN, e)
    return o


@functools.lru_cache(40)
def _block(n, w, h, style, H, anchor=None, z=1.0):
    return _bordered(_fit(n, w, h, z, anchor), style, H)


def bouquet(o, x, y, s, g=0):
    """Iznik bouquet: a tulip in the middle, two carnations, two blue rosettes, saz leaves; (x, y) = foot of the stems, s = height"""
    ep = max(1.5, s * 0.012)
    T = [(0, 0.60, 0, "t", 0.34), (-0.30, 0.46, -24, "o", 0.26), (0.30, 0.46, 24, "o", 0.26), (-0.36, 0.16, -60, "r", 0.11), (0.36, 0.16, 60, "r", 0.11)]
    for dx, dy, a, k, h in T:
        stroke(o, bez((x, y), (x + dx * s * 0.15, y - dy * s * 0.6), (x + dx * s, y - dy * s)), GREEN, ep * 1.6)
    for sg in (-1, 1):
        saz(o, (x, y - s * 0.02), (x + sg * s * 0.34, y - s * 0.12), (x + sg * s * 0.46, y - s * 0.42), s * 0.042, GREEN if g % 2 == 0 else TURQ, COBALT, 5)
        saz(o, (x, y - s * 0.04), (x + sg * s * 0.10, y - s * 0.30), (x + sg * s * 0.17, y - s * 0.50), s * 0.030, TURQ if g % 2 == 0 else GREEN, COBALT, 0)
    for dx, dy, a, k, h in T:
        px, py = x + dx * s, y - dy * s
        if k == "t":
            tulip(o, px, py, s * h, a)
        elif k == "o":
            carnation(o, px, py, s * h, a, TOMATO if g % 2 == 0 else COBALT, COBALT if g % 2 == 0 else TURQ)
        else:
            rosette(o, px, py, s * h, 8, COBALT, TOMATO, None)
    disc(o, x, y, s * 0.028, COBALT)


@functools.lru_cache(8)
def _column(w, h, kind, g=0):
    """ornament of a page margin: panel of Iznik tiles, upright kilim band, or painted bouquet"""
    if kind == "tiles":
        n = max(2, int(round(h / w)))
        S = h // n
        o = np.vstack([tile(S, (i + g) % 2) for i in range(n)])
        o = cv2.copyMakeBorder(o, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=COBALT)
        return o, np.full(o.shape[:2], 255, np.uint8)
    if kind == "kilim":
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
    return apply_varnish(c, 4, 0.8), m


def _blank_page(W, H, g=1):
    o = paper_stock(W, H, g).copy()
    e = max(1, int(H * 0.003))
    m = int(H * 0.028)
    cv2.rectangle(o, (m, m), (W - m - 1, H - m - 1), GOLD_DARK, e)
    cv2.rectangle(o, (m + 3 * e, m + 3 * e), (W - m - 3 * e - 1, H - m - 3 * e - 1), COBALT, max(1, e // 2))
    return o


class Page(framed_page.FramedPage):
    """illuminated page: one to three whole photos (never cropped: a face cannot be cut) laid on the paper in a border of tiles, kilim or gold;
    the place name on a plate straddling the bottom edge; an ornamented margin (orn = "tiles" (tiles), "kilim", "bouquet") when there is only one photo; cote = side of the margin"""

    border_width = {"iznik": 0.038, "kilim": 0.046}  # as in _bordered; "or" and the others: the default
    margin_shadow = property(lambda s: 0.30 if s.orn != "bouquet" else 0)  # the bouquet is painted on the page: no shadow

    def aspect(s, n):
        return ratio(n)

    def ground(s, W, H):
        return _blank_page(W, H, 1 + s.g % 3)

    def block(s, n, w, h, H):
        return _block(n, w, h, s.border, H)

    def margin(s, w, h):
        return _column(w, h, s.orn, s.g)

    def name_plate(s, H):
        return _plate(s.tr, s.fr, H)


_page = framed_page.built  # _page(ns, tr, fr, bord, orn, cote, g, W, H, s): the ground, the blocks and the finished page, kept in memory


# ---------------------------------------------------------------- title pages, medallions, şemse
def _arc(w, h):
    """mask of an ogee arcade (Ottoman arch) of w x h"""
    g = [(0, h), (0, h * 0.30), (w * 0.03, h * 0.19), (w * 0.16, h * 0.105), (w * 0.34, h * 0.062), (w * 0.44, h * 0.035), (w * 0.5, 0)]
    c = smoothed(g, 8, False)
    c = np.vstack([c, (c * (-1, 1) + (w, 0))[::-1]])
    m = np.zeros((h, w), np.uint8)
    poly(m, c, 255)
    return m, c


@functools.lru_cache(8)
def _title(tr, fr, n, date, anchor, g, W, H):
    o = _blank_page(W, H, 2).copy()
    w, h = int(0.335 * W), int(0.80 * H)
    p = _fit(n, w, h, 1.0, anchor).copy()
    m, c = _arc(w, h)
    spandrel = np.empty_like(p)
    spandrel[:] = COBALT
    spandrel = (spandrel * (1 + cell_noise(w, h, 3, 2)[..., None] * 0.16)).astype(np.uint8)
    for sg in (0, 1):
        x = w * 0.10 if sg == 0 else w * 0.90
        rosette(spandrel, x, h * 0.055, w * 0.070, 8, ENAMEL, TOMATO, None)
        disc(spandrel, w * (0.26 if sg == 0 else 0.74), h * 0.030, w * 0.016, GOLD_LIGHT)
        disc(spandrel, w * (0.035 if sg == 0 else 0.965), h * 0.150, w * 0.016, GOLD_LIGHT)
    k = (m.astype(np.float32) / 255)[..., None]
    p = (p * k + spandrel * (1 - k)).astype(np.uint8)
    line = np.zeros((h, w), np.float32)
    cv2.polylines(line, [np.int32(c)], False, 1.0, max(3, int(H * 0.007)), cv2.LINE_AA)
    p = gild(p, line, 3)
    bl = _bordered(p, "iznik", H)
    x0 = int(0.075 * W) if g % 2 == 0 else int(W - 0.075 * W - bl.shape[1])
    o = lay(o, bl, np.full(bl.shape[:2], 255, np.uint8), x0, (H - bl.shape[0]) // 2)
    xc = (x0 + bl.shape[1] + W * 0.965) / 2 if g % 2 == 0 else (x0 + W * 0.035) / 2
    width = (W * 0.965 - x0 - bl.shape[1]) if g % 2 == 0 else (x0 - W * 0.035)
    s = H * 0.27
    c2 = np.full((H, W, 3), (255, 0, 255), np.uint8)
    bouquet(c2, xc, H * 0.375, s, g)
    mm = (np.abs(c2.astype(np.int16) - np.array((255, 0, 255), np.int16)).sum(2) > 110)[..., None]
    o = np.where(mm, apply_varnish(c2, 5, 0.8), o)
    T = 0.092
    while spaced_width(upper_case(tr), T * H, "lum", 0.08) > width * 0.76:
        T *= 0.96
    cw = min(width * 0.94, spaced_width(upper_case(tr), T * H, "lum", 0.08) + H * 0.20)
    o = cartouche(o, int(xc - cw / 2), int(H * 0.435), int(xc + cw / 2), int(H * 0.435 + max(T, 0.07) * H * 1.75))
    yt = H * 0.435 + max(T, 0.07) * H * 1.75
    e = max(1, int(H * 0.003))
    cv2.line(o, (int(xc - width * 0.22), int(H * 0.835)), (int(xc - H * 0.03), int(H * 0.835)), GOLD_DARK, e, cv2.LINE_AA)
    cv2.line(o, (int(xc + H * 0.03), int(H * 0.835)), (int(xc + width * 0.22), int(H * 0.835)), GOLD_DARK, e, cv2.LINE_AA)
    rosette(o, xc, H * 0.835, H * 0.018, 8, COBALT, TOMATO, None)
    return o, xc, T, yt


class Title:
    """title page of a chapter: a photo under an Ottoman arcade bordered with tiles; opposite, an Iznik bouquet, the Turkish name in a gilded cartouche, its French translation, the date in both languages"""

    def __init__(s, tr, fr, n, date=None, anchor=None, g=0):
        s.tr, s.fr, s.n, s.date, s.anchor, s.g = tr, fr, n, date, anchor, g

    def image(s, t, d, W, H, under=None):
        o, xc, T, yt = _title(s.tr, s.fr, s.n, s.date, s.anchor, s.g, W, H)
        o = o.copy()
        re = d - t
        hc = max(T, 0.07) * 1.75
        o = write_text(o, upper_case(s.tr), xc / W, 0.435 + hc / 2 + T * 0.22, T, "lum", colour=INK, t=t - 0.15, out=9.0, spacing=0.08, step=0.035)
        o = write_text(o, s.fr, xc / W, yt / H + 0.085, 0.066, "ital", colour=C("#3a2416"), t=t - 0.55, out=9.0, step=0.014)
        if s.date:
            o = write_text(o, s.date, xc / W, 0.905, 0.040, "bask", colour=SEPIA, t=t - 0.9, out=9.0, spacing=0.04, step=0.008)
        return engine.zoomed(o, 1.0 + 0.028 * min(1.0, t / max(d, 0.1)))


def _round_photo(n, r, cx, cy, k):
    """round portrait: disc of radius r pixels taken from the photo n, centered on (cx, cy) (fractions of the photo), k = share of the height of the photo covered by the diameter"""
    return bright_grade(medallions.disc_portrait(photo(n, 2400), r, cx, cy, k))


def dovecote_ring(o, x, y, r, g=0):
    """crown painted in red, by hand, as around the dovecotes of the Çat valley: two circles, cells, a hook in each cell"""
    R = C("#a23c2c")
    rg = np.random.default_rng(g)
    ep = max(2.0, r * 0.022)
    t = np.linspace(0, 2 * math.pi, 120)
    for k, rr in enumerate((1.06, 1.30)):
        w = 1 + 0.008 * np.sin(t * 5 + g + k) + 0.006 * np.sin(t * 11 + 2 * g)
        stroke(o, np.stack([x + r * rr * w * np.cos(t), y + r * rr * w * np.sin(t)], 1), R, ep * (1.15 if k == 0 else 1.0), True)
    n = 18
    for i in range(n):
        a = 2 * math.pi * (i + rg.uniform(-0.08, 0.08)) / n
        stroke(o, [(x + r * 1.07 * math.cos(a), y + r * 1.07 * math.sin(a)), (x + r * 1.30 * math.cos(a), y + r * 1.30 * math.sin(a))], R, ep * 0.9)
        b = a + math.pi / n
        u = np.array([math.cos(b), math.sin(b)])
        v = np.array([-u[1], u[0]])
        c0 = np.array([x, y]) + u * r * 1.18
        s_ = r * 0.042
        if i % 2 == 0:
            stroke(o, [c0 - v * s_ + u * s_, c0 - v * s_ - u * s_, c0 + v * s_ - u * s_, c0 + v * s_ + u * s_], R, ep * 0.8)
        else:
            stroke(o, [c0 - v * s_ - u * s_, c0 + v * s_ - u * s_, c0 + v * s_ + u * s_, c0 - v * s_ + u * s_], R, ep * 0.8, True)


@functools.lru_cache(4)
def _medallions(P, W, H, g):
    def ring(o, i, x, y, r):  # the red crown of the dovecotes, painted with a trembling hand
        c = np.full((H, W, 3), (255, 0, 255), np.uint8)
        dovecote_ring(c, x, y, r, g + i)
        c = _tremble(c, H * 2, 30 + i)
        mm = cv2.GaussianBlur((np.abs(c.astype(np.int16) - np.array((255, 0, 255), np.int16)).sum(2) > 110).astype(np.float32), (0, 0), 0.7)[..., None]
        ov = o * (1 - mm) + np.array(C("#a23c2c"), np.float32) * (1 + cell_noise(W, H, 2, i)[..., None] * 0.25) * mm
        return np.clip(ov, 0, 255).astype(np.uint8)

    def rim(ov, i, x, y, r):  # a gilded circle over the edge of the portrait
        line = np.zeros((H, W), np.float32)
        cv2.circle(line, (x, y), r, 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        ov = gild(ov, line, 3 + i)
        cv2.circle(ov, (x, y), r + max(2, int(H * 0.004)), GOLD_DARK, max(1, int(H * 0.002)), cv2.LINE_AA)
        return ov

    return medallions.row(P, W, H, _blank_page(W, H, 3).copy(), ring, _round_photo, rim)


class Medallions(medallions.MedallionRow):
    """the girls in illuminated medallions: round portraits ringed with gold, in the red crown of the painted dovecotes; they open one by one, in time with the music. P = [(photo, cx, cy, share of the height), …]"""

    def built(s, W, H):
        return _medallions(s.P, W, H, s.g)

    def plate(s, o, t, d, W, H):
        if s.tr or s.fr:
            img, al = _plate(s.tr, s.fr, H, 0.056)
            e = ease_out((t - 0.2) / 0.4)
            o = lay(o, img, al, W / 2 - img.shape[1] / 2, H * 0.955 - img.shape[0], e)
        return o


@functools.lru_cache(2)
def _semse_page(n, cx, cy, k, W, H, side):
    o = _blank_page(W, H, 2).copy()
    r = int(H * 0.255)
    x, y = int(W * 0.37), int(H * 0.50)
    o = semse(o, x, y, r)
    for sg in (-1, 1):
        yy = y + sg * r * 1.86
        c = np.zeros((H, W), np.uint8)
        poly(c, place(blade((0, -0.5), (0, 0), (0, 0.5), 0.26, n=20, tip=1.0), x, yy, r * 0.34), 255)
        o = gild(o, c.astype(np.float32) / 255, 5)
        poly(o, place(blade((0, -0.5), (0, 0), (0, 0.5), 0.26, n=20, tip=1.0), x, yy, r * 0.22), COBALT)
        disc(o, x, yy, r * 0.028, GOLD_LIGHT)
    p = _round_photo(n, r, cx, cy, k)
    al = np.zeros((2 * r, 2 * r), np.uint8)
    cv2.circle(al, (r, r), r - 1, 255, -1, cv2.LINE_AA)
    o = lay(o, p, al, x - r, y - r, 1.0, 0.0)
    cv2.circle(o, (x, y), r, GOLD_DARK, max(2, int(H * 0.004)), cv2.LINE_AA)
    return o


class Semse:
    """the guide's page: her portrait at the heart of a şemse, the gilded sun medallion of illuminated books. No other page of the film has this ornament."""

    def __init__(s, n, cx, cy, k, tr=None, fr=None):
        s.n, s.cx, s.cy, s.k, s.tr, s.fr = n, cx, cy, k, tr, fr

    def image(s, t, d, W, H, under=None):
        o = _semse_page(s.n, s.cx, s.cy, s.k, W, H, "m").copy()
        if s.tr or s.fr:
            img, al = _plate(s.tr, s.fr, H, 0.064)
            o = lay(o, img, al, W * 0.775 - img.shape[1] / 2, H * 0.50 - img.shape[0] / 2, ease_out((t - 0.5) / 0.5))
        return engine.zoomed(o, 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))


# ---------------------------------------------------------------- the finale: frieze of friends, wall of tiles, ring of heads
@functools.lru_cache(2)
def _frieze(ns, hp, H):
    T = []
    for n in ns:
        T.append(_bordered(_fit(n, int(hp * ratio(n)), hp), "or", H))
    return T


class Frieze(parade.SwayingParade):
    """the friends parade: the evening photos pass in procession between two kilims sliding in opposite directions, each one sways in time with the music"""

    def prints(s, H):
        return _frieze(s.ns, int(H * s.hh), H)

    def ground(s, W, H):
        return paper_stock(W, H, 2).copy()

    def band(s, L, h):
        return kilim(L, h, 0, 1)

    def period(s, h):
        return 17 * h / (17 + 8)  # a lozenge and its gap, in the kilim

    def plate(s, o, t, d, W, H, hk):
        if s.tr or s.fr:
            img, al = _plate(s.tr, s.fr, H, 0.056)
            e = ease_out((t - 0.3) / 0.4) * min(1.0, max(0.0, (d - t - 1.2) / 0.3)) if d > 4 else ease_out((t - 0.3) / 0.4)
            o = lay(o, img, al, W / 2 - img.shape[1] / 2, H - hk * 0.5 - img.shape[0] / 2, e)
        return o


def _face(n, i, S, k=2.1):
    """square of S pixels around the i-th face of the photo n (from left to right), with hair, chin and a little room: k = side of the square in face heights"""
    V = sorted(IDX[n]["faces"], key=lambda b: b[0])
    return bright_grade(flip_tiles.face_square(photo(n, 2400), V[i], S, k))


@functools.lru_cache(2)
def _wall(F, cols, rows, W, H):
    S, T, V = flip_tiles.wall(F, cols, rows, W, H, tile, _face, COBALT, ENAMEL)
    background = np.empty((H, W, 3), np.uint8)
    background[:] = C("#1a2f66")
    background = (background * (1 + cell_noise(W, H, 3, 2)[..., None] * 0.2)).astype(np.uint8)
    return S, T, V, background


class Wall(flip_tiles.FlipWall):
    """the tile wall: Iznik tiles flip over one by one, in time with the music, and behind each one there is a friend. F = [(photo, number of the face from left to right), …]"""

    def built(s, W, H):
        return _wall(s.F, s.cols, s.rows, W, H)

    def plate(s, o, t, W, H, n):
        if s.tr or s.fr:
            img, al = _plate(s.tr, s.fr, H, 0.066)
            e = ease_out((t - 0.35 - n * s.step * s.every - 0.2) / 0.35)
            o = lay(o, img, al, W / 2 - img.shape[1] / 2, H / 2 - img.shape[0] / 2, e, 0.6)
        return o


class Dervish(whirl.WhirlingPrint):
    """the ring: the photo of the heads in a circle slowly turns on a large kilim, like a dervish; the photo stays whole, nobody is cut"""

    def pattern(s, w, h):
        return kilim(w, h, 1, 5)

    def print_of(s, H):
        hp = int(H * s.hh)
        return _bordered(_fit(s.n, int(hp * ratio(s.n)), hp), "or", H)

    def label(s, o, t, re):
        return add_label(o, s.tr, s.fr, t, re)


# ---------------------------------------------------------------- transitions
from atelier.wipes import band_sweep, marbling, mosaic_flip, openings, page_moves, stage


def tiles(A, B, e):
    """the tiles flip over one by one, diagonally: the image leaves tile by tile, the whole screen becomes an Iznik wall, then each tile flips over to the new image"""
    return mosaic_flip.tile_flip(A, B, e, lambda S: (tile(S, 0), tile(S, 1)), C("#b7ab90"))


def kilim_tr(A, B, e):
    """a kilim unrolls across the screen: the roll moves forward, leaving the new image behind it"""
    return band_sweep.carpet_roll(A, B, e, lambda H, bw: cv2.rotate(kilim(H, bw, 1, 1), cv2.ROTATE_90_CLOCKWISE))


def page_tr(A, B, e):
    """the page turns: the fold moves from right to left, the paper back of the page is visible, the next page is underneath"""
    return page_moves.page_turn(A, B, e, lambda W, H: paper_stock(W, H, 3))


@functools.lru_cache(2)
def _curtain(W, H):
    return stage.pleated_curtain(W, H, C("#8f1f24"), lambda r, m: gild(r, m, 4))


def curtain(A, B, e):
    """the red theater curtain closes on the image then opens on the next one"""
    return stage.curtain(A, B, e, _curtain(A.shape[1], A.shape[0]))


def _field(W, H):
    return marbling.marbled(W, H, (PAPER, PAPER, C("#5d6f86"), PAPER, C("#a9805a"), PAPER, C("#8a5a50"), PAPER, C("#7f9a94"), PAPER), PAPER, 0.55, False)


def ebru(A, B, e):
    """marbled paper, in muted tones: the marbling passes across, carries A away and leaves B behind (only once in the film)"""
    return marbling.marbling(A, B, e, *_field(A.shape[1], A.shape[0]), trail=0.80)


def nazar_tr(A, B, e):
    """the blue eye: a nazar grows in the middle of the image, its pupil opens on the next one"""
    return openings.eye(A, B, e, C("#16307c"), C("#f4f4ee"), C("#56b4dc"), C("#10141e"), lambda o, x, y, rx, ry: oval(o, x, y, rx, ry, C("#7f9ad8"), -38))


engine.EXTRA.update(nazar=nazar_tr, tiles=tiles, kilim=kilim_tr, page=page_tr, curtain=curtain, ebru=ebru)
