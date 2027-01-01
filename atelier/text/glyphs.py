"""Words rasterised once, then laid over a picture. Each rasteriser keeps the margins, the anchor and the cache its first user gave it: they show on screen.

Fonts
    named_font(size, name)             a system font by short name ("phosphate", "din")
    variable_font(path, size, weight) a variable font file at a given weight

Masks and stickers (cached)
    word_mask(text, font, size)       mask of a word, 4 px margins, 1.35 size high; laid by `shadowed`
    tight_mask(text, name, size)       mask in an engine font, cropped to the ink sideways, 3 px margins; `cap_lines` finds its capitals
    tracked_mask(text, h, spacing…)   mask drawn letter by letter with extra spacing (variable font at a weight)
    cropped(text, name, size, colour)  (bgr, alpha) cropped to the ink, with an optional outline
    sticker(text, size, colour…)      painted lettering with a hard offset shadow: (premultiplied bgr, alpha)
    dot_grid(text, rows, font_at)     the text as a coarse grid of booleans (studs, pixels, stitches)

Written straight into a frame
    shadowed(o, text, x, y, T…)       sharp word with a soft shadow; positions and size as fractions of the frame
    spaced(o, text, x, y, T…)         text placed all at once, in pixels, with letter spacing and an optional halo
    ink(o, mask, colour, strength)    lays a mask down as ink
    written_mask(W, H, text, x, y…)   the text as the engine writes it, as a float mask (to carve, to emboss)
"""

import functools

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atelier import paths
from atelier.core import engine

DIN = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"
CINZEL = paths.A + "/fonts/Cinzel.ttf"
WEIGHTS = {CINZEL: 800}  # variable fonts: the weight they are drawn with


@functools.lru_cache(300)
def word_mask(t, font, T, headroom=0.0):
    """Mask of the text `t` in the font file `font`, T pixels high: 4 pixels of margin on each side, 1.35 T high.

    headroom = room added above the text, as a fraction of T, for the accents of capitals (VOLCÁN, CAÑÓN, ÉCRINS): 0.32 holds them.
    """
    f = ImageFont.truetype(font, T)
    if font in WEIGHTS:
        f.set_variation_by_axes([WEIGHTS[font]])
    b = f.getbbox(t)
    h = int(T * headroom)
    im = Image.new("L", (b[2] + 8, int(T * 1.35) + h), 0)
    ImageDraw.Draw(im).text((4, h), t, font=f, fill=255)
    return np.asarray(im)


def size(T, H):
    """Height in pixels of a text of size T (fraction of the height H of the frame): never under 8 pixels."""
    return max(8, round(T * H))


def shadowed(o, t, x, y, T, colour=(255, 255, 255), al=1.0, anchor="l", font=DIN, headroom=0.0):
    """Sharp text with a soft shadow, written in `o`; -> o.

    x, y (top of the text) and T as fractions of the width and height; anchor: "l" = left, "r" = right, "c" = centre;
    colour = BGR, al = opacity; headroom: see `word_mask` (the text keeps its place, the accents rise above y).
    """
    if al <= 0.004:
        return o
    H, W = o.shape[:2]
    m = word_mask(t, font, size(T, H), headroom) if headroom else word_mask(t, font, size(T, H))
    h, w = m.shape
    X = int(x * W - (0 if anchor == "l" else w if anchor == "r" else w / 2))
    Y = int(y * H) - int(size(T, H) * headroom)
    q = int(T * H * 0.5) + 2
    x0, y0, x1, y1 = max(0, X - q), max(0, Y - q), min(W, X + w + q), min(H, Y + h + q)
    c = np.zeros((h + 2 * q, w + 2 * q), np.float32)
    c[q : q + h, q : q + w] = m / 255.0
    om = cv2.GaussianBlur(c, (0, 0), max(1.0, q * 0.32))
    c = c[y0 - Y + q : y1 - Y + q, x0 - X + q : x1 - X + q, None]
    om = om[y0 - Y + q : y1 - Y + q, x0 - X + q : x1 - X + q, None]
    r = o[y0:y1, x0:x1].astype(np.float32)
    r = r * (1 - np.clip(om * 1.5, 0, 0.72) * al)
    o[y0:y1, x0:x1] = (r * (1 - c * al) + np.float32(colour) * c * al + 0.5).astype(np.uint8)
    return o


# ---------------------------------------------------------------- fonts
SYSTEM_FONTS = {"phosphate": ("/System/Library/Fonts/Phosphate.ttc", 1), "din": (DIN, 0)}  # short name -> (file, index of the face)


def named_font(t, name="phosphate"):
    """The system font `name` (a key of SYSTEM_FONTS) at t pixels."""
    path, index = SYSTEM_FONTS[name]
    return ImageFont.truetype(path, int(t), index=index)


@functools.lru_cache(64)
def variable_font(path, t, weight=800):
    """The variable font file `path` at t pixels and at `weight` on its weight axis (the other axes at their default)."""
    f = ImageFont.truetype(path, t)
    try:
        ax = f.get_variation_axes()
        f.set_variation_by_axes([weight if b"eight" in a["name"] else a["default"] for a in ax])
    except Exception:  # noqa: BLE001  (not a variable font: it is used as it is)
        pass
    return f


# ---------------------------------------------------------------- masks
@functools.lru_cache(400)
def tight_mask(text, name, T):
    """Mask of `text` in the engine font `name` at T pixels: cropped to the ink sideways, full line height, 3 pixels of margin."""
    f = engine.font(name, T)
    asc, desc = f.getmetrics()
    l, _, r, _ = f.getbbox(text)
    im = Image.new("L", (r - l + 6, asc + desc + 6), 0)
    ImageDraw.Draw(im).text((3 - l, 3), text, font=f, fill=255)
    return np.asarray(im)


@functools.lru_cache(400)
def cap_lines(name, T, bottom, capitals="İHÇ", descenders="pg"):
    """Rows (first, last + 1) of `tight_mask` holding the ink of capitals with their accents, and of descenders when `bottom` is set."""
    g = tight_mask(capitals + (descenders if bottom else ""), name, T)
    ys = np.where(g.max(1) > 40)[0]
    return int(ys.min()), int(ys.max()) + 1


@functools.lru_cache(120)
def tracked_mask(text, h, spacing, font, weight=None):
    """Mask of `text` drawn letter by letter, each `spacing` * h further than its width; font file `font` at h pixels (`weight` for a variable font)."""
    F = ImageFont.truetype(font, h)
    if weight is not None:
        F.set_variation_by_axes([weight])
    x = [0.0]
    for c in text:
        x.append(x[-1] + F.getlength(c) + spacing * h)
    im = Image.new("L", (int(x[-1]) + 8, int(h * 1.5)), 0)
    d = ImageDraw.Draw(im)
    for c, a in zip(text, x):
        d.text((a + 2, h * 0.15), c, 255, font=F)
    return np.asarray(im)


@functools.lru_cache(256)
def cropped(txt, name, T, colour, contour=None, ep=0):
    """Text in the engine font `name` -> (bgr, alpha) cropped to the ink (2 px margins); T = height in pixels; ep = width of an outline of colour `contour`."""
    F = engine.font(name, T)
    b = F.getbbox(txt, stroke_width=ep)
    w, h = b[2] - b[0] + 4, b[3] - b[1] + 4
    m = Image.new("L", (w, h))
    ImageDraw.Draw(m).text((2 - b[0], 2 - b[1]), txt, font=F, fill=255, stroke_width=ep, stroke_fill=255)
    al = np.array(m)
    if ep:
        m2 = Image.new("L", (w, h))
        ImageDraw.Draw(m2).text((2 - b[0], 2 - b[1]), txt, font=F, fill=255)
        k = (np.array(m2).astype(np.float32) / 255)[..., None]
        im = np.array(contour, np.float32) * (1 - k) + np.array(colour, np.float32) * k
    else:
        im = np.full((h, w, 3), colour, np.float32)
    return im.astype(np.uint8), al


def paint_sticker(txt, T, colour, shadow, name="phosphate", contour=None, min_offset=0):
    """Painted lettering -> sticker (premultiplied bgr float, alpha 0..1): solid letters, hard offset shadow (no blur), optional outline.

    T = height in pixels; shadow = colour of the shadow (None: no shadow), offset by 7 % of T and at least `min_offset` pixels;
    contour = colour of an outline 5 % of T wide; name = a key of SYSTEM_FONTS. Half of T of margin all around.
    """
    f = named_font(T, name)
    tw = int(f.getlength(txt))
    pad = int(T * 0.5)
    im = Image.new("RGBA", (tw + 2 * pad, int(T * 1.5) + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dx = max(min_offset, int(T * 0.07))
    rgb = lambda c: (c[2], c[1], c[0], 255)  # noqa: E731
    stroke = int(T * 0.05) if contour is not None else 0
    if shadow is not None:
        d.text((pad + dx, pad + dx), txt, rgb(shadow), font=f, stroke_width=stroke, stroke_fill=rgb(shadow))
    d.text((pad, pad), txt, rgb(colour), font=f, stroke_width=stroke, stroke_fill=rgb(contour) if contour is not None else None)
    a = np.array(im)
    return a[..., 2::-1].astype(np.float32) * (a[..., 3:4] / 255.0), a[..., 3].astype(np.float32) / 255


@functools.lru_cache(256)
def sticker(txt, T, colour, shadow, name="phosphate"):
    """`paint_sticker` without outline, shadow offset of 2 pixels at least, kept in memory (do not write into the result)."""
    return paint_sticker(txt, T, colour, shadow, name, None, 2)


def dot_grid(tx, h, font_at, threshold=0.46):
    """The text as a grid of booleans about 1.7 h rows high (True = ink), the capitals h rows high: drawn 20 times larger with
    font_at(size) and averaged; a cell is inked when more than `threshold` of it is."""
    f = font_at(h * 20)
    w = round(f.getlength(tx))
    im = Image.new("L", (w + 40, h * 34), 0)
    ImageDraw.Draw(im).text((20, h * 27), tx, font=f, fill=255, anchor="ls")
    a = np.asarray(im)
    k = a.shape[1] // 20
    return np.asarray(im.resize((k, round(a.shape[0] / 20)), Image.BOX)) / 255.0 > threshold


# ---------------------------------------------------------------- written straight into a frame
def spaced_width(s, T, name="lum", spacing=0.0):
    """Width in pixels of `s` in the engine font `name` at T pixels, with `spacing` * T between letters."""
    f = engine.font(name, max(4, int(round(T))))
    return sum(f.getlength(c) for c in s) + spacing * T * (len(s) - 1)


def spaced(o, s, x, y, T, name="lum", colour=(0, 0, 0), anchor="mm", spacing=0.0, halo=None, alpha=1.0):
    """Text placed all at once (map names, plates), written in `o`; -> o.

    x, y in pixels, T = font height in pixels; anchor = PIL-like anchor: l/m/r sideways, then s (baseline) or m (middle);
    spacing = extra letter spacing as a fraction of T; halo = light colour spread around the letters; alpha = opacity.
    """
    f = engine.font(name, max(4, int(round(T))))
    av = [f.getlength(c) + spacing * T for c in s]
    L = sum(av) - spacing * T
    x0 = x - (L / 2 if anchor[0] == "m" else (L if anchor[0] == "r" else 0))
    m = int(T * 0.9) + 6
    X0, Y0, X1, Y1 = int(x0) - m, int(y - T) - m, int(x0 + L) + m, int(y + T) + m
    H, W = o.shape[:2]
    X0c, Y0c, X1c, Y1c = max(0, X0), max(0, Y0), min(W, X1), min(H, Y1)
    if X1c <= X0c or Y1c <= Y0c:
        return o
    im = Image.new("L", (X1 - X0, Y1 - Y0), 0)
    dr = ImageDraw.Draw(im)
    xx = x0 - X0
    for c, a in zip(s, av):
        dr.text((xx, y - Y0), c, 255, font=f, anchor="ls" if anchor[1] == "s" else "lm")
        xx += a
    k = np.asarray(im, np.float32)[Y0c - Y0 : Y1c - Y0, X0c - X0 : X1c - X0] / 255 * alpha
    r = o[Y0c:Y1c, X0c:X1c].astype(np.float32)
    if halo is not None:
        hk = np.clip(cv2.GaussianBlur(k, (0, 0), max(1.2, T * 0.10)) * 2.6, 0, 1)[..., None] * 0.82
        r = r * (1 - hk) + np.array(halo, np.float32) * hk
    r = r * (1 - k[..., None]) + np.array(colour, np.float32) * k[..., None]
    o[Y0c:Y1c, X0c:X1c] = np.clip(r, 0, 255).astype(np.uint8)
    return o


def written_mask(W, H, s, x, y, T, font, spacing=0.0, centre=True):
    """Mask (float 0..1, H x W) of the text `s` as the engine writes it: x, y, T as fractions of the frame, font = engine font."""
    return engine.write_text(np.zeros((H, W, 3), np.uint8), s, x, y, T, font, spacing=spacing, centre=centre)[..., 0].astype(np.float32) / 255


def ink(o, m, colour=(0, 0, 0), strength=0.92):
    """Lays down ink in `o` (m = mask 0-255, same size): the ink covers the paper up to `strength`; -> o."""
    k = (m.astype(np.float32) * (strength / 255))[..., None]
    o[:] = (o * (1 - k) + np.array(colour, np.float32) * k).astype(np.uint8)
    return o
