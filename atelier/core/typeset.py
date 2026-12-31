"""Text drawn on a frame: fonts, letters that come in one by one, the label of a shot, place pins.

    font(name, t)                       the font of short name `name` at t pixels (`settings.FONTS` lists them)
    glyph(c, name, taille, coul)        one letter: its coverage and its advance width (kept in memory)
    write_text(o, text, x, y, taille, name, coul, t, sortie, ...)   text, letter by letter, on frame o
    text_width(text, name, taille)     its width, in the unit of `size`
    label(o, text, t, remaining, W, H, cote)   the discreet name at the bottom of a shot (`P(..., name=...)`)
    pin(o, text, x, y, e, taille, subtitle)    a place pin with its tip on (x, y)

Positions and sizes are fractions of the frame, so that the preview and the 4K film show the same thing.
A theme adds a font with `engine.FONTS["name"] = (file, index, weight or None)`; `label` sits higher in cinema
mode (`settings.CINE`), above the bar.

Former French names, still valid: police (font), letter (glyph), write (write_text), width (text_width),
etiquette (label), pastille (pin). Parameter names are the ones the montages use as keywords: `text` (text),
`size` (size), `name` (font name), `colour` (colour, BGR), `out` and `remaining` (time left), `spacing` (letter spacing),
`centre` (centered), `step` (delay between letters), `shadow` (shadow), `side` (side), `subtitle` (subtitle).
"""

import functools
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from atelier.core import settings
from atelier.core.tweens import ease_out


def font(name, t):
    """Font by short name, at size t pixels; a style can add one: engine.FONTS["titre"] = (file, index, weight or None)."""
    f, i, w = settings.FONTS[name]
    F = ImageFont.truetype(f, int(t), index=i)
    if w:
        F.set_variation_by_axes([w])
    return F


@functools.lru_cache(400)
def glyph(c, name, size, colour):
    """One letter in font `name` at `size` pixels: its coverage (0-255) and its advance width (kept in memory)."""
    f = font(name, size)
    b = f.getbbox(c)
    w, h = max(1, b[2] + 8), int(size * 1.5)
    im = Image.new("L", (w + 8, h), 0)
    ImageDraw.Draw(im).text((4, 4), c, 255, font=f)
    return np.array(im), f.getlength(c)


def write_text(o, text, x, y, size, name="big", colour=(255, 255, 255), t=9.0, out=9.0, spacing=0.0, alpha=1.0, centre=True, step=0.035, shadow=0.0):
    """Text, letter by letter; x, y, taille as fractions of the frame (taille: of its height); t = time since the text entered; sortie = time left.

    name: font; coul: color (BGR); inter: extra letter spacing; alpha: opacity; centre: x is the middle of the text instead of
    its left edge; step: delay between two letters, in seconds; shadow: strength of a dark cushion behind the text.
    """
    H, W = o.shape[:2]
    T = size * H
    f = [glyph(c, name, round(T, 1), None) for c in text]
    av = [g[1] + spacing * T for g in f]
    X = x * W - (sum(av) - spacing * T) / 2 if centre else x * W
    Y = y * H - T * 0.72
    if shadow:
        lw = int(sum(av))
        x0, x1, y0, y1 = int(max(0, X - T)), int(min(W, X + lw + T)), int(max(0, Y - T * 0.6)), int(min(H, Y + T * 1.9))
        r = o[y0:y1, x0:x1]
        if r.size:
            hh, ww = r.shape[:2]
            gx = np.linspace(-1, 1, 120)
            gy = np.linspace(-1, 1, 60)[:, None]
            g = np.clip(1 - np.abs(gx) ** 4, 0, 1) * np.clip(1 - gy**2, 0, 1) ** 1.2
            g = cv2.resize((1 - shadow * alpha * min(1, max(0, t) / 0.5) * min(1, max(0, out) / 0.3) * g).astype(np.float32), (ww, hh))
            o[y0:y1, x0:x1] = (r * g[..., None]).astype(np.uint8)
    for i, ((g, _), a) in enumerate(zip(f, av)):
        e = ease_out((t - i * step) / 0.55, 4)
        al = alpha * min(1, max(0, (t - i * step) / 0.22)) * min(1, max(0, out / 0.3))
        if al > 0.003:
            xx, yy = int(round(X)) - 4, int(round(Y + (1 - e) * T * 0.55))
            h, w = g.shape
            a0, b0, a1, b1 = max(0, xx), max(0, yy), min(W, xx + w), min(H, yy + h)
            if a1 > a0 and b1 > b0:
                k = (g[b0 - yy : b1 - yy, a0 - xx : a1 - xx].astype(np.float32) * (al / 255))[..., None]
                r = o[b0:b1, a0:a1]
                o[b0:b1, a0:a1] = (r * (1 - k) + np.array(colour, np.float32) * k + 0.5).astype(np.uint8)
        X += a
    return o


def text_width(text, name, size, spacing=0.0):
    """Width of a text in font `name`, in the unit of `size` (a fraction of the frame height); inter = extra letter spacing."""
    f = font(name, 200)
    return (sum(f.getlength(c) for c in text) / 200 + spacing * (len(text) - 1)) * size


def label(o, text, t, remaining, W, H, side="g"):
    """Name of the animal, discreet, at the bottom; cote: "g" on the left, "d" on the right; t, remaining: time since the shot started, time left."""
    a = min(1, max(0, (t - 0.25) / 0.3)) * min(1, max(0, remaining / 0.25))
    if a <= 0:
        return o
    T = 0.046
    l = text_width(text, "demi", T, 0.10) * H / W
    x = 0.045 if side == "g" else 0.955 - l
    y = 0.835 if settings.CINE else 0.925
    e = ease_out((t - 0.25) / 0.5)
    o = write_text(o, text, x, y, T, "demi", t=t - 0.25, out=remaining, spacing=0.10, centre=False, step=0.012, shadow=0.42)
    b = int((y + 0.017) * H)
    X = int(x * W)
    r = o[b : b + max(2, round(0.0032 * H)), X : X + int(l * W * e)]
    r[:] = (r * (1 - a) + np.array((60, 150, 245)) * a).astype(np.uint8)
    return o


@functools.lru_cache(64)
def _pin_art(text, T, subtitle):
    """Place pin: rounded white plate, dark letters, tip at the bottom, soft shadow; `subtitle` = small red plate above it ("JOUR 3", day 3)."""
    T = int(T)
    f = font("big", T)
    tw = int(f.getlength(text))
    w, h = tw + int(T * 1.2), int(T * 1.7)
    fs = font("big", int(T * 0.50))
    sw = int(fs.getlength(subtitle)) + int(T * 0.6) if subtitle else 0
    sh = int(T * 0.86) if subtitle else 0
    m = int(T * 0.5)
    Wc, Hc = max(w, sw) + 2 * m, h + sh + int(T * 0.45) + 2 * m
    im = Image.new("RGBA", (Wc, Hc), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    x0 = (Wc - w) // 2
    y0 = m + sh
    om = Image.new("L", (Wc, Hc), 0)
    do = ImageDraw.Draw(om)
    do.rounded_rectangle((x0, y0 + int(T * 0.12), x0 + w, y0 + h + int(T * 0.12)), int(h * 0.32), 150)
    om = np.array(om)
    om = cv2.GaussianBlur(om, (0, 0), T * 0.16)
    dr.polygon([(Wc // 2 - int(T * 0.30), y0 + h - 2), (Wc // 2 + int(T * 0.30), y0 + h - 2), (Wc // 2, y0 + h + int(T * 0.40))], (250, 250, 246, 255))
    dr.rounded_rectangle((x0, y0, x0 + w, y0 + h), int(h * 0.32), (250, 250, 246, 255))
    dr.text((Wc // 2, y0 + h // 2), text, (28, 38, 52, 255), font=f, anchor="mm")
    if subtitle:
        xs = x0 + int(T * 0.2)
        dr.rounded_rectangle((xs, y0 - sh + int(T * 0.10), xs + sw, y0 + int(T * 0.16)), int(sh * 0.42), (200, 44, 40, 255))
        dr.text((xs + sw // 2, y0 - sh // 2 + int(T * 0.12)), subtitle, (255, 255, 255, 255), font=fs, anchor="mm")
    a = np.array(im)
    al = np.maximum(a[..., 3], (om * 0.55).astype(np.uint8))
    rgb = a[..., :3].astype(np.float32) * (a[..., 3:4] / 255.0)
    return np.ascontiguousarray(rgb[..., ::-1]), a[..., 3].astype(np.float32) / 255, om.astype(np.float32) / 255 * 0.55, (Wc // 2, y0 + h + int(T * 0.40))


def pin(o, text, x, y, e=1.0, size=0.052, subtitle=None):
    """Lay the place pin with its tip on (x, y), as fractions; e = 0..1 as it appears (it grows from its tip); subtitle = small line above the name."""
    if e <= 0.01:
        return o
    H, W = o.shape[:2]
    rgb, al, om, (px, py) = _pin_art(text, size * H, subtitle)
    k = 0.55 + 0.45 * ease_out(e, 3) + 0.06 * math.sin(math.pi * min(1, e))
    op = min(1.0, e * 3)
    if abs(k - 1) > 0.004:
        rgb, al, om = (cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) for m in (rgb, al, om))
        px, py = int(px * k), int(py * k)
    h, w = al.shape
    X = int(min(max(x * W - px, 0.012 * W), W - w - 0.012 * W))
    Y = int(min(max(y * H - py, 0.012 * H), H - h - 0.012 * H))
    x0, y0, x1, y1 = max(0, X), max(0, Y), min(W, X + w), min(H, Y + h)
    if x1 <= x0 or y1 <= y0:
        return o
    sl = (slice(y0 - Y, y1 - Y), slice(x0 - X, x1 - X))
    r = o[y0:y1, x0:x1].astype(np.float32)
    r = r * (1 - om[sl][..., None] * op)
    r = r * (1 - al[sl][..., None] * op) + rgb[sl] * op
    o[y0:y1, x0:x1] = np.clip(r + 0.5, 0, 255).astype(np.uint8)
    return o
