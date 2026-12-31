"""Place-name plates: a small picture with a name on it, drawn once, that comes into a corner of the shot and leaves before its end.

Every look has its plate (a cartouche, a stone tablet, a ticket, a lacquer plate…). The ART is the look's own function:
it draws the plate once for a text and a frame height and keeps it (`functools.lru_cache`). What the looks share is here:

    presence(t, re, delay, rise, fall…)       how much of the plate is there, 0..1, from the time since the shot began and the time left
    corner(W, H, w, h, side, at_top, y, e…)     where its top-left corner goes: a side, top or bottom, sliding in with e
    corner_box(…)                             the rectangle it covers once settled (to check that it hides no face)
    lay(o, img, al, x, y, e, shadow)           paste with opacity e and a soft drop shadow (uint8 alpha, clipped at the edges)
    lay_float(o, img, al, x, y, e, d…)        the same for a float alpha, with a wider shadow
    shadow_paste(o, img, m, x, y…)            the same through `photos.paste`, the shadow cast by the mask with a border
    corner_label(o, plate, t, re…)            presence + corner + lay: the whole pipeline for a plate (image, alpha)

Two plates need no art: `colour_plate` (a flat coloured rectangle that opens from the left, the text inside) and `band` (a solid
band with a border and a hard shadow that slides in from the left).
"""

import cv2
import numpy as np
from PIL import Image, ImageDraw

from atelier.core.engine import ease_out
from atelier.core.photos import paste
from atelier.text import glyphs


# ---------------------------------------------------------------- when and where
def presence(t, re, delay=0.0, rise=0.35, fall=0.25, pad=0.0, power=3):
    """How much of the plate is there (0..1): it eases in during `rise` seconds after `delay`, and fades during the last `fall` seconds.

    t = seconds since the shot (or the group of shots) began, re = seconds left; pad = seconds granted beyond the end.
    """
    return ease_out((t - delay) / rise, power) * min(1.0, max(0.0, (re + pad) / fall))


def corner(W, H, w, h, side="l", at_top=False, y=None, e=1.0, slide=0.03, left=0.030, right=0.970, top=0.045, bottom=0.955, centre="c"):
    """Top-left corner (x, y), in pixels, of a plate w x h in a frame W x H.

    side     "l": against the left margin; `centre` ("c", or None when the look has no centred plate): in the middle; anything
             else: against the right margin. With centre = "*", "r" is the right margin and anything else the middle.
    at_top     True: under the top margin; False: on the bottom margin; y (fraction of the height) puts its middle there instead
    e        presence: the plate slides in from `slide` of the width further out
    """
    if side == "l":
        x = int(W * left - (1 - e) * W * slide)
    elif (centre is not None and side == centre) or (centre == "*" and side != "r"):
        x = (W - w) // 2
    else:
        x = int(W * right - w + (1 - e) * W * slide)
    yy = int(y * H - h / 2) if y is not None else (int(H * top) if at_top else int(H * bottom - h))
    return x, yy


def corner_box(w, h, W, H, m=0, side="l", at_top=False, y=None, **where):
    """Rectangle (x0, y0, x1, y1) covered by a settled plate w x h, without its margin of m pixels; `where` as for `corner`."""
    x, yy = corner(W, H, w, h, side, at_top, y, 1.0, 0.0, **where)
    return x + m, yy + m, x + w - m, yy + h - m


# ---------------------------------------------------------------- pasting a plate with its shadow
def lay(o, img, al, x, y, e=1.0, shadow=0.35):
    """Pastes img (alpha al, 0-255) with its top-left corner at (x, y), opacity e, soft drop shadow of strength `shadow`; -> o."""
    H, W = o.shape[:2]
    h, w = img.shape[:2]
    x, y = int(x), int(y)
    a0, b0, a1, b1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if a1 <= a0 or b1 <= b0 or e <= 0:
        return o
    if shadow:
        d = max(2, int(H * 0.008))
        sh = cv2.GaussianBlur(al, (0, 0), d * 1.1).astype(np.float32) / 255 * shadow * e
        c0, d0, c1, d1 = max(0, x + d // 2), max(0, y + d), min(W, x + d // 2 + w), min(H, y + d + h)
        if c1 > c0 and d1 > d0:
            r = o[d0:d1, c0:c1]
            o[d0:d1, c0:c1] = (r * (1 - sh[d0 - y - d : d1 - y - d, c0 - x - d // 2 : c1 - x - d // 2, None])).astype(np.uint8)
    k = (al[b0 - y : b1 - y, a0 - x : a1 - x].astype(np.float32) / 255 * e)[..., None]
    r = o[b0:b1, a0:a1]
    o[b0:b1, a0:a1] = (r * (1 - k) + img[b0 - y : b1 - y, a0 - x : a1 - x] * k).astype(np.uint8)
    return o


def lay_float(o, p, al, x0, y0, e, d, shadow=0.55):
    """Pastes the plate p (float BGR, alpha `al` 0..1) at (x0, y0) with opacity e; -> o. The plate must lie inside the frame.

    Its shadow is the alpha blurred over 1.2 d pixels, spread 3 d around and shifted by d: it is skipped where it would leave the frame.
    """
    H, W = o.shape[:2]
    h, w = al.shape
    om = cv2.GaussianBlur(cv2.copyMakeBorder(al, d * 3, d * 3, d * 3, d * 3, cv2.BORDER_CONSTANT), (0, 0), d * 1.2)
    ya, xa = y0 - d * 2, x0 - d * 2
    hh, ww = om.shape
    if ya >= 0 and xa >= 0 and ya + hh <= H and xa + ww <= W:
        o[ya : ya + hh, xa : xa + ww] = (o[ya : ya + hh, xa : xa + ww] * (1 - shadow * e * om[..., None])).astype(np.uint8)
    r = o[y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    k = (al * e)[..., None]
    o[y0 : y0 + h, x0 : x0 + w] = np.clip(r * (1 - k) + p * k, 0, 255).astype(np.uint8)
    return o


def shadow_paste(o, img, m, x, y, border, sigma, strength, dx, dy, opacity=None):
    """Pastes img through its mask m (0-255) at (x, y) with `photos.paste`, over its shadow; -> o.

    The shadow is the mask, with `border` pixels around, blurred by `sigma`, at `strength`, pasted at (x + dx, y + dy);
    opacity scales the mask of the plate itself (None: as it is).
    """
    s = cv2.GaussianBlur(cv2.copyMakeBorder(m, border, border, border, border, cv2.BORDER_CONSTANT, value=0), (0, 0), sigma)
    paste(o, np.zeros((*s.shape, 3), np.uint8), cv2.convertScaleAbs(s, alpha=strength), x + dx, y + dy)
    return paste(o, img, m if opacity is None else cv2.convertScaleAbs(m, alpha=opacity), x, y)


def corner_label(o, plate, t, re, side="l", at_top=False, y=None, timing=(0.0, 0.35, 0.25, 0.0), shadow=0.35, **where):
    """The whole pipeline for a plate = (image, alpha 0-255): it slides into its corner and stays until the end of the shot; -> o.

    plate may be a function without argument that returns it: it is then drawn only once the plate shows.
    timing = (delay, rise, fall, pad) of `presence`; side, at_top, y and `where` as for `corner`.
    """
    e = presence(t, re, *timing)
    if e <= 0:
        return o
    img, al = plate() if callable(plate) else plate
    H, W = o.shape[:2]
    h, w = img.shape[:2]
    x, yy = corner(W, H, w, h, side, at_top, y, e, **where)
    return lay(o, img, al, x, yy, e, shadow)


# ---------------------------------------------------------------- plates without art
def colour_plate_size(text, T, name, H):
    """(width, height) in pixels of the `colour_plate` of `text`, T = size of the text as a fraction of the height H."""
    g = glyphs.tight_mask(text, name, round(T * H))
    y0, y1 = glyphs.cap_lines(name, round(T * H), text != text.upper())
    return g.shape[1] + 2 * int(T * H * 0.30), (y1 - y0) + 2 * int(T * H * 0.17)


def colour_plate(o, text, x, y, T, name="big", background=(0, 0, 0), colour=(255, 255, 255), e=1.0, a=1.0, centre=False, opa=0.94):
    """A coloured plate with the text inside, drawn in `o`; -> (width, height) of the plate in pixels.

    (x, y) = top-left corner in fractions (or top centre if `centre` is set); background, colour = colours of the plate and of the
    letters (BGR); e = opening from left to right; a = opacity; opa = how much the plate covers the picture.
    """
    H, W = o.shape[:2]
    Tp = round(T * H)
    g = glyphs.tight_mask(text, name, Tp)
    y0, y1 = glyphs.cap_lines(name, Tp, text != text.upper())
    px, py = int(Tp * 0.30), int(Tp * 0.17)
    w, h = g.shape[1] + 2 * px, (y1 - y0) + 2 * py
    X = int(x * W - (w / 2 if centre else 0))
    Y = int(y * H)
    if e <= 0 or a <= 0:
        return w, h
    wv = max(1, int(w * min(1.0, e)))
    xa, xb, ya, yb = max(0, X), min(W, X + wv), max(0, Y), min(H, Y + h)
    if xb <= xa or yb <= ya:
        return w, h
    r = o[ya:yb, xa:xb].astype(np.float32)
    r = r * (1 - opa * a) + np.array(background, np.float32) * (opa * a)
    gy0 = y0 - py
    gx0 = -px  # origin of the plate in the image of the letters
    k = np.zeros((yb - ya, xb - xa), np.float32)
    sy0, sx0 = ya - Y + gy0, xa - X + gx0
    yy0, yy1 = max(0, sy0), min(g.shape[0], sy0 + (yb - ya))
    xx0, xx1 = max(0, sx0), min(g.shape[1], sx0 + (xb - xa))
    if yy1 > yy0 and xx1 > xx0:
        k[yy0 - sy0 : yy1 - sy0, xx0 - sx0 : xx1 - sx0] = g[yy0:yy1, xx0:xx1].astype(np.float32) / 255 * a
    r = r * (1 - k[..., None]) + np.array(colour, np.float32) * k[..., None]
    o[ya:yb, xa:xb] = np.clip(r + 0.5, 0, 255).astype(np.uint8)
    return w, h


def band(o, txt, t, re, colour, x=0.045, y=0.90, size=0.064, shadow=(0, 0, 0), border=(255, 255, 255), ink=(246, 240, 228), name="din"):
    """A solid band with the text, a border and a hard offset shadow, drawn in `o`; it slides in from the left and never leaves the frame; -> o.

    x = left edge, y = bottom edge (fractions); size = size of the text; colour, shadow, border = BGR; ink = colour of the
    letters, RGB; name = a font of `glyphs.SYSTEM_FONTS`.
    """
    e = min(ease_out((t - 0.3) / 0.35, 3), max(0.0, re / 0.25))
    if e <= 0 or not txt:
        return o
    H, W = o.shape[:2]
    T = int(H * size)
    f = glyphs.named_font(T, name)
    tw = int(f.getlength(txt))
    bw, bh = tw + int(T * 1.5), int(T * 1.5)
    x0 = int(W * x - (1 - e) * (bw + W * x))
    y0 = int(H * y - bh)
    cv2.rectangle(o, (x0 + int(T * 0.12), y0 + int(T * 0.12)), (x0 + bw + int(T * 0.12), y0 + bh + int(T * 0.12)), shadow, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), colour, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), border, max(2, int(T * 0.07)))
    if x0 + bw > 0:
        im = Image.fromarray(np.ascontiguousarray(o[y0 : y0 + bh, max(0, x0) : x0 + bw, ::-1]))
        ImageDraw.Draw(im).text((bw // 2 - max(0, -x0), bh // 2 + int(T * 0.06)), txt, ink, font=f, anchor="mm")
        o[y0 : y0 + bh, max(0, x0) : x0 + bw] = np.array(im)[..., ::-1]
    return o
