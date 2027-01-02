"""Names written on a map: the halo that keeps them readable over the drawing, the side of the dot they go to, names turned along a line.

A library, not a tool. The letters themselves are drawn by each map with its own fonts; shared here:

- `halo(mask, grow, sigma)`: the mask of some letters (or of a figure), widened then softened: what is painted in a
  pale or dark colour under the letters;
- `beside(x, width, side, gap)`: where a name starts, to the right, to the left, above or below its dot;
- `write_rotated(image, text, x, y, size, angle, font)`: a name with its halo, turned by an angle (the names of
  the terrain maps).
- `word(text, height, font)`: a word as an opacity mask with its soft shadow, for names laid over a photograph or
  a rendered landscape (the corner marker of `thread_marker`, the names of `terrain/route_overlay`).

Used by `light_map`, `itinerary`, `sea_chart`, `road_map`, `topo_map`, `thread_marker` and `terrain/route_overlay`.
This module needs neither a film nor the engine.
"""

import functools
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIDES = ("r", "l", "t", "b")  # where a name is written around its dot: right, left, top, bottom


def halo(mask, grow, sigma, ellipse=False):
    """Return the mask (0 to 255) widened by a `grow` x `grow` pixel brush (square, or round with `ellipse`) then blurred by `sigma`."""
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)) if ellipse else np.ones((grow, grow), np.uint8)
    return cv2.GaussianBlur(cv2.dilate(mask, brush), (0, 0), sigma)


def beside(x, width, side="r", gap=0.0):
    """Return the left edge of a name `width` wide written beside a dot at abscissa x.

    `side`: "r" to the right of the dot (`gap` away from it), "l" to the left, "t" or "b" centred above or below it.
    """
    if side not in SIDES:
        raise KeyError(side)
    if side == "r":
        return x + gap
    if side == "l":
        return x - gap - width
    return x - width / 2


def write_rotated(image, text, x, y, size, angle, font, colour=(45, 40, 38), halo_colour=(250, 252, 253), dx=0.0, centred=False):
    """Write `text`, `size` pixels high, into the image at (x, y), rotated by `angle` (radians, counter-clockwise), with a light halo.

    `font`: the path of a TrueType font. The text starts to the right of the point (shifted by dx), or is centred on
    it with `centred`. Nothing is written if it would go over the edge of the image.
    """
    f = ImageFont.truetype(font, size)
    b = f.getbbox(text)
    w, h = b[2] + size, b[3] + size
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).text((size // 2, size // 2 - b[1] // 2), text, font=f, fill=255)
    m = np.asarray(im)
    R = int(math.hypot(w, h)) + 4
    c = np.zeros((2 * R, 2 * R), np.uint8)  # a square large enough to turn the text around its point
    y0 = R - h // 2
    x0 = R - w // 2 if centred else R + int(dx)
    n = min(w, 2 * R - x0)
    c[y0 : y0 + h, x0 : x0 + n] = m[:, :n]
    c = cv2.warpAffine(c, cv2.getRotationMatrix2D((R, R), math.degrees(angle), 1), (2 * R, 2 * R))
    x, y = int(x), int(y)
    H, W = image.shape[:2]
    if x - R < 0 or y - R < 0 or x + R > W or y + R > H:
        return
    r = image[y - R : y + R, x - R : x + R].astype(np.float32)
    ha = np.clip(halo(c, max(3, size // 9), size / 22) / 200.0, 0, 1)[..., None]
    r = r * (1 - ha * 0.9) + np.float32(halo_colour) * ha * 0.9
    a = c[..., None] / 255.0
    image[y - R : y + R, x - R : x + R] = np.clip(r * (1 - a) + np.float32(colour) * a, 0, 255).astype(np.uint8)


@functools.lru_cache(96)
def word(text, height, font):
    """Return (mask, shadow, margin) of `text` written `height` pixels high: two float arrays of the same size, 0 to 1.

    `font`: the path of a TrueType font, or (path, index of the face in the file). `mask` is the opacity of the
    letters, `shadow` a soft dark ground to lay under them (already weighted: at most 0.62), and `margin` the empty
    border around the letters, in pixels: the first letter starts `margin` pixels inside the arrays.
    """
    file, index = (font, 0) if isinstance(font, str) else font
    f = ImageFont.truetype(file, height, index=index)
    b = f.getbbox(text)
    m = int(height * 0.35)
    im = Image.new("L", (b[2] - b[0] + 2 * m, int(height * 1.1) + 2 * m), 0)
    ImageDraw.Draw(im).text((m - b[0], m - height * 0.05), text, font=f, fill=255)
    a = np.array(im).astype(np.float32) / 255
    return a, np.clip(cv2.GaussianBlur(a, (0, 0), height * 0.10) * 1.5, 0, 1) * 0.62, m
