"""Grade every photo of a film automatically: white balance, levels, shadows, local contrast, sharpness.

A library: it is not run, it is PLUGGED IN. Importing it is enough, at the top of the montage:

    from atelier.image import etalonner        # or, the old way: import etalonner

On import, the module installs itself in `photos.MIEUX` and empties the cache of `photos.photo`: from then
on, every photo read by the engine goes through `grade.grade` instead of the default gentle grading.
This is intended: it is how the module is used. It replaces `enhance`: do not plug in both.

Each photo is measured once, on a reduction to 640 pixels (`measure`): the setting is therefore the same
in 720p and in 4K. In order: white balance on the real greys of the photo (cloud, snow, stone), levels
without burning anything, opened shadows, local contrast, dull colours lifted a little, sharpening dosed
according to the measured sharpness.

Per-photo settings, to fill from the montage (the names are the short names of the photos). Fill these
containers, do not replace them:

    etalonner.MANUAL["DSCF9151"] = (0.74, 1.0, 1.30)    # imposed gains (blue, green, red): a dawn without any grey
    etalonner.STRENGTH["DSCF9170"] = 0.3                # share of the white-balance correction: 0.60 by default,
                                                        # 0 = none (keep the gold of a temple, the blue of a dawn)
    etalonner.HAZE.add("DSCF9140")                      # real haze: to be kept soft

A setting changed after a photo has been read needs `etalonner.measure.cache_clear()` and
`photos.photo.cache_clear()`. A filled-in example: exemples/nepal/couleurs.py.

Old names, still valid (they are the same objects): MANU, FORCE, BRUME, mesures, mieux, epaule.
"""

import functools
import math

import cv2
import numpy as np
from PIL import Image, ImageOps

from atelier.core import photos

MANUAL, STRENGTH, HAZE = {}, {}, set()
MANU, FORCE, BRUME = MANUAL, STRENGTH, HAZE  # old names

LUMA = np.float32((0.114, 0.587, 0.299))  # weights of blue, green and red in the light of a point
DEFAULT_STRENGTH = 0.60  # share of the colour cast removed when nothing is said for the photo
BLACK_SHARE = 0.85  # share of the measured black that is removed: the rest keeps some air in the shadows
HIGHEST_GAIN = 1.32  # a photo is never brightened more, even one without any white
RADIUS = 14  # radius of the smoothing of the base, in pixels of the image reduced to 400 on its long side: it follows the image size


def _to_light(f):
    """From screen values (0 to 1) to real light."""
    return np.power(f, 2.2)


def _to_screen(f):
    """From real light to screen values."""
    return np.power(np.maximum(f, 0), 1 / 2.2)


_lin, _dev = _to_light, _to_screen  # old names


def shoulder(x, k=0.80):
    """Above k, light rounds off towards 1 without ever reaching it: sky and snow keep their texture."""
    d = 1 - k
    return np.where(x > k, k + d * (1 - np.exp(-(np.maximum(x, k) - k) / d)), x)


epaule = shoulder  # old name


def _reduction(n):
    """Return photo `n` reduced to 640 pixels on its long side, turned upright, in BGR from 0 to 1."""
    with Image.open(f"{photos.D}/originaux/{photos.FICH[n]}") as file:
        im = ImageOps.exif_transpose(file).convert("RGB")
    im.thumbnail((640, 640))
    f = np.asarray(im)[..., ::-1].astype(np.float32) / 255
    if photos.ROT.get(n):
        f = np.rot90(f, photos.ROT[n])
    return f


def _white_balance(f, n):
    """Return the gains (blue, green, red) that make the greys of the photo neutral; (1, 1, 1) if it has almost none."""
    L = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_BGR2LAB)
    l, c = L[..., 0], np.hypot(L[..., 1], L[..., 2])  # lightness (0 to 100) and vividness of the colour
    m = (l > 22) & (l < 93) & (c < 20) & (f.max(2) < 0.985)
    g = np.ones(3, np.float32)
    if m.mean() > 0.02:  # the greys of the photo (stone, snow, cloud, haze): they are the ones that must be neutral
        s = m & (c <= np.quantile(c[m], 0.5))
        bl = (l > 80) & (l < 98) & (c < 9) & (f.max(2) < 0.995)
        if bl.mean() > 0.012 and n not in STRENGTH:
            s = bl  # clouds or snow: the best reference; the blue veil of the distance is not one
        q = np.median(_to_light(f[s]), 0)
        q = np.maximum(q, 1e-3)
        k = STRENGTH.get(n, DEFAULT_STRENGTH) * min(1.0, m.mean() / 0.10)  # few greys: a cautious correction
        g = np.clip((q.mean() / q) ** k, 0.86, 1.18)
    if n in MANUAL:
        g = np.float32(MANUAL[n])
    return g


@functools.lru_cache(400)
def measure(n):
    """Return (blue-green-red gains, black, median, white, sharpness) of photo `n`, measured once on its reduction to 640 pixels.

    Black, median and white are the percentiles 0.6, 50 and 99.5 of the light after white balance (from 0 to 1);
    the sharpness is the 96th percentile of the fine detail (Laplacian)."""
    f = _reduction(n)
    g = _white_balance(f, n)
    b = _to_screen(_to_light(f) * g)
    y = b @ LUMA
    lo, me, hi = np.percentile(y, (0.6, 50, 99.5))
    lo = min(lo, 0.06 if n in HAZE else 0.17)  # a black measured too high (haze, milky backlight) is only partly removed
    y0 = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    net = float(np.percentile(np.abs(cv2.Laplacian(y0, cv2.CV_32F)), 96))
    return g, float(lo), float(me), float(hi), net


mesures = measure  # old name (same cache)


def _levels(f, lo, me, hi):
    """Black removed and white brought close to the maximum; return (image, median once set)."""
    f = (f - lo * BLACK_SHARE) / (1 - lo * BLACK_SHARE)
    hi = (hi - lo * BLACK_SHARE) / (1 - lo * BLACK_SHARE)
    me = max(0.05, (me - lo * BLACK_SHARE) / (1 - lo * BLACK_SHARE))
    f = np.maximum(f, 0) * min(HIGHEST_GAIN, 0.95 / max(hi, 0.3))
    me = min(0.9, me * min(HIGHEST_GAIN, 0.95 / max(hi, 0.3)))
    return f, me


def _base(y):
    """Return the light `y` smoothed without crossing the edges (guided filter, computed on a reduction to 400 pixels)."""
    h, w = y.shape
    k = max(1, round(max(h, w) / 400))
    p = cv2.resize(y, (w // k, h // k), interpolation=cv2.INTER_AREA)
    bo = lambda x: cv2.blur(x, (2 * RADIUS + 1, 2 * RADIUS + 1))
    mu = bo(p)
    va = bo(p * p) - mu * mu
    A = va / (va + 0.006)
    B = mu * (1 - A)
    base = cv2.resize(bo(A), (w, h)) * y + cv2.resize(bo(B), (w, h))
    return np.maximum(base, 1e-3)


def _tones(y, base, me, haze):
    """Return the new light: median brought towards 0.45, shadows opened, local detail strengthened, a slight S-shaped contrast."""
    ga = float(np.clip(math.log(0.45) / math.log(me), 0.74, 1.10))
    om = np.clip((0.42 - base) / 0.42, 0, 1)  # 1 in the black, 0 above 0.42
    nb = np.power(base, ga) * (1 + 0.38 * om * (1 - om) * 2)  # middle shadows come up, deep black stays black
    de = y / base
    de = np.power(np.clip(de, 0.3, 3), 1.10 if haze else 1.22)  # the detail around the base: local contrast
    ny = nb * de
    return ny + 0.10 * np.sin(2 * np.pi * np.clip(ny, 0, 1)) * -0.45


def _colors(f):
    """Dull colours lifted a little, vivid ones left alone."""
    gr = (f @ LUMA)[..., None]
    ch = f.max(2, keepdims=True) - f.min(2, keepdims=True)
    return gr + (f - gr) * (1 + 0.16 * np.clip(1 - ch * 1.6, 0, 1))


def _sharpen(f, net):
    """Dosed sharpening: strong for a soft photo, light for one that is already crisp; the radius follows the image size."""
    h, w = f.shape[:2]
    s = max(0.6, max(h, w) / 1900)
    q = float(np.clip(0.95 - net / 60, 0.30, 0.85))
    d = f - cv2.GaussianBlur(f, (0, 0), s)
    return f + q * np.clip(d, -0.09, 0.09)  # the added detail is bounded: no fringe around hard edges


def grade(a, n):
    """Return the BGR uint8 image `a` of photo `n`, graded (same size, uint8); this is the function plugged into `photos.MIEUX`."""
    g, lo, me, hi, net = measure(n)
    f = a.astype(np.float32) / 255
    f = _to_screen(_to_light(f) * g)
    f, me = _levels(f, lo, me, hi)
    y = f @ LUMA
    ny = _tones(y, _base(y), me, n in HAZE)
    f = f * (ny / np.maximum(y, 1e-3))[..., None]
    f = np.where(np.isfinite(f), f, 0)
    f = _colors(f)
    f = shoulder(f)
    f = _sharpen(f, net)
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)


mieux = grade  # old name

# the plug: importing this module is enough to grade every photo of the film (see the documentation at the top)
photos.MIEUX = grade
photos.photo.cache_clear()
