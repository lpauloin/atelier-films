"""Photo-by-photo colour adjustments, chosen by name in tables that the film fills in. Colour only: never a local retouch of a face.

Each table is {photo name: setting}; a photo absent from a table is left alone by that step.

    tint(o, gains)                 gains = (blue, green, red[, saturation]) multiplies the channels
    warm(o, k, gamma)              a photo taken in the shade, bluish: warmed by k, lightened by gamma < 1
    lift_shadows(o, lift, warmth)   the dark parts lifted and warmed
    reds(o, k)                     the reds (and only them) multiplied by k
    toned(o, gamma, sat, gains)    channel gains, then a gamma, then the saturation: one setting that rebalances a whole photo
    adjust(o, n, …)                the whole chain for photo n, in the order above (denoising first, evening skin before the reds)
"""

import cv2
import numpy as np

from atelier.grading import skin


def tint(o, gains):
    """Channels multiplied by gains[:3] (BGR); a fourth value multiplies the saturation."""
    f = o.astype(np.float32) * np.array(gains[:3], np.float32)
    if len(gains) > 3:
        m = f.mean(2, keepdims=True)
        f = m + (f - m) * gains[3]
    return np.clip(f, 0, 255).astype(np.uint8)


def warm(o, k, gamma):
    """Warmer by k (Lab units towards yellow, a quarter of it towards red) and lightness raised to the power `gamma`."""
    lab = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] = 255 * (lab[..., 0] / 255) ** gamma
    lab[..., 2] += k
    lab[..., 1] += k * 0.25
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def lift_shadows(o, lift, warmth):
    """The shadows lifted by `lift` (Lab lightness) and warmed by `warmth`; the highlights do not move."""
    lab = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
    w = np.clip(1 - lab[..., 0] / 185, 0, 1) ** 1.3
    lab[..., 0] += lift * w * np.clip(lab[..., 0] / 60, 0, 1)
    lab[..., 2] += warmth * w
    lab[..., 1] += warmth * 0.3 * w
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def reds(o, k):
    """The red side of the Lab green-red axis multiplied by k (below 1: calmer reds); greens untouched."""
    lab = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1] - 128
    lab[..., 1] = 128 + np.where(a > 0, a * k, a)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def toned(o, gamma, saturation, gains):
    """The photo with its channels multiplied by `gains` (BGR), raised to the power `gamma` (below 1: lighter), its saturation multiplied by `saturation`."""
    f = np.clip(o.astype(np.float32) / 255 * np.array(gains, np.float32), 0, 1) ** gamma
    m = f.mean(2, keepdims=True)
    return (np.clip(m + (f - m) * saturation, 0, 1) * 255).astype(np.uint8)


def adjust(o, n, soften=(), tints=(), warmth=(), shadows=(), evenings=(), red=()):
    """Photo `n` (image `o`) after the adjustments its name asks for in each table.

    soften     {n: (h, hColor)} denoising (`cv2.fastNlMeansDenoisingColored`)
    tints      {n: (b, g, r[, saturation])}
    warmth     {n: (k, gamma)}
    shadows    {n: (lift, warmth)}
    evenings   {n: strength} of `skin.evening`
    red        {n: k} of `reds`
    """
    if n in soften:
        h, c = soften[n]
        o = cv2.fastNlMeansDenoisingColored(o, None, h, c, 5, 15)
    if n in tints:
        o = tint(o, tints[n])
    if n in warmth:
        o = warm(o, *warmth[n])
    if n in shadows:
        o = lift_shadows(o, *shadows[n])
    if n in evenings:
        o = skin.evening(o, evenings[n])
    if n in red:
        o = reds(o, red[n])
    return o
