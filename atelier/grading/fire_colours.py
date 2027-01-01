"""Colours of fire: lava that fades goes from yellow to orange, then to dark red, never to olive.

    tint(o, k=1.0)    the image with its fire put back on that path; to apply after any blend of images of fire
    EMBER             a palette from cold basalt to live lava, as a table of 1024 BGR colours (EMBER[0] black, EMBER[1023] pale yellow)

Mixing two images of fire (a dissolve, a blur, a resize) gives greenish yellows and olive browns that no flame has.
`tint` removes only the green in excess, and only where the pixel is fire (little blue); the rest of the image is left alone.
"""

import cv2
import numpy as np

_RED = np.array([0, 60, 110, 160, 200, 230, 255], np.float32)
_GREEN = np.array([0.03, 0.05, 0.09, 0.20, 0.42, 0.72, 1.0], np.float32)  # for a fire of that brightness, the share of green it may hold

_STOPS = np.float32(
    [
        (0, 0, 0, 0),
        (0.10, 16, 6, 22),
        (0.28, 46, 14, 60),
        (0.46, 112, 26, 68),
        (0.62, 186, 48, 40),
        (0.78, 244, 118, 24),
        (0.92, 255, 196, 70),
        (1, 255, 226, 140),
    ]
)  # position, R, G, B
EMBER = np.stack([np.interp(np.arange(1024) / 1023, _STOPS[:, 0], _STOPS[:, k]) for k in (3, 2, 1)], 1).astype(np.float32)


def tint(o, k=1.0):
    """o: a BGR image (float or 8 bits), returned in the same type; k: strength, 0..1."""
    a = o.astype(np.float32)
    b, g, r = cv2.split(a)
    lut = np.interp(np.arange(256), _RED, _GREEN).astype(np.float32)
    m = np.maximum(r, g)
    gm = m * lut[np.clip(m, 0, 255).astype(np.uint8)]
    fire = np.clip((g - b * 1.15) / np.maximum(g, 8.0) * 2.2, 0, 1) * k
    tr = np.maximum(0, g - gm) * fire
    r2 = np.minimum(255, r + tr * 0.28)
    a = cv2.merge([b * (1 - tr / np.maximum(g, 1.0)), g - tr, r2])
    return np.clip(a, 0, 255).astype(np.uint8) if o.dtype == np.uint8 else a
