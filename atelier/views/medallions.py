"""Round portraits: a disc cut from a photo, a row of medallions that open one by one.

    disc_portrait(a, r, cx, cy, k)   the disc of radius r cut from the photo `a`
    row(P, W, H, …)                  the page and one overlay per medallion (its ring, its portrait, its rim)
    MedallionRow                     the view: the medallions open one after the other, in a circle growing from their centre

The ornament is the look's: it paints the ground, the ring around each portrait and the rim over its edge.
"""

import cv2
import numpy as np

from atelier.core import engine
from atelier.core.engine import ease_out
from atelier.text import plates


def disc_portrait(a, r, cx, cy, k):
    """Square of 2r pixels holding the round portrait cut from the photo `a`: centred on (cx, cy) (fractions of the photo),
    k = share of the height of the photo covered by the diameter."""
    h, w = a.shape[:2]
    R = k * h / 2
    S = r / R
    M = np.float32([[S, 0, r - cx * w * S], [0, S, r - cy * h * S]])
    return cv2.warpAffine(a, M, (2 * r, 2 * r), flags=cv2.INTER_AREA if S < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def disc_mask(r):
    """Mask (uint8) of the disc inscribed in a square of 2r pixels, one pixel inside it."""
    al = np.zeros((2 * r, 2 * r), np.uint8)
    cv2.circle(al, (r, r), r - 1, 255, -1, cv2.LINE_AA)
    return al


def row(P, W, H, ground, ring, portrait, rim):
    """A row of medallions on a page; -> (page, [(overlay, x, y, zone)], radius).

    P = ((photo, cx, cy, share of the height), …). ground = the page (uint8); ring(o, i, x, y, r) -> the page with the
    ornament of medallion i painted around (x, y); portrait(photo, r, cx, cy, k) -> its disc (see `disc_portrait`);
    rim(ov, i, x, y, r) -> the overlay with the edge of the portrait finished. Each overlay is a whole page: the view
    reveals it inside its `zone`.
    """
    o = ground
    n = len(P)
    r = int(min(H * 0.235, W * 0.78 / n / 2.45))
    L = []
    for i, (nn, cx, cy, k) in enumerate(P):
        x = int(W * (0.5 + (i - (n - 1) / 2) * (0.90 / n)))
        y = int(H * (0.415 + (0.03 if i % 2 else -0.02)))
        ov = ring(o, i, x, y, r)
        ov = plates.lay(ov, portrait(nn, r, cx, cy, k), disc_mask(r), x - r, y - r, 1.0, 0.0)
        ov = rim(ov, i, x, y, r)
        zone = np.zeros((H, W), np.float32)
        cv2.circle(zone, (x, y), int(r * 1.42), 1.0, -1)
        L.append((ov, x, y, zone))
    return o, L, r


class MedallionRow:
    """Round portraits in a row, each in its ornament; they open one by one, in time with the music.

    P = [(photo, cx, cy, share of the height), …]; step = seconds between two openings. A look gives `built(W, H)`
    (see `row`; kept in memory by the look) and `plate(o, t, d, W, H)`, its place name.
    """

    def __init__(s, P, tr=None, fr=None, step=0.6, g=0):
        s.P, s.tr, s.fr, s.step, s.g = tuple(P), tr, fr, step, g
        s.ns = [p[0] for p in P]

    def built(s, W, H):
        raise NotImplementedError

    def plate(s, o, t, d, W, H):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o, L, r = s.built(W, H)
        o = o.copy()
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        for i, (ov, cx, cy, zone) in enumerate(L):
            e = ease_out((t - 0.15 - i * s.step) / 0.40, 3)
            if e <= 0:
                continue
            k = (np.clip((r * 1.5 * e - np.hypot(x - cx, y - cy)) / (r * 0.04) + (40 if e >= 1 else 0), 0, 1) * zone)[..., None]
            o = (o * (1 - k) + ov * k).astype(np.uint8)
        o = s.plate(o, t, d, W, H)
        return engine.zoomed(o, 1.0 + 0.025 * min(1.0, t / max(d, 0.1)))
