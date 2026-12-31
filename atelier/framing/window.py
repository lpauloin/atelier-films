"""The window of a photo that a frame shows.

read_size(W, H)                      long side at which a photo is read to fill a W x H frame with room to zoom
visible_window(w, h, W, H, cx, cy, z)  what `photos.view` shows: (x0, y0, x1, y1) in fractions of the photo
aspect(n)                            width / height of photo `n`
fitted(n, W, H, z, anchor)           photo `n` filling W x H, centred on its subject or on `anchor`
"""

import functools

from atelier.core.photos import cadre, photo, vue


def read_size(W, H):
    """Long side, in pixels, at which a photo is read for a W x H frame: one and a half times the frame."""
    return int(max(W, H) * 1.5)


def visible_window(w, h, W, H, cx, cy, z):
    """Visible window (x0, y0, x1, y1 in fractions of the photo) of a filled W x H frame, centred on (cx, cy), zoom z: same computation as photos.view."""
    S = max(W / w, H / h) * z
    tx = min(0, max(W - S * w, W / 2 - S * cx * w))
    ty = min(0, max(H - S * h, H / 2 - S * cy * h))
    return -tx / (S * w), -ty / (S * h), (W - tx) / (S * w), (H - ty) / (S * h)


@functools.lru_cache(600)
def aspect(n):
    """Width / height of photo `n`, measured on a small reading of it."""
    a = photo(n, 640)
    return a.shape[1] / a.shape[0]


def fitted(n, W, H, z=1.0, ancre=None):
    """Photo `n` filling a W x H frame at zoom z, centred on its subject, or on `ancre` = (cx, cy) in fractions of the photo."""
    a = photo(n, read_size(W, H))
    cx, cy, zm = cadre(n, a.shape[1] / a.shape[0])
    if ancre:
        cx, cy = ancre
    return vue(a, W, H, cx, cy, z)
