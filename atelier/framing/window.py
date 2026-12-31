"""The window of a photo that a frame shows.

read_size(W, H)                      long side at which a photo is read to fill a W x H frame with room to zoom
visible_window(w, h, W, H, cx, cy, z)  what `photos.view` shows: (x0, y0, x1, y1) in fractions of the photo
aspect(n)                            width / height of photo `n`
fitted(n, W, H, z, anchor)           photo `n` filling W x H, centred on its subject or on `anchor`
fitted_window(n, W, H, z, anchor)    the window of photo `n` that `fitted` shows, in fractions of the photo
file_aspect(n)                       width / height of the original file of photo `n`, turned as its EXIF says
upright(n)                           True when photo `n` is taller than wide, according to the index
"""

import functools

from atelier.core.photos import IDX, framing, photo, view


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


def fitted(n, W, H, z=1.0, anchor=None):
    """Photo `n` filling a W x H frame at zoom z, centred on its subject, or on `anchor` = (cx, cy) in fractions of the photo."""
    a = photo(n, read_size(W, H))
    cx, cy, zm = framing(n, a.shape[1] / a.shape[0])
    if anchor:
        cx, cy = anchor
    return view(a, W, H, cx, cy, z)


def upright(n):
    """True when photo `n` stands upright (5 % taller than wide), read from the index without opening the file.

    H, W = true size of the file; h, w = its thumbnail, sometimes lying on its side: used only when the true size is unknown.
    """
    r = IDX.get(n, {})
    return (r["H"] > r["W"] * 1.05) if "H" in r else (r.get("h", 0) > r.get("w", 1) * 1.05 if "h" in r else False)


def fitted_window(n, W, H, z=1.0, anchor=None):
    """The window (x0, y0, x1, y1), in fractions of the photo, that `fitted(n, W, H, z, anchor)` shows."""
    a = photo(n, 400)
    h, w = a.shape[:2]
    cx, cy, zm = framing(n, w / h)
    if anchor:
        cx, cy = anchor
    S = max(W / w, H / h) * z
    lw, lh = W / S / w, H / S / h
    x0 = min(max(cx - lw / 2, 0), 1 - lw)
    y0 = min(max(cy - lh / 2, 0), 1 - lh)
    return x0, y0, x0 + lw, y0 + lh


@functools.lru_cache(400)
def file_aspect(n):
    """Width / height of the original file of photo `n` (originals/), turned as its EXIF orientation says."""
    from PIL import Image, ImageOps

    from atelier.core import photos

    im = ImageOps.exif_transpose(Image.open(f"{photos.D}/originals/{photos.FILES[n]}"))
    return im.width / im.height
