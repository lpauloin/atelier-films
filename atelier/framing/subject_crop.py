"""A photo cropped on its subject, with the window handed to a face check."""

from atelier.core.photos import framing, view
from atelier.framing import window


def subject_crop(a, n, W, H, z=1.0, anchor=None, check=None):
    """The photo `a` (name `n`) filling W x H, centred on its subject (`photos.framing`) or on anchor = (cx, cy), at zoom z.

    check(window) is called with the visible window (x0, y0, x1, y1, fractions of the photo) before the crop: the place of
    a face guard.
    """
    h, w = a.shape[:2]
    cx, cy, _ = framing(n, w / h)
    if anchor:
        cx, cy = anchor
    if check:
        check(window.visible_window(w, h, W, H, cx, cy, z))
    return view(a, W, H, cx, cy, z)
