"""Split screen: two to four photos, each framed on its subject, slide into the panels of a grid."""

import numpy as np

from atelier.core.engine import ease_out
from atelier.core.photos import framing, paste, photo, view
from atelier.views import prints

# the grids: a list of panels (x, y, width, height) as fractions of the frame
GRIDS = {
    "2": [(0, 0, 0.5, 1), (0.5, 0, 0.5, 1)],
    "3c": [(0, 0, 1 / 3, 1), (1 / 3, 0, 1 / 3, 1), (2 / 3, 0, 1 / 3, 1)],
    "3g": [(0, 0, 0.62, 1), (0.62, 0, 0.38, 0.5), (0.62, 0.5, 0.38, 0.5)],
    "3d": [(0, 0, 0.38, 0.5), (0, 0.5, 0.38, 0.5), (0.38, 0, 0.62, 1)],
    "3v": [(0, 0, 0.36, 1), (0.36, 0, 0.64, 0.5), (0.36, 0.5, 0.64, 0.5)],
    "4": [(0, 0, 0.5, 0.5), (0.5, 0, 0.5, 0.5), (0, 0.5, 0.5, 0.5), (0.5, 0.5, 0.5, 0.5)],
    "4c": [(0, 0, 0.25, 1), (0.25, 0, 0.25, 1), (0.5, 0, 0.25, 1), (0.75, 0, 0.25, 1)],
}
BY_COUNT = {2: "2", 3: "3g", 4: "4"}  # the grid taken when none is named


class SplitScreen:
    """Split screen: 2 to 4 photos arrive one after the other, each framed on its subject, over the blurred last photo.

    ns = the photos; grille = key of GRIDS; step, every, fond are kept for the montages that give them (the panels are
    all in place within half a second). The look: `finish(a)`, `caption(o, t, d)`.
    """

    def __init__(s, ns, grid=None, step=0.56, every=2, background=(244, 246, 246), place=None):
        s.ns, s.g, s.step, s.every, s.background, s.place, s.said, s.top = (
            list(ns),
            GRIDS[grid or BY_COUNT[len(ns)]],
            step,
            every,
            background,
            place,
            None,
            False,
        )

    def finish(s, a):
        return a

    def caption(s, o, t, d):
        return o

    def backdrop(s, n, W, H, k=0.62, blur=6):
        return prints.backdrop(n, W, H, k, blur)

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = s.backdrop(s.ns[-1], W, H, 0.55, 7).copy()  # before the photos arrive: the blurred backdrop, never an empty screen
        g = max(2, int(H * 0.010))
        u = min(1.0, t / max(d, 0.1))
        for i, (n, (x, y, w, h)) in enumerate(zip(s.ns, s.g)):
            e = ease_out((t - i * 0.10) / 0.38, 3)  # all the panels are in place within half a second: no half-empty screen
            if e <= 0:
                continue
            pw, ph = int(w * W) - g, int(h * H) - g
            a = photo(n, 1500)
            cx, cy, _ = framing(n, a.shape[1] / a.shape[0])
            im = s.finish(view(a, pw, ph, cx, cy, 1.0 + 0.06 * u))
            sx = (x + w / 2 > 0.5) - (x + w / 2 < 0.5)
            sy = 0 if abs(h - 1) < 0.01 else ((y + h / 2 > 0.5) - (y + h / 2 < 0.5))
            sx = 0 if sy and w < 0.6 and i % 2 else sx
            paste(o, im, np.full((ph, pw), 255, np.uint8), int(x * W) + g // 2 + int(sx * (1 - e) * W * w), int(y * H) + g // 2 + int(sy * (1 - e) * H * h))
        return s.caption(o, t, d)
