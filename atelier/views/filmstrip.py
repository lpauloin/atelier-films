"""A strip of film scrolling at an angle in front of a blurred backdrop: for a series of photos of the same moment."""

import cv2
import numpy as np

from atelier.compose import paste
from atelier.core import engine
from atelier.core.photos import framing, photo, view
from atelier.views import prints


def strip(ns, hp, finish=None, film=(22, 20, 18), holes=(236, 238, 238)):
    """The film strip: the photos `ns`, hp pixels high, side by side between two rows of sprocket holes (colours BGR)."""
    T = []
    for n in ns:
        a = photo(n, 1500)
        cx, cy, _ = framing(n, a.shape[1] / a.shape[0])
        a = view(a, int(hp * (1.5 if a.shape[1] > a.shape[0] else 0.72)), hp, cx, cy, 1.0)
        T.append(finish(a) if finish else a)
    m = int(hp * 0.16)
    e = int(hp * 0.035)
    L = sum(a.shape[1] for a in T) + e * (len(T) + 1)
    o = np.full((hp + 2 * m, L, 3), film, np.uint8)
    x = e
    for a in T:
        o[m : m + hp, x : x + a.shape[1]] = a
        x += a.shape[1] + e
    p = int(m * 0.42)
    q = int(p * 0.7)
    for x in range(p, L - p, int(p * 2.1)):
        for y in (int(m * 0.29), hp + m + int(m * 0.29)):
            cv2.rectangle(o, (x, y), (x + q, y + p), holes, -1, cv2.LINE_AA)
    return o


class Filmstrip:
    """A film strip scrolls at an angle in front of the blurred backdrop.

    ns = the photos; background = the photo of the backdrop (the first by default); angle in degrees; height = height of the
    photos on the strip (fraction of the frame). The look: `finish(a)`, `caption(o, t, d)`, `strip_of(ns, hp)`.
    """

    def __init__(s, ns, background=None, angle=-4.0, height=0.60, place=None):
        s.ns, s.background, s.ang, s.hh, s.place, s.said, s.top = tuple(ns), background or ns[0], angle, height, place, None, False

    def finish(s, a):
        return a

    def caption(s, o, t, d):
        return o

    def strip_of(s, ns, hp):
        return strip(ns, hp, s.finish)

    def backdrop(s, n, W, H, k=0.62, blur=6):
        return prints.backdrop(n, W, H, k, blur)

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        u = min(1.0, t / max(d, 0.1))
        b = s.strip_of(s.ns, int(H * s.hh))
        h, w = b.shape[:2]
        o = engine.zoomed(s.backdrop(s.background, W, H, 0.55, 7), 1.03 + 0.05 * u)
        x = W * 0.30 - (w - W * 0.40) * engine._ease_in_out(u)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), s.ang, 1.0)
        M = M @ np.float32([[1, 0, x], [0, 1, (H - h) / 2], [0, 0, 1]])
        return s.caption(paste.paste_print(o, b, M, (0, H * 0.022), H * 0.018, 0.55), t, d)
