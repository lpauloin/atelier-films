"""A page of whole photos, each in a border, laid on a ground with an ornamented margin and a plate astride the bottom edge.

The photos are never cropped (a face cannot be cut): the layout is computed from their proportions. One photo leaves
a margin on one side, which receives an ornament; two or three stand side by side. They are laid one after the other,
each settling from slightly larger.

    FramedPage      the view; a look gives the ground, the border around a photo, the ornament of the margin and the plate
    built(…)        what a page needs (ground, blocks, finished page), kept in memory for the six latest pages
"""

import functools

import cv2
import numpy as np

from atelier.core import engine
from atelier.core.engine import ease_out
from atelier.framing import window
from atelier.text import plates


class FramedPage:
    """One to three whole photos laid on a page, each in a border; the place name on a plate astride the bottom edge; an ornamented margin when there is only one photo.

    ns = a photo or a list; border = the border; orn = the ornament of the margin; side = its side ("r" right, "l" left);
    g = variant of the ground and of the ornaments. A look gives:
    border_width[border] (fraction of the height; `border_default` otherwise), aspect(n), ground(W, H),
    block(n, w, h, H) (the photo w x h in its border), margin(w, h) -> (image, mask), margin_shadow (strength of the
    shadow under the ornament of the margin) and name_plate(H) -> (image, mask).
    """

    border_width = {}
    border_default = 0.024

    def __init__(s, ns, tr=None, fr=None, border="iznik", orn="bouquet", side="r", g=0):
        s.ns = [ns] if isinstance(ns, str) else list(ns)
        s.n = s.ns[0]
        s.tr, s.fr, s.border, s.orn, s.side, s.g = tr, fr, border, orn, side, g

    def aspect(s, n):
        return window.file_aspect(n)

    def ground(s, W, H):
        raise NotImplementedError

    def block(s, n, w, h, H):
        raise NotImplementedError

    def margin(s, w, h):
        raise NotImplementedError

    margin_shadow = 0.30

    def name_plate(s, H):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def _layout(s, W, H):
        """-> ([(x, y, w, h) of each photo], (x, y, w, h) of the margin or None, (x, y) of the middle of the bottom edge)"""
        R = [s.aspect(n) for n in s.ns]
        b = s.border_width.get(s.border, s.border_default) * H
        bottom = 0.11 * H if (s.tr or s.fr) else 0.0
        L = []
        if len(s.ns) == 1:
            col = 0.17 * W if R[0] > 1 else 0.22 * W
            zone = W - col - 0.085 * W
            h = min(0.87 * H - 2 * b - bottom * 0.35, (zone - 2 * b) / R[0])
            w = h * R[0]
            xc = (0.055 * W + zone / 2) if s.side == "r" else (W - 0.055 * W - zone / 2)
            yc = (H - bottom * 0.35) / 2
            L.append((int(xc - w / 2 - b), int(yc - h / 2 - b), int(w), int(h)))
            cw = int(min(col, 0.17 * W))
            ch = int(0.80 * H)
            cx = (xc + w / 2 + b + (W - 0.035 * W - (xc + w / 2 + b)) / 2) if s.side == "r" else ((xc - w / 2 - b + 0.035 * W) / 2)
            return L, (int(cx - cw / 2), int((H - ch) / 2), cw, ch), (xc, yc + h / 2 + b)
        gap = 0.028 * W
        h = min(0.80 * H - 2 * b - bottom * 0.5, (0.90 * W - gap * (len(R) - 1) - 2 * b * len(R)) / sum(R))
        tot = sum(h * r + 2 * b for r in R) + gap * (len(R) - 1)
        x = (W - tot) / 2
        yc = (H - bottom * 0.5) / 2
        for i, r in enumerate(R):
            dy = (0.018 * H * (1 if i % 2 else -1)) if len(R) == 2 else 0
            L.append((int(x), int(yc - h / 2 - b + dy), int(h * r), int(h)))
            x += h * r + 2 * b + gap
        return L, None, (W / 2, yc + h / 2 + b + 0.012 * H)

    def _prep(s, W, H):
        return built(tuple(s.ns), s.tr, s.fr, s.border, s.orn, s.side, s.g, W, H, s)

    def image(s, t, d, W, H, under=None):
        empty, blocks, finished = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        if t > 0.45 + 0.12 * len(blocks):
            o = finished
        else:
            o = empty.copy()
            for i, (bl, x, y) in enumerate(blocks):
                e = ease_out((t - i * 0.12) / 0.36, 3)
                if e <= 0:
                    continue
                k = 1 + 0.07 * (1 - e)
                b2 = cv2.resize(bl, None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) if e < 1 else bl
                o = plates.lay(
                    o, b2, np.full(b2.shape[:2], 255, np.uint8), x - (b2.shape[1] - bl.shape[1]) // 2, y - (b2.shape[0] - bl.shape[0]) // 2, min(1.0, e * 1.5)
                )
            o = s._plate(o, W, H)
        return engine.zoomed(o, 1.0 + 0.030 * u)

    def _plate(s, o, W, H):
        """lays the name plate astride the bottom edge of the photos"""
        if s.tr or s.fr:
            img, al = s.name_plate(H)
            _, _, (px, py) = s._layout(W, H)
            o = plates.lay(o, img, al, px - img.shape[1] / 2, min(py - img.shape[0] * 0.50, H * 0.975 - img.shape[0]))
        return o


@functools.lru_cache(6)
def built(ns, tr, fr, border, orn, side, g, W, H, s):
    """What the page `s` shows at W x H: (the ground with its margin, [(block, x, y)], the finished page). The first seven arguments are its settings: a page that changes is built again."""
    L, col, _ = s._layout(W, H)
    empty = s.ground(W, H)
    if col:
        ci, cm = s.margin(col[2], col[3])
        empty = plates.lay(empty, ci, cm, col[0] + (col[2] - ci.shape[1]) // 2, col[1] + (col[3] - ci.shape[0]) // 2, 1.0, s.margin_shadow)
    blocks = [(s.block(n, w, h, H), x, y) for n, (x, y, w, h) in zip(ns, L)]
    finished = empty.copy()
    for bl, x, y in blocks:
        finished = plates.lay(finished, bl, np.full(bl.shape[:2], 255, np.uint8), x, y)
    return empty, blocks, s._plate(finished, W, H)
