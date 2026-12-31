"""A wall of faces: a grid of tiles, each cropped on a face, popping up one per beat."""

import cv2
import numpy as np

from atelier.compose import easing


def face_crop(a, faces, tw, th, part, box=None):
    """The image `a` cropped around a face and resized to the tile tw x th.

    faces    boxes (x, y, width, height) as fractions of the image; the largest is taken; none: the upper middle of the image
    part     share of the height of the tile that the face fills
    box      (cx, cy, face height[, part]) in pixels: one particular face of a group photo, instead of the largest
    """
    h, w = a.shape[:2]
    v = max(faces, key=lambda b: b[2] * b[3]) if faces else None
    if box:
        fx, fy, fh = box[:3]
        part = box[3] if len(box) > 3 else part
    elif v:
        fx, fy, fh = (v[0] + v[2] / 2) * w, (v[1] + v[3] / 2) * h, v[3] * h
    else:
        fx, fy, fh = w / 2, h * 0.4, h * 0.3
    ch = min(h, fh / part, w * th / tw)
    cw = ch * tw / th
    x0 = int(min(max(0, fx - cw / 2), w - cw))
    y0 = int(min(max(0, fy - ch * (0.54 if box else 0.47)), h - ch))
    return cv2.resize(a[y0 : y0 + int(ch), x0 : x0 + int(cw)], (tw, th), interpolation=cv2.INTER_AREA)


class FaceWall:
    """Wall of faces: each tile pops up on a beat; an optional title in the centre once the wall is complete.

    ns = one entry per tile, as the look's `tile(n, tw, th)` understands it; cols, rows = the grid; step = seconds of a
    beat; colour = colour between the tiles (`colour` of the look when none is given); part = share of a tile that a
    face fills; order = the order in which the tiles appear. The look writes `tile` and `draw_title(o, u) -> o` (u = progress
    of the title, which pops like a tile).
    """

    colour = None

    def __init__(s, ns, cols, rows, step=0.25, colour=None, title=None, part=0.34, order=None):
        s.ns, s.c, s.r, s.step, s.colour, s.title, s.part = ns, cols, rows, step, s.colour if colour is None else colour, title, part
        s.order = order or list(range(len(ns)))

    def tile(s, n, tw, th):
        raise NotImplementedError

    def draw_title(s, o, u):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.colour
        g = max(4, int(H * 0.008))
        tw, th = (W - g * (s.c + 1)) // s.c, (H - g * (s.r + 1)) // s.r
        for rank, i in enumerate(s.order):
            u = (t - 0.05 - s.step * rank) / 0.22
            if u <= 0 or i >= len(s.ns):
                continue
            a = s.tile(s.ns[i], tw, th)
            x0 = g + (i % s.c) * (tw + g)
            y0 = g + (i // s.c) * (th + g)
            k = min(1.0, easing.pop(u))
            if k < 0.995:
                w2, h2 = max(2, int(tw * k)), max(2, int(th * k))
                a = cv2.resize(a, (w2, h2))
                x0 += (tw - w2) // 2
                y0 += (th - h2) // 2
            o[y0 : y0 + a.shape[0], x0 : x0 + a.shape[1]] = a
        if s.title:
            u = (t - 0.05 - s.step * len(s.order) - 0.1) / 0.3
            if u > 0:
                o = s.draw_title(o, u)
        return o
