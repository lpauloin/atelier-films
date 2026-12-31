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

    ns = one entry per tile, as the look's `tile(n, tw, th)` understands it; cols, rows = the grid; pas = seconds of a
    beat; coul = colour between the tiles (`colour` of the look when none is given); part = share of a tile that a
    face fills; ordre = the order in which the tiles appear. The look writes `tile` and `title(o, u) -> o` (u = progress
    of the title, which pops like a tile).
    """

    colour = None

    def __init__(s, ns, cols, rows, pas=0.25, coul=None, titre=None, part=0.34, ordre=None):
        s.ns, s.c, s.r, s.pas, s.coul, s.titre, s.part = ns, cols, rows, pas, s.colour if coul is None else coul, titre, part
        s.ordre = ordre or list(range(len(ns)))

    def tile(s, n, tw, th):
        raise NotImplementedError

    def title(s, o, u):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.coul
        g = max(4, int(H * 0.008))
        tw, th = (W - g * (s.c + 1)) // s.c, (H - g * (s.r + 1)) // s.r
        for rang, i in enumerate(s.ordre):
            u = (t - 0.05 - s.pas * rang) / 0.22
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
        if s.titre:
            u = (t - 0.05 - s.pas * len(s.ordre) - 0.1) / 0.3
            if u > 0:
                o = s.title(o, u)
        return o
