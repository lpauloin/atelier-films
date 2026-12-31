"""A wall of tiles that flip one by one, in time with the music; behind each one, a face.

face_square(a, box, S, k)   square of S pixels around a face of the photo `a`
wall(F, cols, rows, …)     the tiles, the faces behind them, the ground
FlipWall                    the view
"""

import math

import cv2
import numpy as np

from atelier.core import engine


def face_square(a, b, S, k=2.1):
    """Square of S pixels around the face `b` = (x, y, w, h) (fractions of the photo `a`), with hair, chin and a little room:
    k = side of the square in face heights; the square never leaves the photo."""
    h, w = a.shape[:2]
    c = k * max(b[3] * h, b[2] * w)
    cx, cy = (b[0] + b[2] / 2) * w, (b[1] + b[3] * 0.42) * h
    c = min(c, 2 * min(cx, w - cx), 2 * min(cy, h - cy) * 1.0)
    M = np.float32([[S / c, 0, S / 2 - cx * S / c], [0, S / c, S / 2 - cy * S / c]])
    return cv2.warpAffine(a, M, (S, S), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def wall(F, cols, rows, W, H, tile, face, edge, inner):
    """What a wall of cols x rows tiles needs; -> (side of a tile, the tiles, the faces, each in a two-line frame).

    F = ((photo, number of the face, [k]), …), repeated when there are fewer than tiles. tile(S, parity) = a tile of S
    pixels, two designs alternating like a chessboard; face(photo, i, S, k) = the face (see `face_square`); edge, inner =
    colours (BGR) of the frame drawn on each face.
    """
    S = int(min(W * 0.94 / cols, H * 0.90 / rows))
    T, V = [], []
    for i in range(cols * rows):
        T.append(tile(S, (i % cols + i // cols) % 2))
        f = F[i % len(F)]
        v = face(f[0], f[1], S, f[2] if len(f) > 2 else 2.1).copy()
        e = max(2, S // 40)
        cv2.rectangle(v, (0, 0), (S - 1, S - 1), edge, e)
        cv2.rectangle(v, (e, e), (S - 1 - e, S - 1 - e), inner, max(1, e // 2))
        V.append(v)
    return S, T, V


class FlipWall:
    """The tile wall: the tiles flip over one by one, in time with the music, and behind each one there is a face.

    F = [(photo, number of the face from left to right), …]; step = the beat; every = a tile every `every` beats; g = the
    order in which they flip. A look gives `built(W, H)` -> (side, tiles, faces, ground) (kept in memory by the look)
    and `plate(o, e, W, H)`, its place name, shown at opacity e once every tile has flipped.
    """

    def __init__(s, F, cols=5, rows=3, step=0.6, every=0.5, tr=None, fr=None, g=0):
        s.F, s.cols, s.rows, s.step, s.every, s.tr, s.fr, s.g = tuple(tuple(f) for f in F), cols, rows, step, every, tr, fr, g
        s.ns = [f[0] for f in F]

    def built(s, W, H):
        raise NotImplementedError

    def plate(s, o, t, W, H, n):
        """the place name; n = number of tiles (they have all flipped at 0.35 + n * step * every seconds)"""
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        S, T, V, background = s.built(W, H)
        o = background.copy()
        n = s.cols * s.rows
        order = np.random.default_rng(4 + s.g).permutation(n)
        x0, y0 = (W - S * s.cols) // 2, (H - S * s.rows) // 2
        for j, i in enumerate(order):
            p = min(1.0, max(0.0, (t - 0.35 - j * s.step * s.every) / 0.38))
            face = T[i] if p < 0.5 else V[i]
            k = abs(math.cos(p * math.pi))
            w = max(1, int(S * k))
            xx, yy = x0 + (i % s.cols) * S, y0 + (i // s.cols) * S
            if w < S:
                f2 = cv2.resize(face, (w, S), interpolation=cv2.INTER_AREA)
                f2 = cv2.convertScaleAbs(f2, alpha=0.55 + 0.45 * k)
                o[yy : yy + S, xx + (S - w) // 2 : xx + (S - w) // 2 + w] = f2
            else:
                o[yy : yy + S, xx : xx + S] = face
        o = s.plate(o, t, W, H, n)
        return engine.zoomed(o, 1.0 + 0.02 * min(1.0, t / max(d, 0.1)))
