"""A title engraved in the rock of a photo: a plate is smoothed in the stone and the words are carved into it from left to right.

    FixedLightTitle     the light does not move; the plate is made of the photo's own stone, lightened
    RakingLightTitle    the raking light turns during the shot, the shadows of the letters slide; a painted frieze of
                        triangles runs along the top and the bottom of the plate

Both hold mot (the word), n (the photo), fr (a second line, smaller), ancre, taille, y. A look gives its fonts, its
stone, its paint, and `finish(o)`, its grade.
"""

import math

import cv2
import numpy as np

from atelier.core import engine
from atelier.core.engine import write_text, text_width, smooth
from atelier.framing import window
from atelier.text import glyphs
from atelier.textures import engraving, noise


def fitted_size(word, font, T, inter, W, H, room):
    """The size T (fraction of the height) reduced by steps of 5 % until `word` fits in `room` (fraction of the width)."""
    while text_width(word, font, T, inter) * H > W * room:
        T *= 0.95
    return T


def plate_box(c, mx, my, edge, W, H):
    """The rectangle around what the mask `c` holds, with margins mx and my, kept `edge` pixels inside the frame; -> (x0, x1, y0, y1)."""
    ys, xs = np.where(c > 0.3)
    return max(edge, xs.min() - mx), min(W - edge, xs.max() + mx), max(edge, ys.min() - my), min(H - edge, ys.max() + my)


def soft_plate(box, W, H, blur):
    """Float mask of the plate `box` = (x0, x1, y0, y1), its edge softened."""
    x0, x1, y0, y1 = box
    pl = np.zeros((H, W), np.float32)
    cv2.rectangle(pl, (int(x0), int(y0)), (int(x1), int(y1)), 1.0, -1)
    return cv2.GaussianBlur(pl, (0, 0), blur)


def left_to_right(W, u, start, span):
    """How far each column is carved at progress u: a front that crosses the frame from the left, from `start`, in `span`."""
    x = np.arange(W, dtype=np.float32)[None, :] / W
    return np.clip((smooth((u - start) / span) * 1.25 - 0.12 - x) / 0.10, 0, 1)


class _Title:
    def fit(s, n, W, H, z=1.0, ancre=None):
        """the photo filling the frame"""
        return window.fitted(n, W, H, z, ancre)

    def finish(s, o):
        return o

    def base(s, W, H):
        return None


class FixedLightTitle(_Title):
    """Engraved title: a plate is smoothed in the rock (as for an inscription), the word is carved into it from left to right, then its second line, smaller."""

    fonts = ("lum", "ital")
    stone = (158, 190, 212)  # BGR, light tuff: the plate is always made of stone, even in front of the sky

    def __init__(s, mot, n, fr="", ancre=None, taille=0.21, y=0.50):
        s.mot, s.n, s.fr, s.ancre, s.taille, s.y = mot, n, fr, ancre, taille, y
        s._c = {}

    def _prep(s, W, H):
        if (W, H) not in s._c:
            T = fitted_size(s.mot, s.fonts[0], s.taille, 0.06, W, H, 0.78)
            noir = np.zeros((H, W, 3), np.uint8)
            c1 = write_text(noir.copy(), s.mot, 0.5, s.y, T, s.fonts[0], inter=0.06)[..., 0].astype(np.float32) / 255
            c2 = write_text(noir.copy(), s.fr, 0.5, s.y + T * 0.66, T * 0.46, s.fonts[1])[..., 0].astype(np.float32) / 255 if s.fr else c1 * 0
            mg = int(H * 0.055)
            x0, x1, y0, y1 = plate_box(c1 + c2, mg * 2, mg, 4, W, H)
            pl = soft_plate((x0, x1, y0, y1), W, H, H / 400)
            base = s.fit(s.n, W, H, 1.0, s.ancre).astype(np.float32)
            doux = cv2.GaussianBlur(base, (0, 0), H / 55)
            moy = doux[int(y0) : int(y1), int(x0) : int(x1)].mean((0, 1))
            tuf_ = np.array(s.stone, np.float32)
            g = np.random.default_rng(5)
            grain = (
                cv2.resize(g.random((H // 2, W // 2), dtype=np.float32), (W, H))
                - 0.5
                + (cv2.resize(g.random((H // 24, W // 24), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC) - 0.5) * 1.5
            )
            pierre = (tuf_ * 0.72 + doux * 0.14 + moy * 0.14) * (1 + grain[..., None] * 0.09) + (base - cv2.GaussianBlur(base, (0, 0), H / 300)) * 0.25
            base = base * (1 - pl[..., None]) + pierre * pl[..., None]
            d = max(2, int(H * 0.006))
            bo = np.clip(pl - cv2.warpAffine(pl, np.float32([[1, 0, d], [0, 1, d]]), (W, H)), 0, 1)[..., None]
            bl = np.clip(pl - cv2.warpAffine(pl, np.float32([[1, 0, -d], [0, 1, -d]]), (W, H)), 0, 1)[..., None]
            base = np.clip(base * (1 - 0.55 * bo) + (255 - base) * 0.25 * bl, 0, 255).astype(np.uint8)
            s._c = {(W, H): (c1, c2, base)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        c1, c2, base = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        f1 = left_to_right(W, u, 0, 0.34)
        f2 = left_to_right(W, u, 0.30, 0.22)
        o = engraving.incise(base, np.maximum(c1 * f1, c2 * f2), H)
        o = (o * (1 - 0.30 * (c2 * f2)[..., None])).astype(np.uint8)  # the small second line is carved darker, to stay readable
        return s.finish(engine.zoomed(o, 1.0 + 0.04 * u))


class RakingLightTitle(_Title):
    """Engraved title: a plate smoothed in the rock of the photo n, the word carved into it, its second line below, a painted frieze.

    The raking light turns during the shot: the shadows of the letters slide from one edge to the other.
    """

    fonts = ("lum", "ital")
    paint = (44, 52, 150)  # BGR, the frieze

    def __init__(s, mot, n, fr="", ancre=None, taille=0.20, y=0.47):
        s.mot, s.n, s.fr, s.ancre, s.taille, s.y = mot, n, fr, ancre, taille, y
        s._c = {}

    def rock(s, H, W, seed, q):
        """the stone of the plate, float BGR (see `textures.stone`)"""
        raise NotImplementedError

    def _prep(s, W, H):
        if (W, H) not in s._c:
            T = fitted_size(s.mot, s.fonts[0], s.taille, 0.06, W, H, 0.74)
            c1 = glyphs.written_mask(W, H, s.mot, 0.5, s.y, T, s.fonts[0], 0.06)
            T2 = max(0.062, T * 0.44)
            c2 = glyphs.written_mask(W, H, s.fr, 0.5, s.y + T * 0.40 + T2 * 0.85, T2, s.fonts[1]) if s.fr else c1 * 0
            mg = int(H * 0.075)
            x0, x1, y0, y1 = plate_box(c1 + c2, int(mg * 1.5), mg, 8, W, H)
            pl = soft_plate((x0, x1, y0, y1), W, H, H / 500)
            base = s.fit(s.n, W, H, 1.0, s.ancre).astype(np.float32)
            doux = cv2.GaussianBlur(base, (0, 0), H / 55)
            moy = doux[int(y0) : int(y1), int(x0) : int(x1)].mean((0, 1))
            pi = s.rock(H, W, 5, H / 720) * 0.93 * 0.80 + (doux * 0.10 + moy * 0.10)
            fr_ = np.zeros((H, W), np.float32)  # frieze: a row of triangles at the top and at the bottom of the plate
            pas = H * 0.030
            nb = int((x1 - x0 - mg) / pas)
            for yy, sens in ((y0 + mg * 0.42, 1), (y1 - mg * 0.42, -1)):
                for i in range(nb):
                    xc = (x0 + x1) / 2 + (i - (nb - 1) / 2) * pas
                    tri = [
                        [(xc - pas * 0.30) * 16, (yy + sens * pas * 0.22) * 16],
                        [(xc + pas * 0.30) * 16, (yy + sens * pas * 0.22) * 16],
                        [xc * 16, (yy - sens * pas * 0.22) * 16],
                    ]
                    cv2.fillPoly(fr_, [np.int32(tri)], 1.0, cv2.LINE_AA, 4)
            fr_ *= np.clip(0.75 + 1.6 * noise.cells(W, H, max(2, H // 240), 21), 0.25, 1.0)  # worn paint
            paint = np.array(s.paint, np.float32)
            pi = pi * (1 - 0.72 * fr_[..., None]) + paint * 0.72 * fr_[..., None]
            s._c = {(W, H): (c1, c2, base, pi, pl)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        c1, c2, base, pi, pl = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        ang = math.radians(-155 + 130 * smooth(u * 1.05))  # the light goes from left to right over the top
        f1 = left_to_right(W, u, 0, 0.26)
        f2 = left_to_right(W, u, 0.20, 0.20)
        P = max(2.0, H * 0.011)
        p = engraving.carve(pi, c1 * f1, ang, P, fond=0.40, omb=0.9, lum=0.42)
        p = engraving.carve(p, c2 * f2, ang, P * 0.6, fond=0.30, omb=0.85, lum=0.40)
        o = engraving.emboss(base, 1 - pl, ang, P * 0.9, omb=0.5, lum=0.0)  # the plate is sunk into the rock: the rock around it casts its shadow on it
        o = o * (1 - pl[..., None]) + p * pl[..., None]
        k = 1 + 0.05 * math.cos(ang + math.pi / 2)
        return s.finish(engine.zoomed(np.clip(o * k, 0, 255).astype(np.uint8), 1.0 + 0.035 * u))
