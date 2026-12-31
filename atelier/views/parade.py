"""Photos in procession between two sliding bands, each swaying in time with the music."""

import math

import cv2
import numpy as np

from atelier.core import engine, photos


class SwayingParade:
    """The photos pass in procession between two patterned bands sliding in opposite directions; each one sways in time with the music.

    ns = the photos; pas = the beat; hauteur = height of the prints (fraction of the frame). A look gives `prints(H)`
    (the framed photos, in order), `ground(W, H)`, `band(L, h)` (a band L x h whose pattern repeats every `period(h)`
    pixels) and `plate(o, t, d, W, H, hk)`, its place name (hk = height of a band).
    """

    def __init__(s, ns, tr=None, fr=None, pas=0.6, hauteur=0.60):
        s.ns, s.tr, s.fr, s.pas, s.hh = tuple(ns), tr, fr, pas, hauteur

    def prints(s, H):
        raise NotImplementedError

    def ground(s, W, H):
        raise NotImplementedError

    def band(s, L, h):
        raise NotImplementedError

    def period(s, h):
        """length after which the pattern of a band h pixels high repeats"""
        return h

    def plate(s, o, t, d, W, H, hk):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, dessous=None):
        T = s.prints(H)
        hk = int(H * 0.135)
        K = s.band(W * 2, hk)
        o = s.ground(W, H)
        u = min(1.0, t / max(d, 0.1))
        per = s.period(hk)
        dx = int((t * H * 0.05) % (per * 4))
        o[:hk] = K[:, dx : dx + W]
        o[H - hk :] = K[::-1, W - dx : 2 * W - dx]
        gap = int(H * 0.09)
        tot = sum(a.shape[1] for a in T) + gap * (len(T) - 1)
        x = W * 0.5 - T[0].shape[1] / 2 - (tot - T[0].shape[1] / 2 - T[-1].shape[1] / 2) * engine._va(u)
        for i, a in enumerate(T):
            h, w = a.shape[:2]
            if -w * 1.2 < x < W + w * 0.2:
                ph = t / s.pas * math.pi + i * 1.3
                ang = 3.2 * math.sin(ph)
                saut = abs(math.sin(ph)) * H * 0.022
                M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
                M[0, 2] += x
                M[1, 2] += (H - h) / 2 - saut
                al = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (W, H), flags=cv2.INTER_LINEAR)
                sh = cv2.GaussianBlur(
                    cv2.warpAffine(np.full((h, w), 255, np.uint8), M + np.float32([[0, 0, H * 0.006], [0, 0, H * 0.014 + saut * 0.5]]), (W, H)),
                    (0, 0),
                    H * 0.012,
                )
                o = (o * (1 - 0.40 * sh[..., None].astype(np.float32) / 255)).astype(np.uint8)
                photos.coller(o, cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR), al, 0, 0)
            x += w + gap
        return s.plate(o, t, d, W, H, hk)
