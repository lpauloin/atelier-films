"""Views made of one photo: the camera moves over it, and the cut-out subject stands out from the background.

    Photo(n, cadre, sens, force, prof, ancre)   a photo in layers: gentle push, drift, the subject ahead of the background
    Slide(n, sens, force, cy, cx)               the 16:9 window travels over the whole photo, or pushes in / pulls out
    Dolly(n, cadre, sens, force, horizon)       camera on a rail: the far almost still, the ground sliding in perspective
    Pano(n, sens, x0, x1, z)                    a real panorama travelled across its width

A view has `base(W, H)` (prepare its files once, through `layers.prepare`; called before rendering, in parallel) and
`image(t, d, W, H, dessous=None)` (its frame t seconds into a shot of d seconds; `dessous(frame, None)` draws
between the background and the subject). `sens` is the direction: "avant" forward, "arriere" backward, "gauche",
"droite", "haut", "bas".

Former French names, still valid: Glisse (Slide), Travelling (Dolly), _couches (_layers).
"""

import functools
import math
import os

import cv2
import numpy as np
from PIL import Image

from atelier.core import layers, settings
from atelier.core.blends import overlay
from atelier.core.tweens import ease_in_out, ease_out


class Photo:
    """A photo in layers; image(t, d, W, H) = what the camera sees t seconds after the shot starts, d = duration of the shot.

    n: name of the photo; cadre: crop (x, y, width) as fractions, default = around the subject; sens: direction of the move
    ("avant" forward, "arriere" backward, "gauche", "droite", "haut", "bas"); force: strength of the move; prof: how much
    the subject stands out from the background; ancre: point (x, y) the move holds still, default = the feet of the subject;
    other keywords (lum, chaud, plat...) go to `layers.prepare`.
    """

    def __init__(s, n, cadre=None, sens="avant", force=1.0, prof=1.0, ancre=None, **g):
        s.n, s.cadre, s.sens, s.force, s.prof, s.ancre, s.g = n, cadre, sens, force, prof, ancre, g

    def base(s, W, H):
        return layers.prepare(s.n, s.cadre, W / H, L=int(math.ceil(W * 1.16 / 64) * 64), **s.g)

    def image(s, t, d, W, H, dessous=None):
        a, f, m, (ax, ay) = _layers(s.base(W, H))
        h, w = a.shape[:2]
        if s.ancre:
            ax, ay = s.ancre
        k = s.force
        u = t / max(d, 0.1)
        push = 0.030 * k * ease_out(t / 0.7, 3)  # a small push as the shot starts, then a drift
        z = 1.035 + push + 0.045 * k * u if s.sens != "arriere" else 1.035 + 0.085 * k * (1 - u) + 0.03 * k * (1 - ease_out(t / 0.7, 3))
        px = {"gauche": -1, "droite": 1}.get(s.sens, 0) * (u - 0.5) * 0.050 * k
        py = {"haut": -1, "bas": 1}.get(s.sens, 0) * (u - 0.5) * 0.060 * k
        if px or py:
            z = 1.075 + 0.015 * u
        e = W / w

        def M(z, px, py):
            S = z * e
            X, Y = ax * W, ay * H
            tx, ty = X - S * ax * w + px * W, Y - S * ay * h + py * H
            return np.float32([[S, 0, min(0, max(W - S * w, tx))], [0, S, min(0, max(H - S * h, ty))]])

        fl = cv2.INTER_AREA if e * z < 0.6 else cv2.INTER_LINEAR
        op = dict(flags=fl, borderMode=cv2.BORDER_REPLICATE)
        if f is None:
            o = cv2.warpAffine(a, M(z, px, py), (W, H), **op)
            return dessous(o, None) if dessous else o
        p = s.prof
        o = cv2.warpAffine(f, M(1.02 + (z - 1.035) * 0.45, px * 0.5, py * 0.5), (W, H), **op)
        if dessous:
            o = dessous(o, None)
        A = M(1.02 + (z - 1.035) * 0.45 + p * (0.012 + 0.016 * u + 0.010 * ease_out(t / 0.7, 3)), px * (0.5 + 0.45 * p), py * (0.5 + 0.3 * p))
        fg = cv2.warpAffine(a, A, (W, H), **op)
        al = cv2.warpAffine(m, A, (W, H), flags=fl)
        return overlay(o, fg, al)


@functools.lru_cache(14)
def _layers(b):
    """The layers of prefix b (whole image, background, mask) and the anchor of the subject: horizontal middle, feet."""
    a, f, m = layers.read(b)
    an = (0.5, 0.5)
    if m is not None:
        ys, xs = np.where(cv2.resize(m, (200, 200), interpolation=cv2.INTER_AREA) > 110)
        if len(ys):
            an = (float(np.median(xs)) / 200, 1.0 if ys.max() > 193 else float(ys.max()) / 200)  # feet on the ground
    return a, f, m, an


_couches = _layers


class Slide(Photo):
    """Camera move across a whole photo: the 16:9 window travels ("droite" right, "gauche" left, "haut" up, "bas" down) or moves in / out
    ("avant" / "arriere"). cy: vertical position of the window from 0 (top) to 1 (bottom); cx: horizontal position from 0 (left) to 1 (right)."""

    nom_cle = "Glisse"

    def __init__(s, n, sens="droite", force=1.0, cy=0.5, cx=0.5, **g):
        s.n, s.sens, s.force, s.cy, s.cx, s.g = n, sens, force, cy, cx, g

    def base(s, W, H):
        w, h = _photo_size(s.n)
        return layers.prepare(s.n, None, w / h, L=int(math.ceil(min(w * 1.25, W * 1.22) / 64) * 64), plat=True, **s.g)

    def fenetres(s, ar, R):
        """The first and the last window (x, y, width, as fractions of the photo) for a photo of ratio ar in a frame of ratio R."""
        lm = min(1.0, R / ar)  # largest width of a window of ratio R inside the photo
        hf = lambda l: l * ar / R
        k = s.force
        if s.sens in ("droite", "gauche"):
            l = lm * (1 - 0.20 * k) if lm > 0.999 else lm * (1 - 0.08 * k)
            d = 1 - l
            y = (1 - hf(l)) * s.cy
            A, B = (0.0, y, l), (d, y, l)
            return (A, B) if s.sens == "droite" else (B, A)
        if s.sens in ("haut", "bas"):
            l = lm * (1 - 0.03 * k) if hf(lm) < 0.93 else lm * (1 - 0.12 * k)
            x = (1 - l) * s.cx
            A, B = (x, 1 - hf(l), l), (x, 0.0, l)
            return (A, B) if s.sens == "haut" else (B, A)
        l0, l1 = lm, lm * (1 - 0.21 * k)
        A = ((1 - l0) * s.cx, (1 - hf(l0)) * s.cy, l0)
        B = ((1 - l1) * s.cx, (1 - hf(l1)) * s.cy, l1)
        return (A, B) if s.sens == "avant" else (B, A)

    def image(s, t, d, W, H, dessous=None):
        a = _layers(s.base(W, H))[0]
        h, w = a.shape[:2]
        A, B = s.fenetres(w / h, W / H)
        u = min(1.0, t / max(d, 0.1))
        q = ease_in_out(u) if d > 3.2 else 0.72 * ease_out(u, 2.6) + 0.28 * u  # short shots: a quick push, then a glide
        x, y, l = (A[i] + (B[i] - A[i]) * q for i in range(3))
        S = W / (l * w)
        M = np.float32([[S, 0, -x * w * S], [0, S, -y * h * S]])
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return dessous(o, None) if dessous else o


Glisse = Slide


def _photo_size(n):
    """(width, height) of a photo once upright (EXIF orientation applied)."""
    im = Image.open(n if os.path.isabs(str(n)) else f"{settings.D}/originaux/{n}")
    w, h = im.size
    o = (im.getexif() or {}).get(274, 1)
    return (h, w) if o in (5, 6, 7, 8) else (w, h)


class Dolly(Photo):
    """Camera on a rail in front of a real photo: distant background almost still, ground sliding in perspective, the animal locked to the ground under its paws.
    sens "gauche" / "droite" (rail) or "avant" (dolly forward); horizon as a fraction of the height; force 1 = about 6 % of the width"""

    nom_cle = "Travelling"

    def __init__(s, n, cadre=None, sens="droite", force=1.0, horizon=None, **g):
        super().__init__(n, cadre, sens, force, **g)
        s.h = horizon

    def image(s, t, d, W, H, dessous=None):
        b = s.base(W, H)
        a, f, m, _ = _layers(b)
        if f is None:
            return super().image(t, d, W, H, dessous)
        h, w = a.shape[:2]
        x0, y0, x1, y1 = _subject_box(b)
        foot = min(y1, 1.0)
        grounded = y1 < 0.985
        hz = s.h if s.h is not None else max(0.12, y0 + (foot - y0) * 0.45)
        u = min(1.0, t / max(d, 0.1))
        q = u + 0.10 * math.sin(math.pi * u) * (1 - u)
        lat = {"droite": 1, "gauche": -1}.get(s.sens, 0) * (0.5 - q) * 0.050 * s.force
        av = 0.070 * s.force * q if s.sens == "avant" else 0.012 * q
        Y = np.linspace(0, 1, 91, dtype=np.float32)[:, None]
        X = np.linspace(0, 1, 161, dtype=np.float32)[None]
        Z0 = 1.055
        p = np.clip((Y - hz) / max(0.05, foot - hz), 0, 1.9) if grounded else np.full_like(Y, 0.0)
        p = 0.22 + 0.78 * p  # apparent speed: .22 far away, 1 under the paws
        cx = (x0 + x1) / 2
        z = Z0 + av * p
        mx = cx + (X - cx - lat * p) / z + (0.5 - cx) * (1 - 1 / Z0)
        my = foot + (Y - foot) / (Z0 + av * (0.22 + 0.5 * (p - 0.22))) + (0.5 - foot) * (1 - 1 / Z0)
        dec = (cx + (0.5 - cx) * (1 - 1 / Z0), foot + (0.5 - foot) * (1 - 1 / Z0))
        mx, my = np.broadcast_to(mx, (91, 161)), np.broadcast_to(my, (91, 161))
        M = [cv2.resize((k * n).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) for k, n in ((mx, w - 1), (my, h - 1))]
        o = cv2.remap(f, M[0], M[1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if dessous:
            o = dessous(o, None)
        zs = (Z0 + av) * W / w
        A = np.float32([[zs, 0, (cx + lat) * W - zs * dec[0] * w], [0, zs, foot * H - zs * dec[1] * h]])
        return overlay(
            o, cv2.warpAffine(a, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.warpAffine(m, A, (W, H), flags=cv2.INTER_LINEAR)
        )


Travelling = Dolly


@functools.lru_cache(60)
def _subject_box(b):
    """Box (x0, y0, x1, y1 as fractions) of the subject in the layers of prefix b."""
    m = _layers(b)[2]
    s = cv2.resize(m, (320, 180), interpolation=cv2.INTER_AREA) > 110
    y, x = np.where(s)
    return (x.min() / 320, y.min() / 180, (x.max() + 1) / 320, (y.max() + 1) / 180) if len(y) else (0.3, 0.3, 0.7, 0.8)


class Pano(Photo):
    """A true panorama: the camera travels across its whole width (x0 -> x1 as fractions of the possible travel)."""

    def __init__(s, n, sens="droite", x0=0.0, x1=1.0, z=1.04):
        s.n, s.sens, s.x0, s.x1, s.z = n, sens, x0, x1, z

    def base(s, W, H):
        b = f"{layers.C}/pano_{os.path.basename(str(s.n)).rsplit('.', 1)[0]}_{H}_{s.z}_3.jpg"
        if not os.path.exists(b):
            a = layers.grade(layers.load(s.n))
            os.makedirs(layers.C, exist_ok=True)
            hh = int(round(H * s.z))
            k = hh / a.shape[0]
            a = cv2.resize(a, (int(a.shape[1] * k), hh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LANCZOS4)
            a = cv2.addWeighted(a, 1.2, cv2.GaussianBlur(a, (0, 0), 1.2 * max(1, k)), -0.2, 0)
            cv2.imwrite(b + ".tmp.jpg", a, [1, 95])
            os.replace(b + ".tmp.jpg", b)
        return b

    def image(s, t, d, W, H, dessous=None):
        a = _pano(s.base(W, H))
        h, w = a.shape[:2]
        q = ease_in_out(min(1.0, t / max(d, 0.1)))
        q = 1 - q if s.sens == "gauche" else q
        x = (s.x0 + (s.x1 - s.x0) * q) * (w - W)
        y = (h - H) / 2
        o = cv2.warpAffine(a, np.float32([[1, 0, -x], [0, 1, -y]]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return dessous(o, None) if dessous else o


@functools.lru_cache(2)
def _pano(b):
    return cv2.imread(b)
