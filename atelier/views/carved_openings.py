"""Openings carved into a photo of a wall: niches that receive portraits, a round shaft in which a photo turns.

The wall is a real photo (a rock face, a facade); each opening is a mask hollowed into it: shadow cast inside by the
top-left edge, lit ridge at the bottom right, dark back.

    arch(w, h)        mask of a niche: a rectangle under a round arch
    shifted(m, dx, dy)   a mask moved by (dx, dy) pixels
    NicheWall         a wall of niches lit one by one on the beats, a portrait in each
    TurningShaft      a photo turning slowly at the bottom of a round shaft

The look comes through the hooks of `look_hooks.LookHooks` (read, crop, finish, caption, remember).
"""

import math

import cv2
import numpy as np

from atelier.compose.recent import frozen
from atelier.core import engine
from atelier.core.engine import ease_out
from atelier.framing import window
from atelier.views.look_hooks import LookHooks


def arch(w, h):
    """Mask (uint8) of a niche w x h: a rectangle topped by a half circle."""
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (0, w // 2), (w - 1, h - 1), 255, -1)
    cv2.ellipse(m, (w // 2, w // 2), (w // 2, w // 2), 0, 180, 360, 255, -1, cv2.LINE_AA)
    return m


def shifted(m, dx, dy):
    """The mask m moved by (dx, dy) pixels; what comes in from outside is empty."""
    return cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (m.shape[1], m.shape[0]))


class NicheWall(LookHooks):
    """Wall of niches: each niche is carved into the photo of the wall, bordered with worn paint, and receives a portrait cut to its shape. The niches light up one by one, in time with the music.

    paroi = the photo of the wall (z, ancre: its framing; miroir: flipped); niches = [(name, (cx, cy) anchor in the photo,
    zoom)]; rangs = 1 or 2 rows; the first niche lights up on beat `depart`, then one every `tous` beats of `pas` seconds.
    """

    paint = (46, 50, 150)  # around each niche (BGR)
    shape = staticmethod(arch)
    read_niche = 3600  # long side at which a portrait is read

    def __init__(s, paroi, niches, pas=0.6, tous=1, tr=None, fr=None, miroir=False, z=1.0, ancre=None, depart=1, rangs=1):
        s.paroi, s.niches, s.pas, s.tous, s.tr, s.fr, s.miroir, s.z, s.ancre, s.depart, s.rangs = (
            paroi,
            list(niches),
            pas,
            tous,
            tr,
            fr,
            miroir,
            z,
            ancre,
            depart,
            rangs,
        )
        s.ns = [x[0] for x in niches]

    def caption_at(s):
        """where the caption goes: lower and smaller under two rows"""
        return dict(cote="c", y=0.905 if s.rangs == 1 else 0.935, T=0.050 if s.rangs == 1 else 0.040)

    def geom(s, W, H):
        """the niches: [(x, y, width, height)] in pixels"""
        n = len(s.niches)
        if s.rangs == 1:
            w = int(min(W * 0.186, W * 0.90 / n - W * 0.045)) // 2 * 2
            h = int(w * 1.40)
            e = (W - n * w) / (n + 1)
            return [(int(e + i * (w + e)), int(H * 0.445 - h / 2 + (H * 0.012 if i % 2 else -H * 0.012)), w, h) for i in range(n)]
        n1 = (n + 1) // 2
        w = int(W * (0.132 if n > 5 else 0.150)) // 2 * 2
        h = int(w * 1.40)
        G = []
        for r, nb in enumerate((n1, n - n1)):
            e = W * 0.075
            x0 = (W - nb * w - (nb - 1) * e) / 2
            for i in range(nb):
                G.append(
                    (
                        int(x0 + i * (w + e)),
                        int(H * ((0.222 if r == 0 else 0.640) if n > 5 else (0.212 if r == 0 else 0.655)) - h / 2 + (H * 0.008 if (i + r) % 2 else -H * 0.008)),
                        w,
                        h,
                    )
                )
        return G

    def _prep(s, W, H):
        def fab():
            mur = s.crop(s.paroi, W, H, s.z, s.ancre, "Mur")
            if s.miroir:
                mur = mur[:, ::-1]
            mur = mur.astype(np.float32)
            g = mur.mean(2, keepdims=True)
            mur = np.clip((g + (mur - g) * 0.85) * np.array((0.93, 1.0, 1.05), np.float32), 0, 255)
            G = s.geom(W, H)
            rouge = np.array(s.paint, np.float32)
            vide = mur.copy()
            pleins = []
            rng = np.random.default_rng(7)
            usure = cv2.resize(rng.random((H // 6, W // 6), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
            for (x0, y0, w, h), (n, anc, zz) in zip(G, s.niches):
                m = np.zeros((H, W), np.uint8)
                m[y0 : y0 + h, x0 : x0 + w] = s.shape(w, h)
                mf = cv2.GaussianBlur(m, (0, 0), 1.0).astype(np.float32) / 255
                d = max(3, int(w * 0.11))
                port = (
                    np.clip(mf - cv2.GaussianBlur(shifted(mf, d, d * 1.25), (0, 0), d * 0.55), 0, 1) * mf
                )  # shadow cast into the hollow by the top and left edges
                bord = cv2.GaussianBlur(mf, (0, 0), w * 0.09)
                occl = (1 - np.clip((bord - 0.5) * 2, 0, 1)) * mf  # the back gets darker near the edges
                ar_l = np.clip(shifted(mf, -3, -3) - mf, 0, 1)  # lit ridge, at the bottom right, on the wall
                ar_o = np.clip(shifted(mf, 3, 3) - mf, 0, 1)  # ridge in shadow, at the top left
                ar_l, ar_o = cv2.GaussianBlur(ar_l, (0, 0), 1.2), cv2.GaussianBlur(ar_o, (0, 0), 1.2)
                # paint around the niche: two lines and dots, worn, through which the wall shows
                cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                c = cnt[0][:, 0, :].astype(np.float32)
                ctr = np.array([x0 + w / 2, y0 + h * 0.55], np.float32)
                pe = np.zeros((H, W), np.float32)
                ep = max(2, int(w * 0.013))
                for dec in (1.07, 1.16):
                    cv2.polylines(pe, [np.int32(ctr + (c - ctr) * dec)], True, 1.0, ep, cv2.LINE_AA)
                for k in range(0, len(c), max(8, int(w * 0.085))):
                    pt = ctr + (c[k] - ctr) * 1.115
                    cv2.circle(pe, (int(pt[0]), int(pt[1])), max(2, int(w * 0.011)), 1.0, -1, cv2.LINE_AA)
                pe = cv2.GaussianBlur(pe, (0, 0), 0.7) * np.clip(0.35 + usure * 1.1, 0, 1) * 0.80
                vide *= 1 - pe[..., None]
                vide += rouge * pe[..., None] * (0.55 + 0.45 * mur.mean(2, keepdims=True) / 200)
                vide *= 1 - 0.55 * ar_o[..., None]
                vide += (255 - vide) * 0.28 * ar_l[..., None]
                fond = mur * 0.42 * np.array((0.90, 0.97, 1.04), np.float32)  # empty niche: the wall at the back, in shadow
                omb = (1 - 0.62 * port) * (1 - 0.38 * occl)
                vide = vide * (1 - mf[..., None]) + fond * omb[..., None] * mf[..., None]
                p = s.crop(n, w, h, zz, anc, "Mur niche", s.read_niche).astype(np.float32)
                p = s.finish(np.clip(p, 0, 255).astype(np.uint8)).astype(np.float32) * np.array((0.95, 0.99, 1.02), np.float32) * 0.97
                pl = np.zeros((H, W, 3), np.float32)
                pl[y0 : y0 + h, x0 : x0 + w] = p
                pleins.append((pl * (1 - 0.50 * port)[..., None] * (1 - 0.16 * occl)[..., None], mf))
            return np.clip(vide, 0, 255), pleins

        return s.remember(("mur", s.paroi, frozen(s.niches), s.miroir, s.z, frozen(s.ancre), s.rangs, W, H), fab, 4)

    def image(s, t, d, W, H, dessous=None):
        vide, pleins = s._prep(W, H)
        tb = t - 0.25
        o = vide.copy()
        for i, (pl, mf) in enumerate(pleins):
            ti = tb - (s.depart + i * s.tous) * s.pas
            e = ease_out(ti / 0.30, 2)
            if e <= 0:
                continue
            fl = max(0.0, 1 - ti / 0.22) * 0.35
            k = (mf * e)[..., None]
            o = o * (1 - k) + (pl + (255 - pl) * fl) * k
        o = engine.zoomed(np.clip(o, 0, 255).astype(np.uint8), 1.0 + 0.025 * min(1.0, t / max(d, 0.1)))
        return s.caption(o, tb - 0.1, d - t - 0.25, **s.caption_at())


class TurningShaft(LookHooks):
    """A photo slowly turns at the bottom of a shaft: a ROUND, SHARP opening carved in the photo of a wall (same cast shadow as the niches).

    c = centre of what is shown (fractions of the photo), r = its radius (fraction of the height of the photo); it starts
    at `depart` turns and makes `tours` turns over the shot; paroi = the photo of the wall. The look may check the
    faces: `faces()` -> their boxes (x0, y0, x1, y1), `outside(box)` is called for each one that leaves the circle.
    """

    wall_crop = (1.3, (0.6, 0.3))  # zoom and anchor of the wall

    def __init__(s, n, c=(0.5, 0.5), r=0.5, tours=0.30, pas=None, depart=-0.12, paroi=None):
        s.n, s.c, s.r, s.tours, s.depart, s.paroi = n, c, r, tours, depart, paroi

    def faces(s):
        return []

    def outside(s, box):
        pass

    def image(s, t, d, W, H, dessous=None):
        def fab():
            a = s.read(s.n, window.read_size(W, H))
            h, w = a.shape[:2]
            R = H * 0.485
            for x0, y0, x1, y1 in s.faces():
                for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                    if math.hypot(px * w - s.c[0] * w, py * h - s.c[1] * h) > s.r * h:
                        s.outside((x0, y0, x1, y1))
            mur = s.crop(s.paroi, W, H, s.wall_crop[0], s.wall_crop[1], "Ronde").astype(np.float32)
            g = mur.mean(2, keepdims=True)
            mur = (g + (mur - g) * 0.8) * 0.62 * np.array((0.90, 0.98, 1.05), np.float32)
            m = np.zeros((H, W), np.uint8)
            cv2.circle(m, (W // 2, H // 2), int(R), 255, -1, cv2.LINE_AA)
            mf = cv2.GaussianBlur(m, (0, 0), 0.8).astype(np.float32) / 255
            dd = H * 0.035
            port = np.clip(mf - cv2.GaussianBlur(shifted(mf, dd, dd * 1.2), (0, 0), dd * 0.6), 0, 1) * mf
            ar_l = cv2.GaussianBlur(np.clip(shifted(mf, -3, -3) - mf, 0, 1), (0, 0), 1.2)[..., None]
            ar_o = cv2.GaussianBlur(np.clip(shifted(mf, 3, 3) - mf, 0, 1), (0, 0), 1.2)[..., None]
            y, x = np.mgrid[0:H, 0:W].astype(np.float32)
            mur *= np.clip(1.25 - np.hypot(x - W / 2, y - H / 2) / (H * 1.1), 0.45, 1.0)[..., None]
            mur = mur * (1 - 0.5 * ar_o) + (255 - mur) * 0.22 * ar_l
            return a, R / (s.r * h), mur, mf[..., None], (1 - 0.55 * port)[..., None]

        a, S, mur, mf, omb = s.remember(("ronde", s.n, frozen(s.c), s.r, s.paroi, W, H), fab, 3)
        h, w = a.shape[:2]
        u = min(1.0, t / max(d, 0.1))
        ang = 360 * (s.depart + s.tours * (0.3 * u + 0.7 * engine._va(u)))
        ctr = (s.c[0] * w, s.c[1] * h)
        M = cv2.getRotationMatrix2D(ctr, ang, S)
        M[0, 2] += W / 2 - ctr[0]
        M[1, 2] += H / 2 - ctr[1]
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        return s.finish(np.clip(o * omb * mf + mur * (1 - mf), 0, 255).astype(np.uint8))
