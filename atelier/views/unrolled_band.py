"""A band of cloth carrying whole upright photos, unrolled across the screen by a roller: the cloth ripples behind it, settles, and the light slides over it."""

import math

import cv2
import numpy as np

from atelier.core.engine import smooth
from atelier.textures import cloth, noise
from atelier.views import staging


def _u8(o):
    return np.clip(o, 0, 255).astype(np.uint8)


def _blend(A, B, m):
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m


class UnrolledBand(staging.Staging):
    """two to three whole vertical photos on a band of cloth that a roller unrolls from one edge of the screen to the other; the cloth ripples behind it, settles, and the light slides over the satin. duration = duration of the unrolling; direction = -1: from right to left"""

    table, glow = (17, 12, 30), (20, 20, 78)  # the dark table and the warm light on it (BGR)
    gold = (92, 178, 226)  # the end caps of the roller
    cloth, weave = (190, 214, 226), (150, 190, 214)  # of the band
    lining, lining_weave = (44, 46, 158), (92, 140, 214)  # the reverse side, seen on the roller

    def band(s, ns, W, H):
        """the band laid flat for a W x H frame, float32: here the whole upright photos `ns` side by side on a damask cloth (a look adds its piping and braids)"""
        A = [s.read(n, int(H * 1.5)) for n in ns]
        r = [a.shape[1] / a.shape[0] for a in A]
        e = int(H * 0.040)
        h = int(min(H * 0.80, (W * 0.885 - e * (len(ns) + 1)) / sum(r)))
        mh = int(H * 0.062)
        o = cloth.damask(sum(int(h * q) for q in r) + e * (len(ns) + 1), h + 2 * mh, H, s.cloth, s.weave).copy()
        x = e
        for a, q in zip(A, r):
            o[mh : mh + h, x : x + int(h * q)] = cv2.resize(a, (int(h * q), h), interpolation=cv2.INTER_AREA)
            x += int(h * q) + e
        return o.astype(np.float32)

    def roll_cloth(s, w, h, H):
        """the cloth wound on the roller, w x h pixels, for a frame H pixels high"""
        return cloth.damask(w, h, H, s.lining, s.lining_weave, 9)

    def __init__(s, ns, duration=2.1, direction=1):
        s.ns, s.duration, s.direction = list(ns), duration, direction

    def image(s, t, d, W, H, under=None):
        k = H / 720
        B = s.band(tuple(s.ns), W, H)
        B = np.ascontiguousarray(B[:, ::-1]) if s.direction < 0 else B
        th, tw = B.shape[:2]
        x0, y0 = (W - tw) / 2, (H - th) / 2
        q = min(1.0, max(0.0, (t + 0.15) / (s.duration + 0.30)))
        q = 0.30 * q + 0.70 * smooth(q)
        R1, R0 = 82 * k, 30 * k
        xr = x0 - R1 + (tw + R1 + R0 * 0.4) * q
        R = math.sqrt(R0**2 + (R1**2 - R0**2) * (1 - q))
        Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
        l = 0.5 + 0.5 * math.sin(0.5 + t * 0.5)
        gx = np.exp(-(((X / W - 0.5) * 1.5) ** 2 + (Y / H - 0.42) ** 2 * 1.8))
        o = (
            np.array(s.table, np.float32) + gx[..., None] * np.array(s.glow, np.float32) + (noise.cells01(W, H, max(2, int(3 * k)), 61)[..., None] - 0.5) * 4
        )  # oxblood lacquer table
        o += (np.exp(-(((X + 0.5 * Y - W * (0.2 + 0.9 * l)) / (0.26 * W)) ** 2)) * 13)[..., None]
        # the cloth: a wave that runs behind the roller and dies down; small ripples that remain
        di = np.maximum(0, xr - X[0]) / (H * 1.0)
        age = np.maximum(0, t - 0.15 - s.duration)
        am = np.exp(-di * 1.5) * (1 - 0.97 * smooth(age / 1.0)) * (q > 0)
        f = 2 * math.pi / (H * 0.34)
        ph = X[0] * f - t * 7.2
        dz = am * np.sin(ph)
        slope = am * np.cos(ph)
        s2 = 0.5 * np.sin(X[0] * f * 0.53 + t * 1.15) + 0.5 * np.sin(X[0] * f * 0.29 - t * 0.8 + 1.0)
        py = Y - y0 - (dz * 11 * k + s2 * 0.8 * k)[None] * (1 - 0.0 * Y)
        px = X - x0 - (slope * 5 * k)[None]
        c = cv2.remap(B, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        m = np.clip(np.minimum(np.minimum(px + 0.5, tw - px - 0.5), np.minimum(py + 0.5, th - py - 0.5)), 0, 1) * np.clip(xr - X + 0.5, 0, 1)
        pl = np.sin((X * 0.9 + Y * 0.42) / (H * 0.115) + 1.3 * np.sin(Y / (H * 0.27) + t * 0.5) - t * 0.75)
        lum = 1 + 0.20 * slope[None] + 0.045 * pl * (0.5 + 0.5 * np.exp(-di * 0.5)[None])
        c = c * lum[..., None]
        lu = (t - 0.15 - s.duration * 0.55) / 2.3
        sa = (
            np.exp(-(((X + 0.38 * Y - W * (-0.25 + 1.65 * lu) - 16 * k * np.sin(Y / (H * 0.06))) / (0.075 * W)) ** 2)) * 0.20
            + np.clip(slope[None] * np.cos(ph)[None], 0, 1) ** 3 * 0.16
        )
        c = c + (255 - c) * sa[..., None] * np.array((0.80, 0.92, 1.0), np.float32)
        om = cv2.GaussianBlur(cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 5 * k)
        om = cv2.resize(om, (W, H), interpolation=cv2.INTER_LINEAR)
        om = cv2.warpAffine(om, np.float32([[1, 0, 7 * k], [0, 1, 12 * k]]), (W, H))
        o = o * (1 - 0.62 * om)[..., None]
        o = _blend(o, c, m)
        # the roller: reverse side of damask cinnabar silk, rolled on a wooden rod with gold end caps
        a, b = int(max(0, xr - R * 3)), int(min(W, xr + R * 3.4))
        if b > a:
            sx = X[:, a:b]
            sy = Y[:, a:b]
            top, bottom = y0 - 3 * k, y0 + th + 3 * k
            inside = np.clip(np.minimum(sy - top, bottom - sy), 0, 1)
            r = o[:, a:b]
            dg = (sx - xr) / R
            shade = np.exp(-np.clip(dg - 1.0, 0, 9) / 0.45) * (dg > 0) * 0.60 + np.exp(-np.clip(-dg - 0.85, 0, 9) / 0.30) * (dg <= 0) * 0.42
            r *= (1 - shade * np.clip(inside + 0.0, 0, 1))[..., None]
            for bb in (0, 1):  # end caps
                ye = top - 17 * k if bb == 0 else bottom + 17 * k
                rb = R0 * 0.62
                dd = np.maximum(np.abs(sx - xr) - rb, np.abs(sy - ye) - 18 * k)
                me_ = np.clip(0.5 - dd, 0, 1)
                g = 0.35 + 0.95 * np.exp(-((((sx - xr) / rb + 0.35) / 0.38) ** 2))
                r[:] = _blend(r, np.array(s.gold, np.float32) * g[..., None], me_)
            phi = np.arcsin(np.clip(dg, -1, 1))
            D2 = s.roll_cloth(int(math.pi * R1) + 8, th + 8, H)
            tx = (phi * R + math.pi * R1 * 0.5 + (xr * 0.999)) % (D2.shape[1] - 2)
            cy = cv2.remap(D2, tx.astype(np.float32), np.clip(sy - top, 0, D2.shape[0] - 1).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            n_ = np.sqrt(np.clip(1 - dg**2, 0, 1))
            g = 0.22 + 0.72 * np.clip(n_ * 0.80 - dg * 0.42, 0, 1) + 0.02 * pl[:, a:b]
            sp = np.exp(-(((dg + 0.36) / 0.16) ** 2)) * (0.75 + 0.25 * np.sin(sy / (H * 0.05) + t * 3))
            cy = cy * g[..., None] * 1.12 + sp[..., None] * np.array((70, 84, 112), np.float32)
            bl = np.clip(4 * k - np.minimum(sy - top, bottom - sy), 0, 1)[..., None]
            cy = cy * (1 - 0.55 * bl)
            r[:] = _blend(r, cy, np.clip((1 - np.abs(dg)) * R + 0.5, 0, 1) * inside)
        return _u8(o[:, ::-1] if s.direction < 0 else o)  # right to left: drawn mirrored then flipped, the photos stay the right way round
