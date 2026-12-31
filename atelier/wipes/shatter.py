"""The image breaks into pieces: shards of ice that fall away, shards of mother-of-pearl that flip over."""

import functools
import math

import cv2
import numpy as np

from atelier.core.photos import paste


@functools.lru_cache(2)
def cells(W, H, n=30):
    """The frame cut into n irregular cells (Voronoi); -> [(x, y, mask, dx, dy, speed)]: corner, shape, direction from the centre, speed."""
    r = np.random.default_rng(4)
    P = np.c_[r.uniform(0, W, n), r.uniform(0, H, n)]
    w, h = W // 4, H // 4
    yy, xx = np.mgrid[0:h, 0:w]
    d = (xx[..., None] * 4 - P[:, 0]) ** 2 + (yy[..., None] * 4 - P[:, 1]) ** 2
    lab = cv2.resize(d.argmin(2).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    C = []
    for i in range(n):
        m = (lab == i).astype(np.uint8) * 255
        x, y, bw, bh = cv2.boundingRect(m)
        if bw:
            C.append((x, y, m[y : y + bh, x : x + bw].copy(), (P[i, 0] - W / 2) / W, (P[i, 1] - H / 2) / H, r.uniform(0.6, 1.4)))
    return C


def falling_pieces(A, B, e, glare=235):
    """The ice shatters: A bursts into pieces that spread apart, fall and fade; B is behind, whitened by `glare` for an instant."""
    H, W = A.shape[:2]
    o = B.copy() if e > 0.10 else cv2.addWeighted(B, e / 0.10, np.full_like(B, glare), 1 - e / 0.10, 0)
    x = e**1.6
    for cx, cy, m, dx, dy, v in cells(W, H):
        h, w = m.shape
        al = max(0.0, 1 - x * 1.15 * v)
        if al <= 0:
            continue
        paste(
            o,
            A[cy : cy + h, cx : cx + w],
            cv2.convertScaleAbs(m, alpha=min(1.0, al * 1.6)),
            cx + int(dx * W * 1.1 * x * v),
            cy + int((dy * 0.9 * x + 0.55 * x * x) * H * v),
        )
    return o


def shard_field(W, H, noise, n=330, keep=None):
    """The frame inlaid with n shards: -> dict(lab = shard of each pixel, bo, bp = distance to the joint (relative, in pixels),
    cx, cy = centre of each shard, streaks = its grain, ph = a random phase per shard).

    noise(W, H, seed, cell) -> a noise field 0..1. keep(name, key, make) -> dict stores the slow part on disk (None: computed each time).
    """

    def make():
        w, h = W // 2, H // 2
        r = np.random.default_rng(12)
        s = np.ones((h, w), np.uint8)
        P = np.stack([r.uniform(0, w, n), r.uniform(0, h, n)], 1).astype(int)
        s[P[:, 1], P[:, 0]] = 0
        _, lab = cv2.distanceTransformWithLabels(s, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        u, lab = np.unique(lab, return_inverse=True)
        lab = lab.reshape(h, w)
        g = np.zeros((h, w), np.uint8)
        g[:, 1:] |= (lab[:, 1:] != lab[:, :-1]).astype(np.uint8)
        g[1:] |= (lab[1:] != lab[:-1]).astype(np.uint8)
        bo = cv2.distanceTransform(1 - g, cv2.DIST_L2, 5)
        mx = np.zeros(len(u))
        np.maximum.at(mx, lab.ravel(), bo.ravel())
        yy, xx = np.mgrid[0:h, 0:w]
        c = np.bincount(lab.ravel())
        cx = np.bincount(lab.ravel(), xx.ravel()) / c / w
        cy = np.bincount(lab.ravel(), yy.ravel()) / c / h
        return dict(
            lab=cv2.resize(lab.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32),
            bo=cv2.resize((bo / np.maximum(1, mx[lab])).astype(np.float32), (W, H)),
            bp=cv2.resize(bo.astype(np.float32) * 2, (W, H)),
            cx=cx,
            cy=cy,
        )

    z = keep("shards", (W, H, n), make) if keep else make()
    r = np.random.default_rng(3)
    k = len(z["cx"])
    an = r.uniform(0, math.pi, k)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    th = an[z["lab"]].astype(np.float32)
    u = (X * np.cos(th) + Y * np.sin(th)) * 720 / H
    b = noise(W, H, 77, W // 60)
    z["streaks"] = (0.5 * np.sin(u * 0.23 + 9 * b) + 0.3 * np.sin(u * 0.61 + 14 * b) + 0.5 * (noise(W, H, 78, 2) - 0.5)).astype(np.float32)
    z["ph"] = r.uniform(0, 1, k)
    return z


def pearl_shards(A, B, e, field, noise, joint=(0, 0, 0)):
    """The image splits into shards of iridescent mother-of-pearl, inlaid in a dark ground (`joint`, BGR), which flip over in a wave and show B.

    field = the shards of the frame (`shard_field`); noise(W, H, seed, cell) -> a noise field 0..1.
    """
    H, W = A.shape[:2]
    z = field
    L = z["lab"]
    lag = np.hypot((z["cx"] - 0.5) * 1.5, z["cy"] - 0.5)
    lag = lag / lag.max() * 0.72 + z["ph"] * 0.28
    q = np.clip((e * 1.62 - lag * 0.62) / 1.0, 0, 1)
    ql = q[L].astype(np.float32)
    pl = np.clip((ql - 0.12) / 0.20, 0, 1) * np.clip((0.90 - ql) / 0.22, 0, 1)
    te = (z["ph"][L] + 0.16 * z["streaks"] * 0.5 + 1.1 * ql + noise(W, H, 79, W // 14) * 0.5).astype(np.float32) * 2 * math.pi
    eb = (0.62 + 0.34 * z["ph"][L])[..., None]
    ir = np.stack([0.86 + 0.10 * np.sin(te + 2.2), 0.85 + 0.09 * np.sin(te + 0.3), 0.84 + 0.12 * np.sin(te + 4.3)], -1) * eb
    ec = np.exp(-(((ql - 0.5) / 0.11) ** 2)) * (0.55 + 0.45 * z["streaks"])
    p = ir * (228 + 34 * z["streaks"])[..., None] + (ec * 95)[..., None]
    im = np.where((ql < 0.5)[..., None], A, B).astype(np.float32)
    o = _mix(im, p, pl)
    j = np.clip(1.9 - z["bp"] / (2.3 * H / 720), 0, 1) * np.clip(np.minimum(ql / 0.12, (1 - ql) / 0.10), 0, 1)
    o = _mix(o, np.array(joint, np.float32), j)
    return np.clip(o, 0, 255).astype(np.uint8)


def _mix(A, B, m):
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m
