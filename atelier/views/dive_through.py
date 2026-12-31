"""Diving through an opening of one photo into another photo."""

import math

import cv2
import numpy as np

from atelier.core.engine import smooth
from atelier.views.look_hooks import LookHooks


class DiveThrough(LookHooks):
    """A change of place by rushing into a real opening (a window, a rock arch): the opening of photo `nr` shows photo `nd`, the camera dives in until `nd` fills the screen.

    The next shot picks up `nd` with a straight cut (same anchor, zoom 1). The first photo ALWAYS covers the frame
    (bounded translation): no edge pixel is repeated. departure = part of the shot before the dive; halo = how much the
    light of `nd` spills on the edge of the opening. The look gives `opening(nr)` -> (mask of the opening, 0..1 float,
    any size; its centre in fractions of the photo).
    """

    def __init__(s, nr, nd, anchor=None, departure=0.20, step=None, halo=0.30):
        s.nr, s.nd, s.anchor, s.departure, s.halo = nr, nd, anchor, departure, halo
        s.n = nd
        s._c = {}

    def opening(s, nr):
        raise NotImplementedError

    def _prep(s, W, H):
        if (W, H) not in s._c:
            mask, (cx, cy) = s.opening(s.nr)
            a = s.read(s.nr, int(max(W, H) * 2.0))
            h, w = a.shape[:2]
            m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            S = max(W / w, H / h)
            tx = min(0, max(W - S * w, W / 2 - S * cx * w))
            ty = min(0, max(H - S * h, H / 2 - S * cy * h))
            M0 = np.float32([[S, 0, tx], [0, S, ty]])
            m0 = cv2.warpAffine(m, M0, (W, H), flags=cv2.INTER_AREA)
            dist = cv2.distanceTransform((m0 > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
            _, rmax, _, ctr = cv2.minMaxLoc(dist)
            Zf = math.hypot(W, H) / 2 / max(rmax, 6.0) * 1.30
            s._c = {(W, H): (a, m, M0, np.array(ctr, np.float32), Zf)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, under=None):
        a, m, M0, c, Zf = s._prep(W, H)
        h, w = a.shape[:2]
        u = min(1.0, t / max(d, 0.1))
        al = smooth((u - s.departure * 0.35) / (s.departure * 0.65))
        e = min(1.0, max(0.0, (u - s.departure) / (0.94 - s.departure)))
        e = e**2.2 * (3 - 2 * e)
        ctr = np.array([W / 2, H / 2], np.float32)

        def M(zz):
            tx, ty = c + (ctr - c) * e - c * zz
            A = np.float32([[zz, 0, tx], [0, zz, ty], [0, 0, 1]]) @ np.vstack([M0, [0, 0, 1]])
            A[0, 2] = min(0.0, max(W - A[0, 0] * w, A[0, 2]))  # the first photo always covers the frame
            A[1, 2] = min(0.0, max(H - A[1, 1] * h, A[1, 2]))
            return A[:2].astype(np.float32)

        z = math.exp(math.log(Zf) * e) * (1 + 0.03 * min(1.0, u / max(0.01, s.departure)))
        fl = cv2.INTER_AREA if z * M0[0, 0] < 0.6 else cv2.INTER_LINEAR
        rw = cv2.warpAffine(a, M(z), (W, H), flags=fl).astype(np.float32)
        mw = cv2.warpAffine(m, M(z), (W, H), flags=cv2.INTER_LINEAR)
        v = e * (1 - e) * 4
        if v > 0.08:  # the rush: a few frames further in, averaged
            for k in (1 + 0.015 * v, 1 + 0.03 * v, 1 + 0.045 * v, 1 + 0.06 * v):
                rw += cv2.warpAffine(a, M(z * k), (W, H), flags=cv2.INTER_LINEAR)
            rw /= 5
        if e >= 1:
            mw[:] = 1.0
        dd = s.crop(s.nd, W, H, 1.0 + 0.16 * (1 - e) ** 1.5, s.anchor, "Passage").astype(np.float32)
        k = (mw * al)[..., None]
        hal = cv2.GaussianBlur(mw, (0, 0), H / 30) * (1 - mw) * al
        rw = rw * (1.0 - 0.30 * e) + dd.mean((0, 1)) * s.halo * hal[..., None]
        return s.finish(np.clip(rw * (1 - k) + dd * k, 0, 255).astype(np.uint8))
