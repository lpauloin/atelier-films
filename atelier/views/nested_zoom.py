"""One fall through several photos taken from the same spot at longer and longer focal lengths, each one set inside the previous one.

    NestedZoom(levels, target, …)    the view
    link(matrix)                     a 2 x 3 matrix as the 3 x 3 link of a level

The photos are registered once by hand or by common points: level k is placed in level k - 1 by a similarity (its
`link`). The camera then falls in one stroke from the widest photo to a point of the last one (x 30 and more) and each
photo takes over from the previous one where it is sharper, by its inside first, its edges last. Over a fire (a
crater, a furnace) the view adds what the air does there: gas lit from below, embers, the shimmer of heat.
"""

import math

import cv2
import numpy as np

from atelier.compose.easing import step_between
from atelier.core import photos
from atelier.grading import fire_colours


def link(m):
    """A 2 x 3 matrix [[a, -b, tx], [b, a, ty]] as a 3 x 3 link."""
    return np.vstack([np.float64(m), [0, 0, 1]])


def _fbm(n, seed, octaves=6):
    r = np.random.default_rng(seed)
    o = np.zeros((n, n), np.float32)
    for k in range(octaves):
        c = 4 * 2**k
        a = r.normal(size=(c, c)).astype(np.float32)
        a = np.pad(a, 3, mode="wrap")
        b = cv2.resize(a, None, fx=n / c, fy=n / c, interpolation=cv2.INTER_CUBIC)
        m = 3 * n // c
        o += b[m : m + n, m : m + n] * 0.58**k
    return (o - o.min()) / (o.max() - o.min())


class NestedZoom:
    """levels = [level, …] from the widest photo to the closest one; target = (x, y), fractions of the last level: where the fall ends.

    A level is a dict:
        "photo"      name of the photo, or "frames": a function t -> image for a level that moves (a video locked on a tripod)
        "link"       3 x 3 matrix placing this level in the previous one, in pixels of images `unit` wide (identity for the first)
        "fade"       (a, b): the level comes in between these magnifications of itself (1 = its pixels at the size of the frame's)
        "lip"        height (fraction) below which the near edge lies: it rushes past faster than the bottom of the pit
        "prepare"    a function image -> image applied once to the photo (denoising, a palette)
        "boil"       True: the surface of this level boils (two phases of one flow, blended)
        "dim"        how much the levels already drawn darken while this one comes in (dusk turning to night)
        "dark_wins"  True: where this level is dark it takes over sooner (no ghost of the previous one in its shadows)
    end = extra zoom into the last level at the end of the shot; start = zoom at the start; atmosphere = "fire" or None;
    hold = where the first photo is held in height at the start (0 top, 1 bottom); unit = the width the links are written for.
    A duration of 11 to 13 s suits five levels.
    """

    def __init__(s, levels, target, end=2.6, start=1.03, atmosphere="fire", hold=0.62, unit=1600):
        s.levels, s.target, s.end, s.start, s.atmosphere, s.hold, s.unit = levels, target, end, start, atmosphere, hold, unit
        s.L = {}
        s.G = [np.concatenate([np.concatenate([g, g], 1)] * 2, 0) for g in (_fbm(1024, 3), _fbm(1024, 5), _fbm(1024, 8))]
        r = np.random.default_rng(2)
        s.embers = np.stack(
            [r.uniform(0, 6.283, 130), r.uniform(0.05, 1, 130) ** 0.7, r.uniform(0, 1, 130), r.uniform(0.5, 1.5, 130), r.uniform(0.45, 1.1, 130)], 1
        )
        s.M = []
        m = np.eye(3)
        for v in levels:
            m = m @ np.float64(v.get("link", np.eye(3)))
            s.M.append(m)

    def base(s, W, H):
        return None

    def read(s, i, t=0.0):
        v = s.levels[i]
        if "frames" in v:
            return v["frames"](t)
        if i not in s.L:
            a = photos.photo(v["photo"], 5184)
            s.L[i] = v["prepare"](a) if "prepare" in v else a
        return s.L[i]

    def image(s, t, d, W, H, under=None):
        S = step_between
        n = len(s.levels)
        U = s.unit
        u = min(1.0, t / d)
        hn = s.read(n - 1).shape
        Tn = np.array([s.target[0] * U, s.target[1] * U * hn[0] / hn[1], 1])
        Tb = (s.M[-1] @ Tn)[:2]
        lz = [math.log(1 / math.hypot(m[0, 0], m[1, 0])) for m in s.M]
        th = [math.atan2(m[1, 0], m[0, 0]) for m in s.M]
        z0 = math.log(s.start)
        z1 = lz[-1] + math.log(s.end)
        p = 0.30 * u + 0.70 * (u * u * (1.65 - 0.65 * u) if u < 1 else 1.0)
        z = z0 + (z1 - z0) * p
        ro = -np.interp(z, lz, th)
        Z = math.exp(z)
        k = W / U
        e = float(S(np.float32(u), 0, 0.55))
        s0 = s.read(0, t).shape
        h0 = U * s0[0] / s0[1]
        y0 = Tb[1] * k * s.start - (h0 * s.start * k - H) * s.hold
        X = Tb[0] * k * s.start + (W / 2 - Tb[0] * k * s.start) * e
        Y = y0 + (H * 0.52 - y0) * e
        c, q = math.cos(ro) * Z * k, math.sin(ro) * Z * k
        C = np.float64([[c, -q, X - c * Tb[0] + q * Tb[1]], [q, c, Y - q * Tb[0] - c * Tb[1]], [0, 0, 1]])
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        hot = s.atmosphere == "fire"
        if hot:  # the air trembles above the fire
            ox, oy = int(t * 37) % 1000, int(t * 260) % 1000
            n1 = cv2.resize(s.G[0][oy : oy + 500, ox : ox + 900], (W, H), interpolation=cv2.INTER_LINEAR) - 0.5
            n2 = cv2.resize(s.G[1][oy : oy + 500, ox : ox + 900], (W, H), interpolation=cv2.INTER_LINEAR) - 0.5
            am = W * 0.0045 * float(S(np.float32(z), 0.9, 2.6))
            xx += n1 * am
            yy += n2 * am
        O = None
        for i, v in enumerate(s.levels):
            f = math.exp(z - lz[i])
            a = 1.0 if i == 0 else float(S(np.float32(f), *v["fade"]))
            nxt = 0.0 if i == n - 1 else float(S(np.float32(math.exp(z - lz[i + 1])), *s.levels[i + 1]["fade"]))
            if a <= 0 or nxt >= 1:
                continue
            I = s.read(i, t)
            r = U / I.shape[1]
            Mi = np.linalg.inv(C @ s.M[i])
            px = Mi[0, 0] * xx + Mi[0, 1] * yy + Mi[0, 2]
            py = Mi[1, 0] * xx + Mi[1, 1] * yy + Mi[1, 2]
            hi = I.shape[0] * r
            Ti = np.linalg.inv(s.M[i]) @ np.array([*Tb, 1.0])
            lip = v.get("lip", 0.75)  # the near edge rushes past faster than the bottom of the pit
            ny = S(py / hi, lip - 0.04, lip + 0.30)
            au = max(0.0, f - (1.0 if i == 0 else 0.8)) * 0.55
            fa = 1 / (1 + ny * au)
            py = Ti[1] + (py - Ti[1]) * fa
            px = Ti[0] + (px - Ti[0]) * fa
            if v.get("boil"):  # the surface boils: two phases of one flow, blended into each other
                m = 0
                o = 0
                gx = cv2.remap(s.G[2], (px * 0.55 % 1000).astype(np.float32), (py * 0.9 % 1000).astype(np.float32), cv2.INTER_LINEAR) - 0.5
                gy = cv2.remap(s.G[1], (px * 0.5 % 1000).astype(np.float32), (py * 0.8 % 1000).astype(np.float32), cv2.INTER_LINEAR) - 0.5
                for ph in (0.0, 0.5):
                    c_ = (t * 0.62 + ph) % 1
                    w = 1 - abs(2 * c_ - 1)
                    dx, dy = (gx * 70 + 26) * (c_ - 0.5), gy * 34 * (c_ - 0.5)
                    moved = cv2.remap(
                        I, ((px + dx) / r).astype(np.float32), ((py + dy) / r).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
                    )
                    o = o + moved.astype(np.float32) * w
                    m += w
                im = o / m
                still = cv2.remap(I, (px / r).astype(np.float32), (py / r).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(
                    np.float32
                )
                lv = S(cv2.GaussianBlur(np.minimum(im[..., 1], still[..., 1]), (0, 0), W / 400), 95, 170)[..., None]
                im = still * (1 - lv) + im * lv
            else:
                flags = cv2.INTER_AREA if f * k * r < 0.7 else cv2.INTER_CUBIC
                im = cv2.remap(I, (px / r).astype(np.float32), (py / r).astype(np.float32), flags, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            im = np.clip(im, 0, 255)
            if O is None:
                O = im
                continue
            bd = np.minimum(np.minimum(px, U - px) / U, np.minimum(py, hi - py) / hi)
            m = (S(bd, 0, 0.16) * a if a < 1 else np.maximum(S(bd, 0, 0.10), 0))[..., None]
            ex = 1 - v.get("dim", 0.0) * a
            if v.get("dark_wins"):
                m = np.minimum(1, m * (1 + 0.9 * (1 - S(cv2.GaussianBlur(im.max(-1), (0, 0), W / 110), 30, 95))[..., None]))
            O = np.maximum(O * (1 - m) * (ex + (1 - ex) * (1 - a)) + im * m, 0)
        if not hot:
            return np.clip(O, 0, 255).astype(np.uint8)
        O = fire_colours.tint(O.astype(np.float32), float(S(np.float32(z), 0.5, 1.3)))
        # gas: three sheets we fall through, lit by what burns below
        pt = cv2.resize(O, (W // 16, H // 16), interpolation=cv2.INTER_AREA)
        lu = cv2.resize(cv2.GaussianBlur(pt, (0, 0), W / 16 / 11), (W, H), interpolation=cv2.INTER_CUBIC)
        v0 = z * 1.35 + t * 0.10
        for j in range(3):
            q = (v0 + j / 3) % 1.0
            al = math.sin(math.pi * q) ** 1.5 * (0.42 if u < 0.8 else 0.42 * (1 - float(S(np.float32(u), 0.8, 1.0)) * 0.75))
            ec = 0.55 * 2.6 ** (q * 1.6)
            hx, hy = W // 4, H // 4
            Mx = np.float32([[1 / (ec * hx) * 620, 0, 700 + j * 131 + t * 14 - 310 / ec], [0, 1 / (ec * hx) * 620, 300 + j * 77 + t * 55 - 175 / ec]])
            gz = cv2.warpAffine(s.G[j], Mx, (hx, hy), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_WRAP)
            gz = cv2.resize(S(gz, 0.42, 0.80).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)[..., None] * al
            O = O * (1 - gz) + np.minimum(lu * 1.25 + np.float32((5, 7, 12)), 255) * gz
        O = fire_colours.tint(O.astype(np.float32), float(S(np.float32(z), 0.5, 1.3)))
        # embers: from the tail, thin and red, to the head, round and almost white; the path wavers in the hot air
        cx, cy = X, Y + H * 0.05 * math.exp(-z * 0.2)
        b = np.zeros((H // 2, W // 2, 3), np.float32)
        fo = float(S(np.float32(z), 0.7, 2.2))
        if fo > 0:
            for an, ra, ph, ta, vi in s.embers:
                q = (ph + t * 0.34 * vi + z * 0.22) % 1.0
                lo = 0.011 * (1 + 1.5 * q)
                l = fo * min(1, q * 6) * (1 - q) ** 0.7 * (0.6 + 0.4 * math.sin(t * 13 * vi + an * 9))
                e_ = W / 2 / 960 * (0.25 + 0.95 * q * ta)
                n_ = 9
                for k_ in range(n_):
                    u_ = (k_ + 1) / n_
                    w = max(0, q - lo * (1 - u_))
                    R = (w**2.1) * W * 0.85 * (0.35 + ra)
                    on = W * 0.0045 * w
                    x_ = cx + math.cos(an) * R * 0.9 + math.sin(t * 2.2 * vi + an * 3) * W * 0.006 * w + on * math.sin(w * 60 + an * 5)
                    y_ = cy + math.sin(an) * R * 0.55 - w * H * 0.30 + on * math.cos(w * 47 + an * 7)
                    if -20 < x_ < W + 20 and -20 < y_ < H + 20:
                        colour = (30 * l * u_**3, 135 * l * u_**1.4, 255 * l * (0.35 + 0.65 * u_))
                        cv2.circle(b, (int(x_ * 8), int(y_ * 8)), max(4, int(e_ * (0.25 + 0.75 * u_) * 16)), colour, -1, cv2.LINE_AA, 4)
            b = cv2.GaussianBlur(b, (0, 0), W / 3400) + cv2.GaussianBlur(b, (0, 0), W / 520) * 1.3
            O = O + cv2.resize(b, (W, H), interpolation=cv2.INTER_LINEAR) * 0.95
        return np.clip(O, 0, 255).astype(np.uint8)
