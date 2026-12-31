"""Views with real depth: an illustration whose foreground comes forward, a model railway in true layers.

    Visual(n, horizon, direction, strength)                 visuals/<n>_4k.jpg: the ground moves faster than the horizon
    Diorama(h, decor, direction, strength, cy, scroll_speed, track)     work/backdrop/<h>...: scenery at the back, train in front

Diorama reads the files `atelier tool backdrop` writes (the photo, the mask of the train, a scenery with its key).
With `scroll_speed` the camera follows the train: the train stays sharp, the ground and the scenery rush by; with `track` a
track rendered in Blender (blender/track) scrolls under the wheels, tinted like the real ground.
"""

import functools
import math

import cv2
import numpy as np

from atelier.core import settings
from atelier.core.blends import overlay


class Visual:
    """Transition illustration (visuals/<n>_4k.jpg): the foreground moves forward faster than the horizon (continuous depth, no hole)."""

    def __init__(s, n, horizon=0.62, direction="forward", strength=1.0):
        s.n, s.h, s.direction, s.strength = n, horizon, direction, strength

    def image(s, t, d, W, H, under=None):
        a = _visual(s.n)
        h, w = a.shape[:2]
        u = t / max(d, 0.1)
        k = s.strength
        u = 1 - u if s.direction == "back" else u
        Y = np.linspace(0, 1, 91, dtype=np.float32)[:, None]
        X = np.linspace(0, 1, 161, dtype=np.float32)[None]
        p = np.clip((Y - s.h) / (1 - s.h), 0, 1) ** 1.3  # nearness: 0 at the horizon, 1 at our feet
        z = 1.03 + k * u * (0.035 + 0.20 * p)
        dx = {"left": 1, "right": -1}.get(s.direction, 0) * (u - 0.5) * k * (0.02 + 0.10 * p)
        z = z + (0.09 * k if s.direction in ("left", "right") else 0)
        mx = np.clip(0.5 + (X - 0.5) / z + dx / z, 0, 1) * (w - 1)
        my = np.broadcast_to(np.clip(s.h + (Y - s.h) / (1.03 + k * u * (0.035 + 0.10 * p)), 0, 1) * (h - 1), mx.shape)
        mx, my = (cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for m in (mx, my))
        o = cv2.remap(a, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return under(o, None) if under else o


@functools.lru_cache(3)
def _visual(n):
    return cv2.imread(f"{settings.D}/visuals/{n}_4k.jpg")


class Diorama:
    """Photo in true layers: scenery at the back, model railway + train in front. No area is reinvented.
    scroll_speed = scrolling speed (screens/s, sign = direction): the train stays sharp, the ground and the scenery rush by as if the camera followed it"""

    def __init__(s, h, decor, direction="forward", strength=1.0, cy=None, scroll_speed=0.0, track=0.0):
        s.h, s.decor, s.direction, s.strength, s.cy, s.scroll_speed, s.track = (
            h,
            decor,
            direction,
            strength,
            cy,
            scroll_speed,
            track,
        )  # track = meters seen across the width: a 3D track (Blender) that scrolls under the train

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        fg, K, bg, (ax, ay), tm, ground, (ang, foot, d_near, gauge) = _diorama(s.h, s.decor, W, H, s.cy)
        h, w = fg.shape[:2]
        u = min(1.0, t / max(d, 0.1))
        q = u + 0.08 * math.sin(math.pi * u) * (1 - u)
        k = s.strength
        if s.direction == "back":
            q = 1 - q
        zf = 1.0 + (0.075 * k * q if s.direction in ("forward", "back") else 0.045)
        zb = 1.0 + (0.022 * k * q if s.direction in ("forward", "back") else 0.012)
        lat = {"right": 1, "left": -1}.get(s.direction, 0) * (0.5 - q) * 0.055 * k
        ver = {"up": 1, "down": -1}.get(s.direction, 0) * (0.5 - q) * 0.04 * k
        e = W / w

        def M(z, dx, dy, ww, hh):
            S = z * e
            X, Y = ax * W, ay * H
            return np.float32([[S, 0, X - S * (ax * w + (ww - w) / 2) + dx * W], [0, S, Y - S * (ay * h + (hh - h) / 2) + dy * H]])

        if s.scroll_speed:
            v = s.scroll_speed * min(1.0, 0.5 + t / 2.0)
            A = M(zf, lat, ver, w, h)
            kb = int(abs(v) * W * 0.16) | 1

            def scenery():
                """the scenery scrolling behind the train, slower than the ground, with what is drawn under the subject"""
                bw = bg.shape[1]
                b3 = np.roll(np.hstack([bg, bg[:, ::-1]]), -int(s.scroll_speed * t * bw * 0.35) % (2 * bw), 1)[:, :bw]
                b = cv2.blur(
                    cv2.warpAffine(b3, M(zb, lat * 0.3, ver * 0.3, bw, bg.shape[0]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                    (kb // 2 | 1, 1),
                )
                return under(b, None) if under else b

            dx = int(s.scroll_speed * t * w) % (2 * w)
            g0 = np.roll(ground, -dx, 1)[:, :w]
            g0 = cv2.blur(
                cv2.blur(g0, (max(int(abs(v) * w * 0.16), int(w * 0.14)) | 1, 1)), (int(w * 0.05) | 1, 1)
            )  # scrolling and blur ALONG the track (it lies horizontal here)
            Rb = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), -ang, 1.0), [0, 0, 1]])
            g = cv2.warpAffine(
                g0, (np.vstack([A, [0, 0, 1]]) @ Rb)[:2].astype(np.float32), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )  # then it is put back at its real angle: the rails stay continuous lines
            al = cv2.warpAffine(tm, A, (W, H), flags=cv2.INTER_LINEAR)
            train = cv2.warpAffine(fg, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if s.track and bg is not None:  # 3D track: scenery -> scrolling track -> shadow -> train
                me, tint = _track_meta(s.h, s.decor, W, H, s.cy)
                i = int(abs(s.scroll_speed) * s.track / (me["step"] * settings.FPS) * t * settings.FPS) % me["n"]
                pl = _track_frame(i if s.scroll_speed > 0 else me["n"] - 1 - i)
                e2 = w / (s.track * me["pxm"])
                th = math.radians(ang)
                pl = np.hstack([pl[:, ::-1], pl, pl[:, ::-1]])
                X0 = me["W"] * 1.5
                sy = float(np.clip(gauge / (me["gauge"] * e2), 0.7, 1.6)) if gauge > 0 else 1.0  # gauge of the 3D track = real gauge measured on the photo
                ct, st = math.cos(th), math.sin(th)
                px_, py_ = foot[0] - st * d_near, foot[1] + ct * d_near  # point of the near rail, under the wheels
                P3 = np.float32(
                    [
                        [ct * e2, -st * e2 * sy, px_ - ct * e2 * X0 + st * e2 * sy * me["r0"]],
                        [st * e2, ct * e2 * sy, py_ - st * e2 * X0 - ct * e2 * sy * me["r0"]],
                        [0, 0, 1],
                    ]
                )
                pw = cv2.warpAffine(
                    pl,
                    (np.vstack([A, [0, 0, 1]]) @ P3)[:2].astype(np.float32),
                    (W, H),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0, 0),
                )
                pw = cv2.GaussianBlur(pw, (0, 0), W / 1920 * 1.3)  # slight blur: hides the 3D look
                pa = cv2.blur(pw[..., 3], (1, int(H * 0.03) | 1))
                cf = pw[..., :3].astype(np.float32) / 255
                cf = np.clip((cf - 0.5) * 1.45 + 0.5, 0, 1.3)
                col = np.clip(cf * 255 * tint, 0, 255).astype(np.uint8)  # a little more contrast: the top of the rails shines
                o = overlay(scenery(), col, pa)
                dyo = int(H * 0.022)
                om = cv2.GaussianBlur(np.roll(al, dyo, 0), (0, 0), H * 0.012)
                om[:dyo] = 0
                o = cv2.multiply(o, cv2.merge([cv2.bitwise_not(cv2.multiply(om, 0.62))] * 3), scale=1 / 255)  # contact shadow under the train
                return overlay(o, train, al)
            o = overlay(g, train, al)
            if bg is None:
                return under(o, None) if under else o
            b = scenery()
            kk = cv2.blur(cv2.warpAffine(K, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), (kb // 2 | 1, 1))
            kk = cv2.multiply(kk, cv2.bitwise_not(al), scale=1 / 255)
            return overlay(b, o, cv2.bitwise_not(kk))
        A = M(zf, lat, ver, w, h)
        o = cv2.warpAffine(fg, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if bg is None:
            return under(o, None) if under else o
        b = cv2.warpAffine(bg, M(zb, lat * 0.3, ver * 0.3, bg.shape[1], bg.shape[0]), (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        if under:
            b = under(b, None)
        kk = cv2.warpAffine(K, A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return overlay(b, o, cv2.bitwise_not(kk))


@functools.lru_cache(5)
def _diorama(h, decor, W, H, cy):
    """All that Diorama needs for one photo, computed once.

    -> cropped foreground, key, background, anchor, mask of the train, ground without the train, and the track (angle, foot point, distance to the
    near rail, gauge).
    """
    B = f"{settings.D}/work/backdrop/{h}"
    fg = cv2.imread(f"{B}_{decor}_fg.jpg" if decor else f"{B}_raw.jpg")
    m = cv2.imread(f"{B}_m.png", 0)
    hh, ww = fg.shape[:2]
    ch = int(ww * H / W)
    ys, xs = np.where(cv2.resize(m, (200, 150)) > 110)
    my = (ys.min() + ys.max()) / 2 / 150 if len(ys) else 0.5
    mx = float(np.median(xs)) / 200 if len(xs) else 0.5
    top = ys.min() / 150 * hh if len(ys) else hh * 0.3
    foot = (ys.max() + 1) / 150 * hh if len(ys) else hh * 0.8
    bd = (1 - 16 / 9 / settings.RATIO) / 2 if settings.CINE else 0.0
    y0 = int(np.clip(cy * hh - ch * 0.5 if cy is not None else min(foot + 0.035 * ch - ch * (1 - bd), top - ch * (bd + 0.04)), 0, hh - ch))
    L = int(math.ceil(W * 1.18 / 16) * 16)
    e = L / ww
    r = lambda x, i=cv2.INTER_AREA: cv2.resize(x, None, fx=e, fy=e, interpolation=i if e < 1 else cv2.INTER_CUBIC)
    fgc = r(fg[y0 : y0 + ch])
    fgc = cv2.addWeighted(fgc, 1.2, cv2.GaussianBlur(fgc, (0, 0), 1.3), -0.2, 0)
    an = (mx, min(0.9, max(0.3, (my * hh - y0) / ch)))
    tm = r(m[y0 : y0 + ch])
    tm = np.clip((tm.astype(np.float32) - 25) * 255 / 200, 0, 255).astype(np.uint8)
    # ground without the train (for the panning effect): the area under the train is filled with the horizontal average of the nearby ground,
    # then the strip is doubled in mirror so that it can scroll
    q = 1 - tm.astype(np.float32) / 255
    kx = fgc.shape[1] // 3 | 1
    num = cv2.blur(fgc.astype(np.float32) * q[..., None], (kx, 1))
    den = cv2.blur(q, (kx, 1))[..., None]
    rem = num / np.maximum(den, 0.02)
    row = fgc.astype(np.float32).mean(1, keepdims=True)
    ground = np.where(den > 0.02, rem, row)
    ground = (fgc * q[..., None] + ground * (1 - q[..., None])).astype(np.uint8)
    tb = cv2.resize(tm, (320, int(320 * tm.shape[0] / tm.shape[1]))) > 128
    cols = np.where(tb.any(0))[0]
    ang = 0.0
    foot_pt = (tm.shape[1] / 2, tm.shape[0] * 0.8)
    if len(cols) > 40:  # slope of the bottom of the train = direction of the track
        bottom = np.array([tb.shape[0] - 1 - np.argmax(tb[::-1, c]) for c in cols], np.float32)
        x = cols.astype(np.float32)
        ok = np.ones(len(x), bool)
        for _ in range(4):
            p = np.polyfit(x[ok], bottom[ok], 1)
            res = np.abs(np.polyval(p, x) - bottom)
            ok = res <= max(1.5, np.percentile(res, 60))
        ang = float(np.degrees(np.arctan(p[0])))
        kk_ = tm.shape[1] / 320
        xc_ = float(np.median(cols))
        foot_pt = (xc_ * kk_, float(np.polyval(p, xc_)) * kk_)
    Hs, Ws = ground.shape[:2]
    R = cv2.getRotationMatrix2D((Ws / 2, Hs / 2), ang, 1.0)
    ground = cv2.warpAffine(ground, R, (Ws, Hs), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)  # track brought back to horizontal
    ground = np.hstack([ground, ground[:, ::-1]])
    # real rails: the bottom of the wheels gives the near rail; the far rail reads as a horizontal line just above
    hT, wT = tm.shape
    Rr = cv2.getRotationMatrix2D(foot_pt, ang, 1.0)
    rm_ = cv2.warpAffine(tm, Rr, (wT, hT))
    cnt = (rm_ > 128).sum(1)
    low_rows = np.where(cnt > wT * 0.004)[0]
    d_near = float(low_rows.max() - foot_pt[1]) if len(low_rows) else 0.0
    gg = cv2.cvtColor(cv2.warpAffine(fgc, Rr, (wT, hT)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(gg, cv2.CV_32F, 0, 1, ksize=3))
    free = rm_ < 20
    yb = int(foot_pt[1] + d_near)
    a0, a1 = yb - int(0.075 * hT), yb - int(0.022 * hT)
    pr_ = (gy[a0:a1] * free[a0:a1]).sum(1) / np.maximum(free[a0:a1].sum(1), wT * 0.02)
    gauge = float(yb - (a0 + int(np.argmax(cv2.GaussianBlur(pr_[:, None], (1, 5), 0)[:, 0])))) if a1 > a0 > 0 else 0.0
    ang = (ang, foot_pt, d_near, gauge)
    if not decor:
        return fgc, None, None, an, tm, ground, ang
    K = cv2.imread(f"{B}_{decor}_k.png", 0)
    bg = cv2.imread(f"{B}_{decor}_bg.jpg")
    dy = (bg.shape[0] - hh) // 2
    mg = int((bg.shape[1] - ww) / 2 * ch / hh)
    return fgc, r(K[y0 : y0 + ch], cv2.INTER_AREA), r(bg[max(0, dy + y0 - mg) : dy + y0 + ch + mg]), an, tm, ground, ang


@functools.lru_cache(40)
def _track_frame(i):
    return cv2.imread(f"{settings.D}/blender/track/{i + 1:04d}.png", cv2.IMREAD_UNCHANGED)


@functools.lru_cache(8)
def _track_meta(h, decor, W, H, cy):
    """Metadata of the 3D track + the tint that matches it to the real ground of the photo (same light, same color)."""
    import json, glob

    me = json.load(open(f"{settings.D}/blender/track/meta.json"))
    me["n"] = len(glob.glob(f"{settings.D}/blender/track/[0-9]*.png"))
    fg, K, bg, an, tm, ground, (ang, foot, d_near, gauge) = _diorama(h, decor, W, H, cy)
    hh, ww = fg.shape[:2]
    yy = np.arange(hh)[:, None]
    z = (yy > foot[1] + d_near + hh * 0.01) & (yy < foot[1] + d_near + hh * 0.12) & (tm < 20)
    target = fg[z].reshape(-1, 3).astype(np.float32).mean(0) if z.sum() > 500 else np.array([90, 90, 90], np.float32)
    p = _track_frame(0)
    src = p[p[..., 3] > 200][:, :3].astype(np.float32).mean(0)
    level = max(0.5, float((target / np.maximum(src, 1)).mean()))  # same brightness as the real ground (with a readable minimum)
    amb = (
        np.array([1.0, 1.0, 1.0], np.float32) if bg is None else bg[int(bg.shape[0] * 0.35) : int(bg.shape[0] * 0.6)].reshape(-1, 3).astype(np.float32).mean(0)
    )
    amb = amb / max(float(amb.max()), 1.0)
    return (
        me,
        (level * (0.45 + 0.55 * amb) * 1.15).astype(np.float32)[None, None],
    )  # and the color of the light of the scenery (blue at night, golden at dawn); same color as the real ground, but never darker than a readable minimum
