"""A view shown on a screen inside a picture: a cinema hall whose curtain opens on it, an open-air projection on a wall. The camera then travels up to the screen."""

import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core import photos
from atelier.core.engine import smooth
from atelier.core.photos import paste
from atelier.views import staging


class CinemaHall(staging.Staging):
    """the real red hall. screen (screen), rideau (curtain) = (x0, y0, x1, y1) as fractions of the photo; content = projected view. Timings (in beats): noir = the lights go down (a, b), opens = the curtain parts, advance = tracking move up to the screen at full frame.
    direction = -1: everything in reverse (we pull back from the screen, the curtain closes, the lights come back); on_top(o, b): drawing on top"""

    def __init__(s, n, content, step, screen, curtain, black=(1, 4), opens=(4, 7), advance=(6, 12), direction=1, on_top=None, shift=0.0):
        s.n, s.ns, s.c, s.step, s.e, s.r, s.black, s.opens, s.advance, s.direction, s.on_top, s.shift = (
            n,
            [n],
            content,
            step,
            screen,
            curtain,
            black,
            opens,
            advance,
            direction,
            on_top,
            shift,
        )

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        f = lambda z: easing.between(z[0], z[1], b) if s.direction > 0 else 1 - easing.between(z[0], z[1], b)
        night, aperture, av = f(s.black), f(s.opens), f(s.advance)
        L = int(W * 3.1)
        a = s.read(s.n, L)
        h, w = a.shape[:2]
        x0, y0, x1, y1 = s.e
        ew = x1 - x0
        fw0 = 1.0
        fw = math.exp(math.log(fw0) * (1 - av) + math.log(ew * 0.999) * av)
        fh = fw * w * H / W / h
        k = (fw0 - fw) / (fw0 - ew)
        cx = 0.5 * (1 - k) + (x0 + x1) / 2 * k
        cy = 0.47 * (1 - k) + (y0 + y1) / 2 * k
        X0, Y0 = cx - fw / 2, cy - fh / 2
        Y0 = max(0, min(1 - fh, Y0))
        M = np.float32([[W / fw / w, 0, -X0 * W / fw], [0, H / fh / h, -Y0 * H / fh]])
        S = lambda x, y: (x * w * M[0, 0] + M[0, 2], y * h * M[1, 1] + M[1, 2])
        im = s.c.image(t - s.shift, d, W, H) if aperture > 0 else None
        if av > 0.999 and im is not None:
            return s.on_top(im, b) if s.on_top else im
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        dim = 1 - 0.80 * night
        o *= np.array([dim * (1 + 0.10 * night), dim, dim * (1 - 0.06 * night)], np.float32)
        p, q = S(x0, y0), S(x1, y1)
        lum = 0.0
        if im is not None:
            average = im.reshape(-1, 3).mean(0) / 255
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d2 = ((xx - (p[0] + q[0]) / 2) / (q[0] - p[0])) ** 2 + ((yy - (p[1] + q[1]) / 2) / (q[1] - p[1])) ** 2
            lum = night * aperture
            o *= 1 + (lum * 1.5 * average)[None, None] * np.exp(-d2 / 3.2)[..., None]  # the screen lights up the hall
        o = np.clip(o, 0, 255).astype(np.uint8)
        if aperture > 0:
            xa, ya, xb, yb = [int(round(v)) for v in (*p, *q)]
            rx0, ry0 = S(s.r[0], s.r[1])
            rx1, ry1 = S(s.r[2], s.r[3])
            rx0, ry0, rx1, ry1 = [int(round(v)) for v in (rx0, ry0, rx1, ry1)]
            e = np.full((max(1, yb - ya), max(1, xb - xa), 3), 0, np.uint8)
            e[:] = cv2.resize(im, (e.shape[1], e.shape[0]), interpolation=cv2.INTER_AREA)
            ri = photos.photo(s.n, L)[int(s.r[1] * h) : int(s.r[3] * h), int(s.r[0] * w) : int(s.r[2] * w)]
            background = np.zeros((ry1 - ry0, rx1 - rx0, 3), np.uint8)
            paste(o, background, np.full(background.shape[:2], 255, np.uint8), rx0, ry0)
            paste(o, e, np.full(e.shape[:2], 255, np.uint8), xa, ya)
            lg = max(1, int((rx1 - rx0) / 2 * (1 - 0.93 * aperture)))
            if aperture < 0.999 or av < 0.98:
                for g in (0, 1):
                    m = ri[:, : ri.shape[1] // 2] if g == 0 else ri[:, ri.shape[1] // 2 :]
                    m = np.clip(cv2.resize(m, (lg, ry1 - ry0), interpolation=cv2.INTER_AREA) * (dim + lum * 0.35), 0, 255).astype(np.uint8)
                    paste(o, m, np.full(m.shape[:2], 255, np.uint8), rx0 if g == 0 else rx1 - lg, ry0)
        if im is not None and av < 0.9 and night > 0.1:  # the beam of the projector, with its dust
            y_, x_ = H // 2, W // 2
            m = np.zeros((y_, x_), np.float32)
            cxp, cyp = W * 0.5, -H * 0.25
            cv2.fillPoly(m, [np.int32(np.array([(cxp - 4, cyp), (cxp + 4, cyp), (q[0], p[1]), (q[0], q[1]), (p[0], q[1]), (p[0], p[1])]) / 2)], 1.0)
            m = cv2.GaussianBlur(m, (0, 0), 9)
            m[:, :] *= np.clip(1.15 - np.arange(y_)[:, None] / y_ * 1.4, 0, 1)
            r = np.random.default_rng(5)
            po = np.zeros_like(m)
            N = 160
            px, py = (r.uniform(0, 1, N) + 0.012 * t * r.normal(0, 1, N)) % 1 * x_, (r.uniform(0, 1, N) + 0.02 * t * r.uniform(-1, 0.5, N)) % 1 * y_
            for i in range(N):
                cv2.circle(po, (int(px[i] * 8), int(py[i] * 8)), int(8 * r.uniform(0.4, 1.1)), float(0.35 + 0.5 * abs(math.sin(t * 2 + i))), -1, cv2.LINE_AA, 3)
            g = cv2.resize(m * (0.13 + 0.5 * po), (W, H)) * night * aperture * (1 - av)
            o = np.clip(o + g[..., None] * np.array([200, 235, 250], np.float32), 0, 255).astype(np.uint8)
        return s.on_top(o, b) if s.on_top else o


class WallProjection(staging.Staging):
    """open-air cinema: a night photo projected on the wall of a street, the neon signs light up on the beats, we move towards the wall. wall = (x0, y0, x1, y1) as fractions"""

    def __init__(s, content, step, background="neons", wall=(0.32, 0.10, 0.682, 0.64), advance=(4, 9)):
        s.c, s.step, s.f, s.m, s.av = content, step, background, wall, advance
        s.ns = getattr(content, "ns", [])

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        A = s.picture(s.f, W, H).astype(np.float32)
        hsv = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2HSV)
        ne = ((hsv[..., 2] > 200) & (hsv[..., 1] > 60)).astype(np.float32)
        ha = cv2.GaussianBlur(ne, (0, 0), 0.03 * H)
        X = np.arange(W) // (W // 9)
        al = np.array([0.45 + 0.75 * ((int(max(0, b)) + i) % 2 == 0) for i in range(10)], np.float32)[X][None]
        al = cv2.GaussianBlur(np.repeat(al, H, 0), (0, 0), 6)
        o = A * (1 + (al - 1) * np.clip(ne + 1.6 * ha, 0, 1))[..., None]
        x0, y0, x1, y1 = s.m
        w = int((x1 - x0) * W)
        h = int(w * H / W)
        y = int((y0 + y1) / 2 * H - h / 2)
        x = int(x0 * W)
        im = s.c.image(t, d, W, H)
        e = smooth(b / 1.5)
        av = smooth((b - s.av[0]) / (s.av[1] - s.av[0]))
        p = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        mu = A[y : y + h, x : x + w]
        g = mu.mean(2, keepdims=True)
        tx = np.clip(0.78 + (g - g.mean()) / 110, 0.5, 1.15)
        lu = cv2.GaussianBlur(cv2.copyMakeBorder(p, 80, 80, 80, 80, cv2.BORDER_CONSTANT), (0, 0), 40)
        z = o[max(0, y - 80) : y + h + 80, x - 80 : x + w + 80]
        z += lu[max(0, 80 - y) : max(0, 80 - y) + z.shape[0]] * 0.22 * e
        o[y : y + h, x : x + w] = mu * (1 - e) + p * tx * e
        o = np.clip(o, 0, 255).astype(np.uint8)
        if av > 0:
            k = math.exp(math.log(W / w) * av)
            q = (k - 1) / (W / w - 1)
            cx, cy = W / 2 * (1 - q) + (x + w / 2) * q, H / 2 * (1 - q) + (y + h / 2) * q
            M = np.float32([[k, 0, W / 2 - cx * k], [0, k, H / 2 - cy * k]])
            o = cv2.warpAffine(o, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            c = np.float32([[k * w / W, 0, x * k + M[0, 2]], [0, k * h / H, y * k + M[1, 2]]])
            o = paste(
                o,
                cv2.warpAffine(im, c, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE),
                cv2.convertScaleAbs(cv2.warpAffine(np.full((H, W), 255, np.uint8), c, (W, H)), alpha=smooth(av * 1.5 - 0.4)),
                0,
                0,
            )
        return o
