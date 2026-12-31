"""Prints staged as objects on a backdrop, on the beats of the music: standing side by side, balancing on a tilting beam, coupled as the wagons of a train.

The backdrop, the prints, the way they are laid and the colours come from the look (see `staging.Staging`).
"""

import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core.engine import smooth, ease_out
from atelier.core.photos import paste
from atelier.views import staging

_RAILS = {}


class StandingPrints(staging.Staging):
    """vertical photos shown whole on the painted rays; they arrive one by one, on the beats (every = beats between two of them)"""

    def __init__(
        s,
        ns,
        step,
        every=1,
        height=0.88,
        seed=2,
        angs=(-2.4, 1.8, -1.4, 2.2),
        tones=(staging.RED, staging.YELLOW, staging.TURQUOISE, staging.CREAM, staging.ORANGE),
    ):
        s.ns, s.step, s.every, s.hh, s.seed, s.angs, s.tones = list(ns), step, every, height, seed, angs, tones

    def image(s, t, d, W, H, under=None):
        o = s.backdrop(W, H, t, s.tones, seed=s.seed)
        T = [s.print_of(n, int(s.hh * H)) for n in s.ns]
        tot = sum(a.shape[1] for a in T)
        g = max(0.012 * W, min(0.035 * W, (W * 0.97 - tot) / max(1, len(T))))
        k = min(1, W * 0.96 / (tot + g * (len(T) - 1)))
        x = W / 2 - (tot + g * (len(T) - 1)) * k / 2
        b = s.beat(t)
        for i, a in enumerate(T):
            e = 1.0 if i == 0 else ease_out((b - i * s.every) * s.step / 0.32 + 0.35, 3)
            if e > 0:
                s.lay(o, a, x + a.shape[1] * k / 2, H * (0.5 + (1 - e) * (1.1 if i % 2 else -1.1)), s.angs[i % 4] * (1 if len(T) > 1 else 0.5) + (1 - e) * 9, k)
            x += (a.shape[1] + g) * k
        return o


class BalanceBeam(staging.Staging):
    """the photos walk in balance on a leaning trunk: the beam tips to one side then the other on the beats, the photos slide, catch themselves, and the last one falls. chute = beat of the fall (None: nobody falls)"""

    def __init__(s, ns, step, fall=None, height=0.72, amp=7.0, who=-1):
        s.ns, s.step, s.ch, s.ha, s.amp, s.who = list(ns), step, fall, height, amp, who

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        o = s.backdrop(W, H, t, (s.turquoise, s.yellow, s.paper), nb=18, seed=7)
        an = s.amp * math.sin(math.pi * b / 2) * min(1, 0.35 + b / 8 if b > 0 else 0.35)
        an += 9 * smooth((b - s.ch) / 1.2) if s.ch and b > s.ch else 0
        th = math.radians(an)
        T = [s.print_of(n, int(s.ha * H)) for n in s.ns]
        tot = sum(a.shape[1] for a in T)
        g = (W * 0.90 - tot) / (len(T) - 1) if len(T) > 1 else 0
        g = min(g, 0.05 * W)
        x = -(tot + g * (len(T) - 1)) / 2
        P = np.array([W / 2, H * 0.885])
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        gl = 0.035 * W * math.sin(math.pi * (b - 0.5) / 2)
        l = 0.62 * W
        e = 0.028 * H
        q = np.array([[-l, 0], [l, 0], [l, 2 * e], [-l, 2 * e]]) @ R.T + P
        cv2.fillPoly(o, [np.int32((q + [6, 9]) * 8)], tuple(int(v * 0.55) for v in s.turquoise), cv2.LINE_AA, 3)
        cv2.fillPoly(o, [np.int32(q * 8)], (62, 104, 150), cv2.LINE_AA, 3)
        for i in range(-30, 31):
            c = np.array([[i * l / 30, 0], [i * l / 30 + e * 0.5, 2 * e]]) @ R.T + P
            cv2.line(o, *[tuple(int(v * 8) for v in z) for z in c], (38, 66, 102), max(2, int(0.004 * H)), cv2.LINE_AA, 3)
        for i, a in enumerate(T):
            u = np.array([x + a.shape[1] / 2 + gl, -a.shape[0] / 2 - abs(math.sin(math.pi * (b + i * 0.33))) * 0.014 * H]) @ R.T + P
            r = -an
            if s.ch and b > s.ch and i == s.who % len(T):
                v = (b - s.ch) * s.step
                u = u + np.array([0.25 * W * v, 2.2 * H * v * v])
                r -= 150 * v
            e_ = ease_out((b + 1 - i * 0.6) / 0.8, 3)
            s.lay(o, a, u[0], u[1] - (1 - e_) * H, r)
            x += a.shape[1] + g
        return o


class PhotoTrain(staging.Staging):
    """the friends push: the photo moves back one notch at each push, it turns out to be a wagon on rails, and the whole train follows. ns[0] = the photo that pushes; trials = beats of the trial pushes; then one wagon every `every` beats"""

    def __init__(s, ns, step, trials=4, every=2, size=0.80):
        s.ns, s.step, s.es, s.every, s.ta = list(ns), step, trials, every, size

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        g = 0.055 * W
        z = 1 - (1 - s.ta) * smooth((b - 1) / max(1, s.es - 1))
        x = 0.0
        for k in range(s.es):
            u = b - k
            x += 0 if u <= 0 else (0.012 + 0.010 * k) * W * (ease_out(u / 0.35, 3) - 0.55 * smooth((u - 0.35) / 0.5))
        x0 = x
        step_w = W * s.ta + g
        u = (b - s.es) / s.every
        if u > 0:
            k = int(u)
            f = u - k
            m = k + smooth(min(1, f / 0.62)) + 0.012 * easing.damped_wobble((f - 0.62) * 2, 3, 6) * (f > 0.62)
            m = min(m, len(s.ns) - 1)
            x = x0 + m * step_w
        o = s.rails(W, H).copy()
        hw, hh = int(W * z), int(H * z)
        yh = int((H - hh) * 0.28)
        ry = yh + hh + int(0.052 * H * (1 - z) / (1 - s.ta))
        for i, n in enumerate(s.ns):
            X = (W - hw) / 2 + x - i * (hw + g)
            v = 0.006 * H * math.sin(X / (0.0469 * W)) * (1 if abs(x - x0) > 1 else 0)
            if X > W or X + hw < -g:
                continue
            a = s.read(n, s.read_width(W))
            cx, cy, _ = s.framing(n, a.shape[1], a.shape[0], W, H)
            q = s.show(a, W, H, cx, cy, 1.0, n)
            q = cv2.resize(q, (hw, hh), interpolation=cv2.INTER_AREA) if z < 0.999 else q
            if z < 0.999:
                bo = max(1, int(0.05 * H * (1 - z)))
                cv2.rectangle(o, (int(X) - bo, int(yh + v) - bo), (int(X) + hw + bo, int(yh + v) + hh + bo), s.brown, -1)
                cv2.rectangle(o, (int(X) - bo // 2, int(yh + v) - bo // 2), (int(X) + hw + bo // 2, int(yh + v) + hh + bo // 2), s.yellow, max(1, bo // 3))
                cv2.rectangle(o, (int(X) - int(g), ry - int(0.02 * H)), (int(X), ry - int(0.008 * H)), s.brown, -1)
            paste(o, q, np.full(q.shape[:2], 255, np.uint8), int(X), int(yh + v))
            if z < 0.999:
                r = 0.055 * H
                for fx in (0.14, 0.30, 0.70, 0.86):
                    c = (X + hw * fx, ry + r * 0.35)
                    cv2.circle(o, (int(c[0] * 8), int(c[1] * 8)), int(r * 8), s.brown, -1, cv2.LINE_AA, 3)
                    cv2.circle(o, (int(c[0] * 8), int(c[1] * 8)), int(r * 0.74 * 8), s.red, -1, cv2.LINE_AA, 3)
                    for j in range(4):
                        an = X / r + j * math.pi / 4
                        cv2.line(
                            o,
                            *[(int((c[0] + e * r * 0.74 * math.cos(an)) * 8), int((c[1] + e * r * 0.74 * math.sin(an)) * 8)) for e in (-1, 1)],
                            s.brown,
                            max(2, int(0.007 * H)),
                            cv2.LINE_AA,
                            3,
                        )
                    cv2.circle(o, (int(c[0] * 8), int(c[1] * 8)), int(r * 0.2 * 8), s.paper, -1, cv2.LINE_AA, 3)
        return o

    def rails(s, W, H):
        """the ground the train runs on: a flat of colour, ballast, sleepers and a rail (kept per size)"""
        if (type(s), W, H) in _RAILS:
            return _RAILS[type(s), W, H]
        o = s.flat(W, H, s.turquoise, 41).copy()
        y = int(H * 0.955)
        cv2.rectangle(o, (0, int(H * 0.93)), (W, H), (70, 110, 150), -1)
        for x in range(0, W, int(0.062 * W)):
            cv2.rectangle(o, (x, int(H * 0.955)), (x + int(0.028 * W), int(H * 0.985)), s.brown, -1)
        cv2.rectangle(o, (0, y - int(0.012 * H)), (W, y), (120, 120, 128), -1)
        _RAILS[type(s), W, H] = o
        return o
