"""The screen divided into panels that move on the beats: a partition pushed back and forth between the two halves of one photo, a keyboard whose keys are photos."""

import math

import cv2
import numpy as np

from atelier.core.engine import ease_out
from atelier.core.photos import IDX
from atelier.views import shaken, staging


class PushedPartition(staging.Staging):
    """shot/reverse shot inside a single photo: on each beat one gains ground and pushes the partition towards the other; at the end, the whole photo. g, d (left, right) = (x0, x1, cy) of each half; moves = positions of the partition on each beat; fin = beat at which the photo is revealed"""

    def __init__(s, n, step, g, d, moves=(0.5, 0.5, 0.5, 0.43, 0.47, 0.39, 0.37), end=7, turn=1.0):
        s.n, s.ns, s.step, s.g, s.d, s.c, s.end, s.turn = n, [n], step, g, d, moves, end, turn

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        if b >= s.end:
            a = s.push(s.n, t, d, W, H, (1.0, 1.04))
            return shaken.shake(a, (b - s.end) * s.step + 0.01, 0.016)
        a = s.read(s.n, s.read_width(W))
        k = int(max(0, b))
        f = ease_out((max(0, b) - k) * s.step / 0.22, 4)
        c0, c1 = s.c[max(0, min(k, len(s.c)) - 1)], s.c[min(k, len(s.c) - 1)]
        x = int(W * (c0 + (c1 - c0) * f))
        o = np.zeros((H, W, 3), np.uint8)
        h, w = a.shape[:2]

        def half_panel(x0, x1, cy, l, ref, border):
            q = (x1 - x0) * w
            z = ref / q
            M = np.float32(
                [
                    [z, 0, (l / 2 if border is None else border) - (x0 * w + (q / 2 if border is None else 0)) * z],
                    [0, z, H / 2 - np.clip(cy * h, H / 2 / z, h - H / 2 / z) * z],
                ]
            )
            return cv2.warpAffine(a, M, (max(1, l), H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        o[:, :x] = half_panel(*s.g, x, W * 0.5, x - W * 0.5)  # the first one moves back with the partition: his head stays whole
        fd = s.flat(W, H, s.orange, 44)
        e = int(0.012 * W)
        u = ease_out((b - s.turn) * s.step / 0.25, 4) if b > s.turn else 0
        X = int(W - (W - x) * u)
        o[:, x:] = fd[:, x:]
        if X < W:
            o[:, X:] = half_panel(*s.d, W - X, W * (1 - min(s.c)), 0)  # the other one pushes the partition: his image moves forward with it
        cv2.rectangle(o, (x - e, 0), (x + e, H), s.paper, -1)
        cv2.rectangle(o, (x - e // 3, 0), (x + e // 3, H), s.red, -1)
        return o


class PhotoKeyboard(staging.Staging):
    """the screen is a keyboard: each white key carries a photo, it goes down on its note and changes photo. touches = [[names…] per key]; notes = [(beat, key)]"""

    BLACK = {1, 2, 4, 5, 6}  # the white keys of an octave that have a black key on their left

    def __init__(s, touches, step, notes, black=0.34, head=0.60):
        s.to, s.step, s.no, s.nr, s.te = touches, step, notes, black, head
        s.ns = [n for x in touches for n in x]

    def key(s, n, w, h, head):
        """the picture of one key, kept for the shot"""
        kept = s.__dict__.setdefault("_kept", {})
        if (n, w, h, head) not in kept:
            kept[n, w, h, head] = key_picture(s.read, n, w, h, head)
        return kept[n, w, h, head]

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        n = len(s.to)
        w = W / n
        o = np.full((H, W, 3), (18, 14, 14), np.uint8)
        on = []
        for i, L in enumerate(s.to):
            js = [q for q, k in s.no if k == i and q <= b + 0.02]
            u = (b - js[-1]) * s.step if js else 9
            p = math.exp(-5 * max(0, u - 0.10)) if u < 1.2 else 0
            on.append(p)
            g = int(0.004 * W)
            x0, x1 = int(i * w) + g, int((i + 1) * w) - g
            dy = int(0.020 * H * p)
            im = s.key(L[max(0, len(js) - 1) % len(L) if js else 0], x1 - x0, H - int(0.055 * H), s.te).copy()
            if not js:
                im = cv2.addWeighted(im, 0.0, s.flat(im.shape[1], im.shape[0], s.paper, 50 + i), 1.0, 0)
            o[dy : dy + im.shape[0], x0:x1] = im
            y1 = dy + im.shape[0]
            cv2.rectangle(o, (x0, y1), (x1, min(H, y1 + int(0.055 * H) - dy - g)), tuple(int(v * (0.92 - 0.25 * p)) for v in s.paper), -1)
            if p > 0.05:
                sh = (np.linspace(1, 0, int(0.03 * W)) * 0.55 * p)[None, :, None]
                z = o[dy:y1, x0 : x0 + sh.shape[1]]
                z[:] = z * (1 - sh)
                z = o[dy:y1, x1 - sh.shape[1] : x1]
                z[:] = z * (1 - sh[:, ::-1])
        for i in range(1, n):
            if (i % 7) in s.BLACK:
                x = int(i * w)
                l = int(w * 0.27)
                hn = int(s.nr * H)
                cv2.rectangle(o, (x - l, 0), (x + l, hn + int(0.02 * H)), (10, 8, 8), -1)
                cv2.rectangle(o, (x - l + int(0.12 * l), 0), (x + l - int(0.12 * l), hn - int(0.02 * H)), (44, 38, 38), -1)
                cv2.rectangle(o, (x - l + int(0.22 * l), 0), (x - l + int(0.32 * l), hn - int(0.04 * H)), (96, 88, 86), -1)
        return o


def key_picture(read, n, w, h, head):
    """the photo `n` (read with `read(n, L)`) cropped to a key w x h: its largest face at the height `head` of the key, neither tiny nor cut"""
    a = read(n, 1500)
    H, W = a.shape[:2]
    v = IDX.get(n, {}).get("faces") or []
    b = max(v, key=lambda q: q[2] * q[3]) if v else (0.4, 0.3, 0.2, 0.15)
    k = max(h / H, w / W, 0.27 * w / (b[2] * W))
    k = min(k, 0.74 * w / (b[2] * W)) if v else k
    k = max(k, h / H, w / W)
    cx, cy = (b[0] + b[2] / 2) * W * k, (b[1] + b[3] / 2) * H * k
    x, y = np.clip(cx - w / 2, 0, W * k - w), np.clip(cy - h * head, 0, H * k - h)
    return cv2.warpAffine(
        a, np.float32([[k, 0, -x], [0, k, -y]]), (w, h), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
