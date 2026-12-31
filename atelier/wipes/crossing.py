"""Something passes in front of the lens and the image changes behind it: a dark wing, leaves, a rolling stone, a cord, a towed load, a grove."""

import functools
import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core import effects
from atelier.core.engine import smooth
from atelier.core.photos import paste
from atelier.wipes import through


def wing(A, B, e):
    """A black wing passes in front of the lens, from the top left to the bottom right."""
    H, W = A.shape[:2]
    x = np.linspace(0, 1, W, dtype=np.float32)[None]
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    c = x * 0.8 + y * 0.28
    p = smooth(e) * 1.5 - 0.2
    m = np.clip((p - c) / 0.03, 0, 1)
    dk = np.exp(-(((c - p) / 0.16) ** 2))[..., None]
    o = paste(A.copy(), B, (m * 255).astype(np.uint8), 0, 0)
    return (o * (1 - 0.96 * dk)).astype(np.uint8)


@functools.lru_cache(2)
def leaf_sprite(name, H):
    """The cut-out photo `name` (a leaf) one and a half frame heights tall, blurred sideways by its speed; -> (image, mask)."""
    a, m = effects.subject(name, 1600)
    k = H * 1.5 / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (a.shape[1], a.shape[0]))
    return cv2.blur(a, (int(H * 0.03) | 1, 1)), cv2.blur(m, (int(H * 0.03) | 1, 1))


def leaves(A, B, e, name=None):
    """Three real leaves (the cut-out photo `name`) cross the screen and carry the image away; without a leaf, a plain dissolve."""
    if not name:
        return through.crossfade(A, B, e)
    H, W = A.shape[:2]
    a, m = leaf_sprite(name, H)
    lw = a.shape[1]
    x = int(-lw * 1.2 + (W + lw * 2.4) * smooth(e))
    o = A.copy()
    c = max(0, min(W, x))
    o[:, :c] = B[:, :c]
    for dx, dy, f in ((-0.62, -0.30, False), (-0.20, -0.18, True), (0.22, -0.34, False)):
        paste(o, a[:, ::-1] if f else a, m[:, ::-1] if f else m, int(x + dx * lw - lw / 2), int(dy * H))
    return o


def _shift(c, dx, dy):
    return cv2.warpAffine(c, np.float32([[1, 0, dx], [0, 1, dy]]), (c.shape[1], c.shape[0]))


def millstone(R, stone, noise, marks=(70, 88, 104)):
    """A round stone door of radius R pixels, seen flat: tool marks in circles, a hole in the middle, a few `marks` that show it rolling.

    stone(w, h, seed, scale) -> the rock texture (float, BGR); noise(h, w, cell, seed) -> a noise field around 0.
    -> (image float32, alpha 0..1), both (2R + 8) pixels square.
    """
    D2 = 2 * R + 8
    p = stone(D2, D2, 17, R / 400).copy() * 0.88
    y, x = np.mgrid[0:D2, 0:D2].astype(np.float32)
    r = np.hypot(x - D2 / 2, y - D2 / 2)
    p *= (1 - 0.035 * np.sin(r / R * 60.0 + 6 * noise(D2, D2, max(4, R // 6), 71)) * (r < R * 0.96))[..., None]
    p *= (1 + 0.5 * noise(D2, D2, max(3, R // 14), 72) + 0.3 * noise(D2, D2, max(2, R // 50), 73))[..., None]  # circular tool marks
    p *= np.clip(1.05 - 0.30 * (r / R) ** 3, 0, 1.1)[..., None]
    p *= (1 - 0.75 * np.clip((R * 0.085 - r) / (R * 0.02) + 1, 0, 1))[..., None]  # the hole in the middle
    for k in range(5):  # a few marks to show that it is rolling
        an = k * 1.3 + 0.4
        cv2.circle(p, (int(D2 / 2 + R * 0.55 * math.cos(an)), int(D2 / 2 + R * 0.55 * math.sin(an))), int(R * 0.035), marks, -1, cv2.LINE_AA)
    al = np.clip((R - r) / 1.5, 0, 1)
    return np.clip(p, 0, 255), al


def rolling_disc(A, B, e, disc, radius=0.62):
    """A heavy disc rolls across the screen from the left, lit from the top left, with its shadow: behind it, B.

    disc(R) -> (image float32, alpha 0..1) of the disc of radius R pixels (see `millstone`); radius as a fraction of the height.
    """
    H, W = A.shape[:2]
    R = int(H * radius)
    p, al = disc(R)
    xc = -R + (W + 2 * R) * smooth(e)
    o = A.copy()
    c = int(max(0, min(W, xc)))
    o[:, :c] = B[:, :c]
    M = cv2.getRotationMatrix2D((p.shape[1] / 2, p.shape[0] / 2), -math.degrees(xc / R), 1.0)
    M[0, 2] += xc - p.shape[1] / 2
    M[1, 2] += H / 2 - p.shape[0] / 2
    pw = cv2.warpAffine(p, M, (W, H), flags=cv2.INTER_LINEAR)
    aw = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    pw *= np.clip(1.08 - 0.35 * ((x - xc) / R + (y - H / 2) / R * 0.8 + 0.2).clip(0, 2), 0.5, 1.1)[..., None]  # lit from the top left
    om = cv2.GaussianBlur(_shift(aw, H * 0.03, H * 0.02), (0, 0), H / 40)
    o = o.astype(np.float32) * (1 - 0.55 * om * (1 - aw))[..., None]
    return np.clip(o * (1 - aw[..., None]) + pw * aw[..., None], 0, 255).astype(np.uint8)


def cord_pass(A, B, e, cord, direction=1, radius=0.0092):
    """A cord crosses the image, undulating; behind it, the other photo. direction < 0: from right to left.

    cord(o, xc, r) -> o draws the cord along x = xc[y] with radius r pixels; radius as a fraction of the width.
    """
    if direction < 0:
        return cord_pass(A[:, ::-1], B[:, ::-1], e, cord, 1, radius)[:, ::-1].copy()
    H, W = A.shape[:2]
    q = easing.smootherstep(e) * 0.55 + 0.45 * e
    y = np.arange(H, dtype=np.float32) / H
    amp = 0.055 * W * math.sin(math.pi * min(1, max(0, e))) ** 0.5
    xc = -0.10 * W + 1.20 * W * q + amp * (np.sin(4.4 * y + 5.2 * e) + 0.35 * np.sin(9.5 * y - 4 * e + 1))
    x = np.arange(W, dtype=np.float32)[None]
    m = np.clip(xc[:, None] - x + 0.5, 0, 1)[..., None]
    o = np.clip(B * m + A * (1 - m), 0, 255).astype(np.uint8)
    return cord(o, xc, radius * W)


def towed(A, B, e, vehicle, edge=(251, 248, 245), links=((15, 184, 247), (216, 103, 20))):
    """A vehicle crosses the screen from right to left and tows B behind it, hitched by a chain of coloured links.

    vehicle(W) -> (image, mask) of the vehicle for a frame W pixels wide; edge = colour (BGR) of the rim of the towed
    image, links = the two alternating colours of the hitch.
    """
    H, W = A.shape[:2]
    p, m = vehicle(W)
    h, w = m.shape
    t = round(W * 0.07)
    u = e * e * (3 - 2 * e) * 0.55 + e * 0.45
    x = round(W * 1.02 - u * (W * 1.02 + w + t + 2))
    xb = x + w + t
    o = A.copy()
    b = max(4, round(W * 0.011))
    if xb < W:
        xi = max(0, xb)
        o[:, xi:] = B[:, xi - max(0, xb) :][:, : W - xi] if xb >= 0 else B
        if xb > -b:
            g = o[:, max(0, xb - b) : max(0, xb)]
            g[:] = edge
            g[:, -max(1, b // 5) :] = (g[:, -max(1, b // 5) :] * 0.75).astype(np.uint8)
            for y in range(0, H, b * 4):
                g[y : y + 1] = (g[y : y + 1] * 0.72).astype(np.uint8)
        if 0 < xb < W:
            s = np.linspace(0.62, 1, max(2, min(W - xb, round(W * 0.02))))
            o[:, xb : xb + len(s)] = (o[:, xb : xb + len(s)] * s[None, :, None]).astype(np.uint8)
    y0 = round(H * 0.955) - h
    ya = y0 + round(h * 0.80)
    for i in range(6):  # the hitch
        q = t / 6
        a, c = round(x + w - W * 0.006 + i * q), round(x + w - W * 0.006 + (i + 0.86) * q)
        if c > 0 and a < W:
            o[ya : ya + round(H * 0.018), max(0, a) : max(0, c)] = links[0] if i % 2 else links[1]
    if x < W:
        om = np.zeros((round(h * 0.16), w + 40), np.uint8)
        cv2.ellipse(om, (om.shape[1] // 2, om.shape[0] // 2), (w // 2 - 6, om.shape[0] // 4), 0, 0, 360, 150, -1)
        om = cv2.GaussianBlur(om, (0, 0), W * 0.005)
        paste(o, np.zeros((*om.shape, 3), np.uint8), om, x - 20, y0 + h - om.shape[0] // 2)
        paste(o, p, m, x, y0 + round(H * 0.003 * math.sin(e * 40)))
    return o


GROVE = (
    (0.72, 1.5, 0.5, 0.72, (-0.62, -0.40, -0.16, 0.10, 0.34, 0.60)),
    (1.0, 2.6, 2.5, 0.86, (-0.38, -0.23, -0.09, 0.04, 0.17, 0.33)),
    (1.5, 5.2, 9.0, 0.62, (-0.42, -0.055, 0.0, 0.055, 0.40)),
)  # per depth: parallax, height of a stalk (frame heights), blur (pixels at 720p), darkening, positions (frame widths)


def grove(A, B, e, stalk, lay, rows=GROVE, kinds=6):
    """A grove of tall stalks passes in front of the lens from right to left, on three depths; the image changes behind it.

    stalk(i, h, blur, dark) -> sprite number i (premultiplied alpha, float), h pixels tall; lay(o, sprite, cx, top) -> o
    lays it centred on column cx, starting `top` pixels down the sprite.
    """
    H, W = A.shape[:2]
    x = smooth(e) * 0.6 + e * 0.4
    o = A.astype(np.float32).copy()
    X = W * (1.75 - 2.5 * x)
    c = int(np.clip(X, 0, W))
    o[:, c:] = B[:, c:]
    for depth, hh, fl, so, pos in rows:
        for j, q in enumerate(pos):
            o = lay(
                o,
                stalk((j * 2 + int(hh)) % kinds, int(hh * H), fl * H / 720, so),
                X + q * (1 if depth < 1.2 or abs(q) < 0.1 else 1.6) * W + (x - 0.5) * -(depth - 1) * 1.6 * W * (depth < 1.2),
                int((hh - 1) * H * (0.2 + 0.13 * j)),
            )
    return np.clip(o, 0, 255).astype(np.uint8)


def needle_pull(A, B, e, needle, thread=(38, 30, 190), thickness=None, hem=(206, 226, 234), sheen=(70, 62, 235)):
    """Three needles cross the image from right to left and pull, at the end of their thread, a cloth that carries B.

    The threads run near the top and the bottom of the frame (a needle never passes over a face); the cloth puckers
    where it is pulled and relaxes as it arrives.
    needle(o, x, y, angle, length, lift, time) -> o draws one needle; thread, hem, sheen = colours (BGR) of the thread,
    of the edge of the cloth and of the light on the thread; thickness(t, k) -> the line thickness that keeps the
    proportion of t in a frame k times 720 pixels high (None: t itself).
    """
    ep = thickness or (lambda t, k: t)
    H, W = A.shape[:2]
    k = H / 720
    q = smooth(e) * 0.5 + e * 0.5
    X0 = W * 1.16 - q * W * 1.52
    ys = np.array((0.06, 0.175, 0.94)) * H
    offset = np.array((0.0, -46.0, 18.0)) * k
    Y = np.arange(H, dtype=np.float32)
    f = np.full(H, 1e9)
    for y, d in zip(ys, offset):
        f = np.minimum(f, d + 74 * k * (1 - np.exp(-np.abs(Y - y) / (62 * k))))
    border = (X0 + 60 * k + f).astype(np.float32)
    life = min(1.0, (1 - e) / 0.22)
    xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), Y)
    d = xx - border[:, None]
    pl = np.zeros((H, W), np.float32)
    crease = np.zeros((H, W), np.float32)
    for y, dd in zip(ys, offset):
        r = np.maximum(1, xx - (X0 + 60 * k + dd))
        th = np.arctan2(yy - y, r)
        g = np.exp(-r / (210 * k)) * np.exp(-((th / 0.85) ** 2))
        pl += np.cos(th * 15) * g
        crease += np.sin(th * 15) * g
    gl = max(0.0, X0 + 60 * k) * 0.22 * life
    im = cv2.remap(
        B,
        np.clip(xx - gl * np.exp(-np.maximum(0, d) / (500 * k)), 0, W - 1),
        np.clip(yy + crease * 9 * k * life, 0, H - 1),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    im *= (1 + 0.34 * pl * life)[..., None]
    im += (np.clip(pl - 0.35, 0, 1) * 46 * life)[..., None]
    hem_mask = np.clip(1 - np.abs(d - 7 * k) / (7 * k), 0, 1) * life
    im = _mix(im, np.array(hem, np.float32), hem_mask * 0.8)
    m = np.clip(d + 0.5, 0, 1)
    om = np.clip(1 + d / (26 * k), 0, 1) ** 2 * (d < 0) * 0.5
    o = A.astype(np.float32) * (1 - om)[..., None]
    o = np.clip(_mix(o, im, m), 0, 255).astype(np.uint8)
    for i, (y, dd) in enumerate(zip(ys, offset)):
        x = X0 + 60 * k + dd
        xa = x - 150 * k
        if x < -60 * k or xa - 100 * k > W:
            continue
        t = np.linspace(0, 1, 24)
        P = np.stack([x + 10 * k + (xa - x - 6 * k) * t, y + 7 * k * np.sin(t * math.pi * 2 + e * 9 + i) * (1 - t)], 1)
        pt = np.int32(P * 16)
        cv2.polylines(o, [pt + np.int32((4 * k * 16, 7 * k * 16))], False, (28, 26, 34), ep(2, k), cv2.LINE_AA, 4)
        cv2.polylines(o, [pt], False, tuple(int(v * 0.7) for v in thread), ep(3, k), cv2.LINE_AA, 4)
        cv2.polylines(o, [pt], False, sheen, ep(1, k), cv2.LINE_AA, 4)
        for j in (-2, -1, 0, 1, 2):
            cv2.line(
                o,
                (int(x + (9 + abs(j) * 5) * k), int(y + (j * 9 - 3) * k)),
                (int(x + (19 + abs(j) * 5) * k), int(y + (j * 9 + 3) * k)),
                thread,
                ep(3, k),
                cv2.LINE_AA,
            )
        o = needle(o, xa - 108 * k, y, math.pi, 112 * k, 7 * k, e * 1.4 + i * 0.3)
    return o


def _mix(A, B, m):
    m = m[..., None] if m.ndim == 2 else m
    return A * (1 - m) + B * m
