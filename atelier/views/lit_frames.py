"""Photos as lit frames passing in front of a moving night: a strip that streaks by and stops dead, shutters that freeze, round lanterns that rise.

lay_lit(o, a, x, y, w, h…)   the image laid in a rectangle, with a halo and a fillet of light around it
tile(n, w, h, c, z)          photo n cropped to w x h around c, zoom z (kept in memory)
any_tile(n, …, t)            the same for a photo or for a clip (anything with `clip_tile(t, w, h, c, z)`)
chain(chapters)              tells each of these views, after a straight cut, which view precedes it

LitFrames        what the three views share: the ground behind (`ground(W, H, x, seed)`, given by the theme) and the
                 previous view that melts into it
StreakingStrip   the photos pass in a streak and stop dead, each in turn, at the centre (real motion blur)
FreezingShutters vertical strips that come in from above and below, one after the other, and freeze
RisingLanterns   photos inside large round lanterns that rise from the bottom, stop, then fly away
"""

import functools
import math

import cv2
import numpy as np

from atelier.compose.easing import smootherstep
from atelier.core.photos import framing, photo
from atelier.framing import window
from atelier.views import clip_view, slow_push


def lay_lit(o, a, x, y, w, h, halo=1.0, glow=(255, 150, 50)):
    """Lays the image a in the rectangle (x, y, w, h) (real numbers) of the float frame o, in place, with a `glow` halo (BGR) and a fillet of light."""
    H, W = o.shape[:2]
    m = 0.05 * H
    x0, y0, x1, y1 = max(0, int(x - m)), max(0, int(y - m)), min(W, int(x + w + m)), min(H, int(y + h + m))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    X = np.arange(x0, x1, dtype=np.float32)[None] + 0.5
    Y = np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5
    d = np.maximum(np.maximum(x - X, X - x - w), np.maximum(y - Y, Y - y - h))
    r = o[y0:y1, x0:x1]
    r += np.where(d > 0, np.exp(-np.maximum(d, 0) / (0.014 * H)) * 0.55 * halo, 0)[..., None] * (255 - r) / 255 * np.float32(glow)
    q = cv2.warpAffine(
        a, np.float32([[w / a.shape[1], 0, x - x0], [0, h / a.shape[0], y - y0]]), (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    k = np.clip(0.5 - d, 0, 1)[..., None]
    r[:] = r * (1 - k) + q * k


@functools.lru_cache(40)
def tile(n, w, h, c, z):
    """Photo n cropped to w x h around the centre c (fractions), zoom z."""
    a = photo(n, 1600 if w < 1000 else round(w * 1.5))
    return slow_push.reduce_and_extract(a, clip_view.free_window(a, w / h, c, z), w, h)


def any_tile(n, w, h, c, z, t):
    """The tile of a photo (its name), framed on its subject when c is not given, or of a clip t seconds into it."""
    return tile(n, w, h, c or framing(n, window.aspect(n))[:2], z) if isinstance(n, str) else n.clip_tile(max(0, t), w, h, c, z)


class LitFrames:
    """Base of the views of this module. A theme gives `ground(W, H, x, seed)`: the night behind, float image, x = distance travelled in frame widths."""

    lead = 0.25

    def ground(s, W, H, x, seed):
        raise NotImplementedError

    def base(s, W, H):
        return None

    def over_previous(s, o, t):
        """the previous view (s.av, set by `chain`) stays behind and melts into the ground while the new frames arrive: never an empty background"""
        av = getattr(s, "av", None)
        k = 1 - smootherstep(t / 0.75)
        if av is None or k <= 0:
            return o
        v, du = av
        H, W = o.shape[:2]
        return o * (1 - k) + v.image(min(du + max(t, 0), du + 0.22), du + 0.5, W, H).astype(np.float32) * k


def chain(chapters):
    """To be called on the list of chapters: links every LitFrames view that follows a straight cut to the view that precedes it; -> the chapters."""
    for c in chapters:
        for a, b in zip(c.shots, c.shots[1:]):
            if isinstance(b.view, LitFrames) and b.tr == "cut":
                b.view.av = (a.view, a.beats * 0.6)
    return chapters


class StreakingStrip(LitFrames):
    """Film strip that streaks by: the photos pass in a streak and stop dead, each in turn, at the centre.

    ns = [(name, centre) or name]; step = seconds per photo; flight = duration of the streak; seed = seed of the ground;
    direction = -1: from the other side. Mixed formats (tall or wide).
    """

    def __init__(s, ns, step=1.8, flight=0.5, seed=1, direction=1):
        s.L = [(n, None) if isinstance(n, str) else n for n in ns]
        s.step, s.flight, s.g, s.direction = step, flight, seed, direction
        s.n = s.L[0][0]

    def image(s, t, d, W, H, under=None):
        t = t - s.lead
        R = [min(1.62, max(0.70, window.aspect(n))) for n, _ in s.L]
        hh = 0.84 * H
        ws = [r * hh for r in R]
        ec = 0.07 * W
        C = [0.0]
        for i in range(1, len(ws)):
            C.append(C[-1] + ws[i - 1] / 2 + ws[i] / 2 + ec)

        def ou(t):
            i = int(min(len(C) - 1, max(0, t // s.step)))
            r = t - i * s.step
            v = smootherstep((r - s.step + s.flight) / s.flight) if i < len(C) - 1 else 0
            de = 0.022 * W * (min(1, r / (s.step - s.flight)) - 0.5) if i < len(C) else 0
            f = 0.022 * W * -0.5
            a = C[i] + de
            b = C[min(i + 1, len(C) - 1)] + f
            e = (1 - smootherstep(t / 0.6)) * 1.1 * W if t < 0.6 else 0
            return a * (1 - v) + b * v - e

        x0, x1 = ou(t - 0.012), ou(t + 0.012)
        f = s.over_previous(s.ground(W, H, ou(t) / W * 0.35 * s.direction, s.g), t)
        o = f
        x = (x0 + x1) / 2
        for i, (nm, c) in enumerate(s.L):
            X = W / 2 + s.direction * (C[i] - x) - ws[i] / 2
            if X > W or X + ws[i] < 0:
                continue
            di = min(1, abs(C[i] - x) / (0.55 * W))
            q = 1 - 0.07 * di
            w, h = ws[i] * q, hh * q
            lay_lit(o, tile(nm, round(ws[i]), round(hh), c or framing(nm, window.aspect(nm))[:2], 1.0), X + (ws[i] - w) / 2, (H - h) / 2, w, h, 1 - 0.5 * di)
        k = int(abs(x1 - x0)) | 1
        o = cv2.blur(o, (k, 1), borderType=cv2.BORDER_REPLICATE) if k > 2 else o  # exact motion blur of a horizontal move
        return np.clip(o, 0, 255).astype(np.uint8)


class FreezingShutters(LitFrames):
    """Vertical strips (tall photos, or photos cropped to a tall format): they go up and down one after the other and freeze on the beat, then barely drift.

    ns = [name, clip, or (name or clip, centre, zoom)]; step = seconds between two strips.
    """

    def __init__(s, ns, step=0.28, seed=2):
        s.L = [(tuple(n) + (1.0,))[:3] if isinstance(n, (tuple, list)) else (n, None, 1.0) for n in ns]
        s.step, s.g = step, seed
        s.n = next((q[0] for q in s.L if isinstance(q[0], str)), None)

    def image(s, t, d, W, H, under=None):
        t = t - s.lead
        N = len(s.L)
        o = s.over_previous(s.ground(W, H, 0.03 * t, s.g), t)
        e = 0.022 * W
        w = (W - e * (N + 1)) / N
        h = H * 1.0 - 2 * e
        D_ = d - 2 * s.lead
        for i, (n, c, z) in enumerate(s.L):
            u = smootherstep((t - i * s.step + 0.1) / 0.6)
            k = 1 if i % 2 else -1
            y = e + k * (1 - u) * 1.15 * H + k * -0.012 * H * (t / D_ - 0.5)
            a = any_tile(n, round(w * 1.06), round(h * 1.06), c, z, t - i * s.step)
            m = 0.03 * math.sin(math.pi * min(1, max(0, t / D_)) / 2)
            hh_, ww_ = a.shape[:2]
            f = (m, m, 1 - 2 * m, 1 - 2 * m)
            if u > 0:
                x_, y_, w_, h_ = f
                b = cv2.warpAffine(a, np.float32([[1 / w_, 0, -x_ * ww_ / w_], [0, 1 / h_, -y_ * hh_ / h_]]), (ww_, hh_), flags=cv2.INTER_LINEAR)
                lay_lit(o, b, e + i * (w + e), y, w, h)
        return np.clip(o, 0, 255).astype(np.uint8)


class RisingLanterns(LitFrames):
    """Photos inside large round lanterns that rise from the bottom, stop, then fly away.

    ns = [(name or clip, centre of the subject, zoom)]; places = (x, y, radius) as fractions of the frame (P3 for three, P2 otherwise).
    """

    P3 = [(0.185, 0.42, 0.30), (0.50, 0.585, 0.30), (0.815, 0.41, 0.30)]
    P2 = [(0.275, 0.47, 0.385), (0.725, 0.53, 0.385)]
    halo = (255, 165, 60)  # around a lantern (BGR)
    rim = (255, 190, 90)  # its lit paper edge

    def __init__(s, ns, places=None, seed=3):
        s.L = ns
        s.pl = places or (s.P3 if len(ns) == 3 else s.P2)
        s.g = seed
        s.n = ns[0][0]

    def image(s, t, d, W, H, under=None):
        t = t - s.lead
        D_ = d - 2 * s.lead
        o = s.over_previous(s.ground(W, H, 0.05 * t, s.g), t)
        for i, ((n, c, z), (x, y, r)) in enumerate(zip(s.L, s.pl)):
            e = smootherstep((t - 0.16 * i + 0.50) / 0.95)
            f = smootherstep((t - D_ + 0.42 - 0.06 * i) / 0.85)
            Y = y + (1 - e) * 1.3 - f * 1.4 - 0.018 * (t / D_ - 0.5) + 0.006 * math.sin(1.3 * t + 2 * i)
            R = r * H * (1 + 0.03 * t / D_)
            X = x * W + 0.004 * W * math.sin(0.9 * t + i)
            q = round(2 * r * H * 1.04)
            if abs(Y - 0.5) > 1.1:
                continue
            a = any_tile(n, q, q, c, z, t - 0.22 * i)
            m = 1.5 * R
            x0, y0, x1, y1 = max(0, int(X - m)), max(0, int(Y * H - m)), min(W, int(X + m)), min(H, int(Y * H + m))
            if x1 <= x0 or y1 <= y0:
                continue
            xx = (np.arange(x0, x1, dtype=np.float32)[None] + 0.5 - X) / R
            yy = (np.arange(y0, y1, dtype=np.float32)[:, None] + 0.5 - Y * H) / R
            ra = np.sqrt(xx * xx + yy * yy)
            k = np.clip((1 - ra) * R + 0.5, 0, 1)[..., None]
            p = o[y0:y1, x0:x1]
            p += (np.where(ra > 1, np.exp(-(ra - 1) / 0.11) * 0.62, 0))[..., None] * (255 - p) / 255 * np.float32(s.halo)
            s2 = q / 2 / R
            b = cv2.warpAffine(
                a,
                np.float32([[1 / s2, 0, X - R - x0], [0, 1 / s2, Y * H - R - y0]]),
                (x1 - x0, y1 - y0),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ).astype(np.float32)
            bo = np.clip((ra - 0.90) / 0.10, 0, 1)[..., None] ** 2
            b = b * (1 - 0.75 * bo) + 0.75 * bo * np.float32(s.rim)
            p[:] = p * (1 - k) + b * k  # lit paper edge, the face stays intact
        return np.clip(o, 0, 255).astype(np.uint8)
