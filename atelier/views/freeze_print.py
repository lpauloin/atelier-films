"""Time stopped: a frame held, a burst that freezes at its peak, a video whose freeze frame becomes a paper print.

HeldFrame       the first frame of a view, held
FreezeBurst     a short run-up through the photos of a burst, then the peak arrives in a streak and freezes dead;
                specks of light stay suspended on the edges
FreezePrint     (mixin over a clip view) the video plays, then FREEZE FRAME: a burst of flash, the frame becomes a
                print that lands askew on a backdrop, with an optional caption; the look draws backdrop, border,
                caption and finish
"""

import math

import cv2
import numpy as np

from atelier.compose.easing import pop, smootherstep
from atelier.core.engine import ease_out


class HeldFrame:
    """First frame of a view, held: time stopped. v = a view with a bare frame `bare(u, W, H)`."""

    def __init__(s, v):
        s.v = v
        s.n = v.n

    def image(s, t, d, W, H, under=None):
        return s.v.bare(0.0, W, H)


class FreezeBurst:
    """Burst of laughter: a short run-up (before), then the peak arrives in a streak and freezes dead, for a second or more.

    summit = the photo of the peak; before = photos just before it, in the same burst (optional); run_up = seconds of
    run-up; c = centre of the framing; seed = seed of the specks of light, which stay suspended on the edges.
    The theme writes `still(n, c)`: the view (with `bare(u, W, H)`) that shows photo n without moving.
    """

    lead = 0.25
    specks = 16
    glow = (255, 205, 130)  # BGR: colour of the specks of light

    def still(s, n, c):
        raise NotImplementedError

    def __init__(s, summit, before=(), run_up=0.55, c=None, seed=1):
        s.v = s.still(summit, c)
        s.a = [s.still(n, c) for n in before]
        s.la, s.g = run_up, seed
        s.n = summit

    def bare(s, u, W, H):
        return s.v.bare(u, W, H)

    def image(s, t, d, W, H, under=None):
        u = max(0.0, t - s.lead)
        q = s.v.bare(0.0, W, H)

        def zo(a, z):  # enlarged z times around a point a little above the centre
            return (
                a if abs(z - 1) < 1e-4 else cv2.warpAffine(a, np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H * 0.42 * (1 - z)]]), (W, H), flags=cv2.INTER_LINEAR)
            )

        if s.a and u < s.la + 0.16:
            i = min(len(s.a) - 1, int(u / s.la * len(s.a)))
            b = zo(s.a[i].bare(0.0, W, H), 1.02 + 0.05 * u / s.la)
            k = smootherstep((u - s.la + 0.02) / 0.18)
            o = cv2.addWeighted(b, 1 - k, zo(q, 1.07 - 0.03 * k), k, 0)
        else:
            x = (u - (s.la if s.a else 0)) / 0.42
            o = zo(q, 1 + (0.045 if s.a else 0.075) * (1 - min(1.0, max(0.0, x))) ** 3)
        f = smootherstep((u - (s.la if s.a else 0.15)) / 0.4)
        r = np.random.default_rng(s.g)
        o = o.astype(np.float32)  # specks of light, stopped in mid-air, on the edges only
        for _ in range(s.specks):
            x = r.choice([r.uniform(0.01, 0.13), r.uniform(0.87, 0.99)]) * W
            y = r.uniform(0.03, 0.97) * H
            R = r.uniform(0.005, 0.016) * H
            x0, x1, y0, y1 = max(0, int(x - R - 2)), min(W, int(x + R + 3)), max(0, int(y - R - 2)), min(H, int(y + R + 3))
            yy, xx = np.mgrid[y0:y1, x0:x1]
            k = np.clip(R + 0.5 - np.hypot(xx - x, yy - y), 0, 1) * 0.42 * f
            z = o[y0:y1, x0:x1]
            z += k[..., None] * (np.float32(s.glow) - z * 0.35)
        return np.clip(o, 0, 255).astype(np.uint8)


class FreezePrint:
    """Mixin for a clip view: the video plays until `freeze` (seconds), then FREEZE FRAME: flash, the frame becomes a print that lands askew.

    The instance holds freeze, an (final angle of the print, degrees) and legend_text (caption, optional). The look writes:
    play(t, d, W, H)   the clip itself
    backdrop(W, H)     what the print lands on
    mount(a)           the frozen frame as a print (a sticker: an (image, …) tuple the look knows how to lay)
    lay(o, sticker, x, y, height, angle, shadow)   lays a sticker centred on (x, y), `height` as a fraction of the frame
    caption(H)         the caption as a sticker
    finish(o)          the look's finish of the whole frame
    """

    def play(s, t, d, W, H):
        raise NotImplementedError

    def backdrop(s, W, H):
        raise NotImplementedError

    def mount(s, a):
        raise NotImplementedError

    def lay(s, o, sticker, x, y, height, angle, shadow):
        raise NotImplementedError

    def caption(s, H):
        raise NotImplementedError

    def finish(s, o):
        return o

    def image(s, t, d, W, H, under=None):
        if t < s.freeze:
            return s.play(t, d, W, H)
        a = s.play(s.freeze, d, W, H)
        u = t - s.freeze
        e = ease_out(u / 0.4, 3)
        tq = math.floor(u * 12) / 12  # the print trembles on twelve steps a second while it lands
        o = s.backdrop(W, H)
        st = s.mount(a)
        o = s.lay(o, st, 0.5, 0.5 - 0.06 * e, (1 - 0.36 * e) * st[0].shape[0] / H, s.an * e + 1.5 * math.sin(tq * 9) * max(0.0, 1 - u / 0.8) * e, 0.45 * e)
        if s.legend_text and u > 0.3:
            tx = s.caption(H)
            o = s.lay(o, tx, 0.5, 0.845, tx[0].shape[0] / H * pop((u - 0.3) / 0.28), 0, 0)
        o = s.finish(o)
        f = max(0.0, 1 - u / 0.22)
        return cv2.addWeighted(o, 1 - 0.85 * f, np.full_like(o, 255), 0.85 * f, 0) if f > 0 else o
