"""Photos shown whole, as paper prints laid or thrown on a blurred backdrop.

    backdrop(n, W, H, k, blur)     photo `n` blurred and darkened, to lay prints on
    bordered(n, hp, finish…)       photo `n` as a print hp pixels high, with its white border
    LaidPrints                     one to three prints set side by side, dropping one after the other
    ThrownPrints                   prints thrown on the table on the beat, the last one in the middle, larger
    PoppedPrints                   whole photos popping up as paper stickers on the ground of the look (see below)

A theme subclasses a view under its own name and gives the look through three methods: `finish(a)` grades a photo,
`caption(o, t, d)` lays the place name or the narration on the finished frame (the instance holds place, said, top for
it), `print_of(n, hp)` returns a print (a theme usually keeps them in a cache of its own).
"""

import functools

import cv2

from atelier.compose import paste, stickers
from atelier.core import engine
from atelier.core.engine import ease_out
from atelier.core.photos import photo, view
from atelier.framing import window


@functools.lru_cache(8)
def backdrop(n, W, H, k=0.62, blur=6):
    """Photo `n` filling W x H, blurred (`blur` = sigma at an eighth of the frame) and darkened to `k`."""
    a = view(photo(n, 1200), W // 8, H // 8, 0.5, 0.5, 1.15)
    a = cv2.GaussianBlur(a, (0, 0), blur)
    return cv2.convertScaleAbs(cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC), alpha=k)


def bordered(n, hp, finish=None, border=0.022, colour=(250, 250, 250)):
    """Photo `n` whole, hp pixels high, graded by `finish`, inside a plain border (`border` = fraction of hp, at least 4 pixels)."""
    a = photo(n, 2400)
    k = hp / a.shape[0]
    a = cv2.resize(a, (max(2, round(a.shape[1] * k)), hp), interpolation=cv2.INTER_AREA)
    return paste.with_border(finish(a) if finish else a, max(4, int(hp * border)), colour)


class _Prints:
    """what the two views share: the hooks of the look"""

    def finish(s, a):
        return a

    def caption(s, o, t, d):
        return o

    def print_of(s, n, hp):
        return bordered(n, hp, s.finish)

    def backdrop(s, n, W, H, k=0.62, blur=6):
        return backdrop(n, W, H, k, blur)

    def base(s, W, H):
        return None


class LaidPrints(_Prints):
    """One to three photos laid down like prints on their own blurred backdrop: for vertical photos, shown whole.

    ns = a photo or a list; background = the photo of the backdrop (the first by default); step = seconds between two prints;
    height = height of the prints when there are several (fraction of the frame); place, said, top go to `caption`
    (with a narration `said`, the prints leave room for it: at the top when `top`).
    """

    tilts = (2.2, -1.8, 1.4)  # degrees, one print after the other
    gap = 0.03  # between two prints, fraction of the width

    def __init__(s, ns, background=None, place=None, said=None, step=0.6, top=False, height=0.84):
        s.ns = [ns] if isinstance(ns, str) else list(ns)
        s.background, s.place, s.said, s.step, s.top, s.hh = background or s.ns[0], place, said, step, top, height

    def image(s, t, d, W, H, under=None):
        u = min(1.0, t / max(d, 0.1))
        n = len(s.ns)
        o = engine.zoomed(s.backdrop(s.background, W, H) if n > 1 else s.backdrop(s.background, W, H, 0.78, 2.2), 1.02 + 0.06 * u)
        hp = int(H * ((s.hh if n > 1 else 0.92) - (0.16 if s.said else 0)))
        T = [s.print_of(x, hp) for x in s.ns]
        tot = sum(a.shape[1] for a in T) + (n - 1) * W * s.gap
        k = min(1.0, W * 0.94 / tot)
        x = W / 2 - tot * k / 2
        for i, a in enumerate(T):
            e = ease_out((t - i * s.step) / 0.7, 4)
            h, w = a.shape[:2]
            if e > 0:
                ang = s.tilts[i % 3] * (1 if n > 1 else 0.6) + (1 - e) * 5
                z = k * (1.0 + 0.025 * u)
                M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, z)
                M[0, 2] += x + w * k / 2 - w / 2
                M[1, 2] += H * ((0.555 if s.top else 0.43) if s.said else 0.5) - h / 2 - (1 - e) * H * 0.9
                paste.paste_print(o, a, M, (H * 0.010, H * 0.016), H * 0.012, 0.5)
            x += (w + W * s.gap) * k
        return s.caption(o, t, d)


class ThrownPrints(_Prints):
    """Prints thrown on the table one after the other, in time with the music; the last one lands in the middle, larger.

    ns = the photos; background = the photo of the backdrop; step = seconds of a beat, every = beats between two prints.
    """

    # where each print lands: (x, y) of its centre as fractions of the frame, angle in degrees; the last two are the middle
    spots = [(0.25, 0.28, -7), (0.75, 0.29, 6), (0.26, 0.73, 5), (0.75, 0.72, -5), (0.50, 0.50, 2), (0.50, 0.50, -3)]

    def __init__(s, ns, background=None, step=0.56, every=2, place=None):
        s.ns, s.background, s.step, s.every, s.place, s.said, s.top = list(ns), background or ns[0], step, every, place, None, False

    def image(s, t, d, W, H, under=None):
        u = min(1.0, t / max(d, 0.1))
        o = engine.zoomed(s.backdrop(s.background, W, H, 0.50, 8), 1.02 + 0.05 * u)
        n = len(s.ns)
        pos = s.spots[: n - 1] + [s.spots[4 + (n % 2)]]
        for i, (x, (px, py, ang)) in enumerate(zip(s.ns, pos)):
            e = ease_out((t - i * s.step * s.every) / 0.45, 3)
            if e <= 0:
                continue
            last = i == n - 1
            up = window.upright(x)
            a = s.print_of(x, int(H * (0.56 if last else 0.50) * (0.9 if up else 1) * (1.25 if up and not last else 1)))
            h, w = a.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang + (1 - e) * 14 * (1 if i % 2 else -1), (1 + 0.55 * (1 - e)) * (1 + 0.02 * u))
            M[0, 2] += px * W - w / 2
            M[1, 2] += py * H - h / 2
            paste.paste_print(o, a, M, (H * 0.008, H * 0.014), H * 0.012, 0.5 * e, min(1.0, e * 1.6))
        return s.caption(o, t, d)


class PoppedPrints:
    """Photos shown WHOLE, like prints laid on the ground of the look (1 to 3 side by side, vertical or horizontal).

    They pop up one after the other, slightly askew, with the jerky motion of cut-out paper. ns = the photos; colour and k
    are for the look (colour of the ground, which frieze); step = seconds between two prints. The look writes
    `ground(W, H) -> o`, `size_of(n) -> (width, height)` of a photo, `print_of(n, hp) -> sticker` hp pixels high and
    `finish(o)`; its `colour` is the ground taken when none is given.
    """

    colour = None
    heights = (0.80, 0.74, 0.60)  # of one, two, three prints, fractions of the frame
    gap = 0.035  # between two prints, fraction of the width
    tilts = (-2.5, 2.0, -1.5)  # degrees

    def __init__(s, ns, colour=None, k=1, step=0.4):
        s.ns, s.colour, s.k, s.step = ns, s.colour if colour is None else colour, k, step

    def ground(s, W, H):
        raise NotImplementedError

    def size_of(s, n):
        raise NotImplementedError

    def print_of(s, n, hp):
        raise NotImplementedError

    def finish(s, o):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        o = s.ground(W, H)
        n = len(s.ns)
        tq = stickers.jerky(t)
        ar = [s.size_of(x)[0] / s.size_of(x)[1] for x in s.ns]
        hp = s.heights[0] if n == 1 else s.heights[1] if n == 2 else s.heights[2]
        spacing = s.gap
        hp = min(hp, (0.95 - spacing * (n - 1)) * W / H / (sum(ar) * 1.06))
        lw = [a * hp * 1.06 * H / W for a in ar]
        x = 0.5 - (sum(lw) + spacing * (n - 1)) / 2
        for i, nm in enumerate(s.ns):
            cx = x + lw[i] / 2
            x += lw[i] + spacing
            if (tq - 0.05 - s.step * i) / 0.30 <= 0:
                continue
            st = s.print_of(nm, int(H * hp))
            grown = 1 + 0.025 * min(1.0, t / max(d, 0.1))
            o = stickers.pop_sticker(o, st, cx, 0.545, st[0].shape[0] / H, s.tilts[i % 3], t, 0.05, s.step * i, 0.30, (3, 8, i), 0.8, 0.45, grown)
        return s.finish(o)
