"""The stage of a view: what a staged view asks of the look that plays it, with plain defaults.

A staged view (prints standing on a backdrop, a photo keyboard, a cinema hall, a living photo…) is written once, here in
`atelier/views`, against a few questions that only a look can answer: how a photo is read (graded or not), how it is
framed, what lies behind the prints, what a print looks like, how it is laid down, what a flat of colour looks like,
where the look keeps its files, in which colours. `Staging` answers them all plainly; a theme answers them in its own
manner with a small mixin placed before the view:

    class _Poster:                      # in the theme
        def read(s, n, L): return ph(n, L)
        def backdrop(s, W, H, t, *a, **k): return soleil(W, H, t, *a, **k)
    class Standing(_Poster, staged_prints.StandingPrints): ...

Views count in beats: `step` is the duration of a beat, beat 0 falls `lead` seconds into the shot.

    Staging        the questions (methods) and the palette (attributes)
    PushIn         a full-frame photo pushed in slowly, framed by the look
    ClosingBars    the same, while black bands close on it to a cinema ratio
    load(f)        an image file read once (the registered poses of a living photo, a pinned frame)
"""

import functools
import os

import cv2
import numpy as np

from atelier.compose import array_cache, easing, paste
from atelier.core import photos
from atelier.core.engine import D, smooth
from atelier.views import burst

# the default palette (BGR): the colours of a 1960s painted poster
RED, ORANGE, YELLOW, TURQUOISE, CREAM, NIGHT, GREEN, BROWN = (
    (44, 66, 205),
    (58, 142, 232),
    (82, 192, 244),
    (150, 158, 72),
    (212, 236, 248),
    (52, 34, 28),
    (92, 128, 62),
    (36, 46, 84),
)


@functools.lru_cache(12)
def load(f):
    """the image file f, read once"""
    return cv2.imread(f)


class Staging:
    """What a staged view asks of its look; every method is a question a theme may answer differently."""

    lead = 0.25  # seconds into the shot at which beat 0 falls (the montage enters a shot that much early)
    red, orange, yellow, turquoise, paper, night, green, brown = RED, ORANGE, YELLOW, TURQUOISE, CREAM, NIGHT, GREEN, BROWN
    folder = "work/staged"  # where `cache_path` keeps files, inside the film

    def base(s, W, H):
        return None

    def beat(s, t):
        """the beat (a float) at time t of the shot"""
        return (t - s.lead) / s.step

    def read(s, n, L):
        """the photo `n` at long side L"""
        return photos.photo(n, L)

    def read_width(s, W):
        """the long side at which a photo is read to fill a frame W pixels wide"""
        return int(W * 1.5)

    def framing(s, n, w, h, W, H, anchor=None):
        """(cx, cy, largest zoom) of photo `n`, read at w x h, in a W x H frame; anchor = (cx, cy) forces the centre"""
        if anchor:
            return (*anchor, 9.0)
        return photos.framing(n, w / h)

    def show(s, a, W, H, cx, cy, z, n=None):
        """the image `a` (of photo `n`) filling W x H, centred on (cx, cy) at zoom z: the place of a face guard"""
        return photos.view(a, W, H, cx, cy, z)

    def check(s, n, cx, cy, z, W, H):
        """called with each framing of photo `n` at full frame: the place of a face guard"""

    def backdrop(s, W, H, t, tones=None, **options):
        """what lies behind the prints at time t; tones = the colours asked for (the first one, flat, here)"""
        o = np.empty((H, W, 3), np.uint8)
        o[:] = (tones or (s.night,))[0]
        return o

    def flat(s, W, H, colour, seed):
        """a W x H flat of `colour`; `seed` lets a look paint each flat differently"""
        return np.full((H, W, 3), colour, np.uint8)

    def print_of(s, n, hp, wp=None):
        """the whole photo `n` as a print hp pixels high with a paper border; wp: cropped to that width around its subject"""
        a = s.read(n, max(1400, int(hp * 1.6)))
        if wp:
            cx, cy, _ = s.framing(n, a.shape[1], a.shape[0], wp, hp)
            a = s.show(a, wp, hp, cx, cy, 1.0, n)
        else:
            a = cv2.resize(a, (max(2, round(a.shape[1] * hp / a.shape[0])), hp), interpolation=cv2.INTER_AREA)
        return paste.with_border(a, max(3, int(hp * 0.018)), s.paper)

    def lay(s, o, a, cx, cy, ang=0.0, k=1.0, shadow=0.45):
        """the print `a` laid on `o`, centred on (cx, cy), turned by `ang` degrees, at scale k, with its shadow"""
        return paste.lay_card(o, a, cx, cy, ang, k, shadow)

    def picture(s, name, W, H):
        """the visual `name` of the film (visuals/<name>.png) at W x H"""
        return cv2.resize(cv2.imread(f"{D}/visuals/{name}.png"), (W, H), interpolation=cv2.INTER_CUBIC)

    def cache_path(s, name):
        """where the file `name` computed by a view is kept"""
        os.makedirs(f"{D}/{s.folder}", exist_ok=True)
        return f"{D}/{s.folder}/{name}"

    def aligned(s, ns, L, **options):
        """the files of the photos `ns`, read at long side L, registered on the first one (`burst.keep_what_moved`), computed once"""
        F = [s.cache_path(f"poses_{array_cache.key(tuple(ns), L, sorted(options.items()))}_{i}.png") for i in range(len(ns))]
        if not all(os.path.exists(f) for f in F):
            burst.keep_what_moved([s.read(n, L) for n in ns], F, **options)
        return F

    def push(s, n, t, d, W, H, z=(1.0, 1.05), anchor=None, pan=None):
        """the photo `n` at full frame, pushed in from zoom z[0] to z[1] (never beyond what its faces allow), or panned between the two points of `pan`"""
        a = s.read(n, s.read_width(W))
        u = min(1.0, t / max(d, 0.1))
        cx, cy, zm = s.framing(n, a.shape[1], a.shape[0], W, H, anchor)
        if pan:
            cx, cy = (pan[0][i] + (pan[1][i] - pan[0][i]) * smooth(u) for i in (0, 1))
            zm = 9
        return s.show(a, W, H, cx, cy, max(1.0, min(z[0] + (z[1] - z[0]) * u, zm)), n)


class PushIn(Staging):
    """full-frame photo that moves forward slowly; z = (start, end), anchor = (cx, cy), pan = ((x0, y0), (x1, y1))"""

    def __init__(s, n, z=(1.0, 1.05), anchor=None, pan=None):
        s.n, s.ns, s.z, s.anchor, s.pan = n, [n], z, anchor, pan

    def image(s, t, d, W, H, under=None):
        return s.push(s.n, t, d, W, H, s.z, s.anchor, s.pan)


class ClosingBars(Staging):
    """the cinema format closes on the photo (black bands) during a slow push in. ferme = (first, last) beat of the closing; ratio = width / height that remains"""

    def __init__(s, n, step, anchor, z=(1.0, 1.08), closing=(0, 1.5), ratio=2.35):
        s.n, s.ns, s.step, s.a, s.z, s.f, s.r = n, [n], step, anchor, z, closing, ratio

    def image(s, t, d, W, H, under=None):
        b = s.beat(t)
        o = s.push(s.n, t, d, W, H, s.z, s.a).copy()
        h = int((H - W / s.r) / 2 * easing.between(*s.f, b))
        o[:h] = 0
        o[H - h :] = 0
        return o
