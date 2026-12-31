"""Full-frame photo and a very slow push: the camera is a window that travels inside the photo, from rest to rest.

Three views on `full_frame.WindowFrame`. They differ in how the window is computed, in the easing, and in how a photo much
larger than the frame is reduced before the bicubic extraction: three choices that show on screen, kept as they are.

    SlidingPush   16:9 window, zoom z[0] -> z[1] and a slide d; eases half as a smoothstep, half as a square (the push leaves
                  from a standstill); a photo shown below 75 % is first copied at 80 %           (paper and thread themes)
    CentredPush   window of the proportions of the frame, zoom only; 60 % linear, 40 % smoothstep; a photo shown below 70 %
                  is reduced in one step to 1.25 times the size shown                              (brick theme)
        PosedStill    the same window, still, on registered poses of one scene shown one after the other
    RestingPush   16:9 window inside an allowed area, zoom and drift; `easing.rest_to_rest`; a photo shown below 60 % is
                  reduced by quarters until the bicubic filter is enough                           (light-writing theme)
        PicturePush   the same camera on a picture file of visuals/ (a set, a drawing)
        LivingPush    the same camera on a burst of registered poses that melt into one another

A theme subclasses them under its own name and gives `label(o, t, d)`, its place name; the instance holds `place` and `corner`.

    cover_window(n, ap, z, c)             the window of proportions `ap` centred on the subject of photo n
    cut(n, W, H, z, c)                    that window as a W x H frame
    limited_window(n, z, c, d, e, ap, lim)   the 16:9 window inside the area `lim`, drifted by d * e
    reduce_and_extract(a, f, W, H)        the window f of image a, reduced by quarters first when it is far too large
    cut_at_ends(L, cls, margin)           the faces that a SlidingPush of the shots L cuts at its start or at its end
"""

import functools

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core.engine import D
from atelier.core.photos import framing, photo
from atelier.framing import face_guard, window
from atelier.views import full_frame


# ---------------------------------------------------------------- 16:9 window, zoom and slide
@functools.lru_cache(12)
def small_copy(n, W, k):
    """Photo n, read for a frame W wide, at 80 % (k, the scale that asked for it, is only part of the key)."""
    a = photo(n, round(W * 1.5 * max(1.0, window.aspect(n) * 9 / 16)))
    return cv2.resize(a, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)


class SlidingPush(full_frame.WindowFrame):
    """Full-frame 16:9 photo. z = start and end zoom, d = slide as a fraction of the width, c = centre (x, y) or None (faces)."""

    form = "print"  # the name this view goes by in the checking tools

    def __init__(s, n, z=(1.003, 1.055), d=(0, 0), c=None, place=None, corner="bl"):
        s.n, s.z, s.d, s.c, s.place, s.corner = n, z, d, c, place, corner
        s.form = type(s).form

    def view_window(s, z, e=0.0):
        """visible rectangle as a fraction of the photo"""
        ap = window.aspect(s.n)
        cx, cy = s.c or framing(s.n, ap)[:2]
        w = min(1.0, 16 / 9 / ap) / z
        h = min(1.0, ap * 9 / 16) / z
        return full_frame.clamp_window(cx + s.d[0] * e, cy + s.d[1] * e, w, h)

    def bare(s, u, W, H):
        a = photo(s.n, round(W * 1.5 * max(1.0, window.aspect(s.n) * 9 / 16)))
        u = min(1.0, max(0.0, u))
        e = 0.5 * u * u * (3 - 2 * u) + 0.5 * u * u
        f = s.view_window(s.z[0] + (s.z[1] - s.z[0]) * e, e)
        k = full_frame.scale_of(a, f, W)
        if k < 0.75:  # too large for a clean bicubic reduction: a copy at 80 % is kept
            a = small_copy(s.n, W, k)
        return full_frame.extract(a, f, W, H)


def cut_at_ends(L, cls=SlidingPush, margin=(0.30, 0.50, 0.20)):
    """Faces (hair included) cut at the start or at the end of the move of every `cls` view of the shots L.

    margin = hair margins (sides, top, bottom) in face sizes. -> [(photo, second of the shot, "start" or "end", face box,
    window)], boxes as fractions of the photo rounded to two decimals.
    """
    profile = face_guard.Profile(
        left=margin[0],
        top=margin[1],
        right=1 + margin[0],
        bottom=1 + margin[2],
        min_area=0.0006,
        strict_area=True,
        tol=(0.002, 0.002, 0.002, 0.002),
        clamp=True,
    )
    o = []
    for p in L:
        v = p.view
        if not isinstance(v, cls):
            continue
        for z, e in ((v.z[0], 0.0), (v.z[1], 1.0)):
            x, y, w, h = v.view_window(z, e)
            for b, _ in face_guard.cut_faces(v.n, (x, y, x + w, y + h), profile):
                o.append((v.n, round(p.t0), "start" if e == 0 else "end", [round(q, 2) for q in b[:4]], [round(q, 2) for q in (x, y, x + w, y + h)]))
    return o


# ---------------------------------------------------------------- window of the proportions of the frame, zoom only
def cover_window(n, ap=16 / 9, z=1.0, c=None):
    """Rectangle (x, y, w, h), as a fraction of photo n, of proportions `ap`, zoom z, centred on c or on the subject."""
    a = photo(n, 1600)
    r = a.shape[1] / a.shape[0]
    cx, cy = c or framing(n, r)[:2]
    w, h = min(1.0, ap / r) / z, min(1.0, r / ap) / z
    return full_frame.clamp_window(cx, cy, w, h)


def cut(n, W, H, z=1.0, c=None):
    """Photo n cropped to W x H around its subject (or c), zoom z."""
    a = photo(n, round(max(W * 1.6, H * 2.4)))
    f = cover_window(n, W / H, z, c)
    k = full_frame.scale_of(a, f, W)
    if k < 0.7:  # too large: reduced in one step to 1.25 times the size shown
        a = cv2.resize(a, None, fx=k * 1.25, fy=k * 1.25, interpolation=cv2.INTER_AREA)
    return full_frame.extract(a, f, W, H)


class CentredPush(full_frame.WindowFrame):
    """Full-frame photo, very slow move. z = zoom at start -> at end, c = centre, place = the place name given to `label`."""

    form = "full"

    def __init__(s, n, z=(1.0, 1.045), c=None, place=None, corner="bl"):
        s.n, s.z, s.c, s.place, s.corner = n, z, c, place, corner
        s.form = type(s).form

    def bare(s, u, W, H):
        u = min(1.0, max(0.0, u))
        return cut(s.n, W, H, s.z[0] + (s.z[1] - s.z[0]) * (0.6 * u + 0.4 * u * u * (3 - 2 * u)), s.c)


@functools.lru_cache(12)
def file_window(f, n, W, H, z, c):
    """The image file f (a registered pose of photo n) cropped to W x H like `cut(n, W, H, z, c)`, in one bicubic or area pass."""
    a = cv2.imread(f)
    x, y, w, h = cover_window(n, W / H, z, c)
    k = W / (w * a.shape[1])
    return cv2.warpAffine(
        a,
        np.float32([[k, 0, -x * a.shape[1] * k], [0, k, -y * a.shape[0] * k]]),
        (W, H),
        flags=cv2.INTER_AREA if k < 0.8 else cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


class PosedStill:
    """Living photo: registered poses of the same scene shown one after the other, the set does not move.

    ns = the photos of the scene; step = seconds per pose; pattern = the order in which the poses are shown (indices); z, c =
    zoom and centre of the framing; the other keyword arguments are kept in `k` for the theme. A theme gives `aligned()` ->
    the files of the registered poses, and `label(o, t)`, its place name.
    """

    def __init__(s, ns, step=0.8, pattern=None, z=1.0, c=None, place=None, corner="bl", **k):
        s.ns, s.step, s.g, s.z, s.c, s.place, s.corner, s.k = list(ns), step, pattern or list(range(len(ns))), z, c, place, corner, k
        s.n = ns[0]
        s.form = "living"

    def aligned(s):
        raise NotImplementedError

    def label(s, o, t):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        F = s.aligned()
        t0 = max(0.0, t - 0.25)
        i = min(int(t0 / s.step), len(s.g) - 1)
        q = (t0 - i * s.step) / 0.14
        f = lambda j: file_window(F[s.g[j]], s.n, W, H, s.z, s.c)  # noqa: E731
        o = f(i) if i == 0 or q >= 1 else cv2.addWeighted(f(i - 1), 1 - q, f(i), q, 0)
        return s.label(o, t0) if s.place else o


# ---------------------------------------------------------------- 16:9 window inside an allowed area, from rest to rest
def limited_window(n, z, c=None, d=(0, 0), e=0.0, ap=None, lim=(0.0, 0.0, 1.0, 1.0)):
    """Visible 16:9 rectangle, as a fraction of photo n (proportions `ap` when it is not a photo of the film); lim = allowed area.

    z = zoom; c = centre (the subject by default); d = drift as a fraction of the photo, of which the part e is done.
    """
    ap = ap or window.aspect(n)
    cx, cy = c or framing(n, ap)[:2]
    L, H = lim[2] - lim[0], lim[3] - lim[1]
    w = min(L, H * 16 / 9 / ap) / z
    h = w * ap * 9 / 16
    return full_frame.clamp_window(cx + d[0] * e, cy + d[1] * e, w, h, lim)


def reduce_and_extract(a, f, W, H):
    """The window f of image a as a W x H frame; an image far too large is reduced by quarters until the bicubic filter is enough."""
    while full_frame.scale_of(a, f, W) < 0.6:
        a = cv2.resize(a, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    return full_frame.extract(a, f, W, H)


@functools.lru_cache(8)
def prepared(n, L, k):
    """Photo n read at long side L, reduced by k when k < 1 (kept in memory)."""
    a = photo(n, L)
    return cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else a


class RestingPush(full_frame.WindowFrame):
    """z = zoom at start, at end; c = centre aimed at; d = drift (fraction of the photo); place = what `label` writes."""

    from_zero = False  # the easing clamps the progress itself

    def __init__(s, n, z=(1.003, 1.05), c=None, d=(0, 0), place=None, corner="bl", blue=False):
        s.n, s.z, s.c, s.d, s.place, s.corner, s.blue = n, z, c, d, place, corner, blue
        s.anchor = c or (0.5, 0.5)

    def read(s, L):
        """the photo at long side L (a theme may grade it: `blue`)"""
        return photo(s.n, L)

    def visible_window(s, u):
        e = easing.rest_to_rest(u)
        return limited_window(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e)

    def bare(s, u, W, H):
        f = s.visible_window(u)
        ap = window.aspect(s.n)
        L = round(W * 1.12 / min(s.visible_window(0)[2], s.visible_window(1)[2]) * max(1.0, 1 / ap))
        return reduce_and_extract(s.read(L), f, W, H)


class PicturePush(RestingPush):
    """A picture file of visuals/ (a set, a drawing) under the same slow camera. f = file name; `lim` = the area the camera may show."""

    lim = (0.0, 0.0, 1.0, 1.0)

    def __init__(s, f, z=(1.0, 1.08), c=(0.48, 0.47), d=(0, 0), place=None, corner="bl", blue=0.85):
        s.f, s.z, s.c, s.d, s.place, s.corner, s.blue = f, z, c, d, place, corner, blue
        s.n = f
        s.anchor = c

    def picture(s, L):
        """the picture at width L (a theme grades it and keeps it in memory)"""
        a = cv2.imread(f"{D}/visuals/{s.f}")
        return cv2.resize(a, (L, round(L * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_CUBIC if L > a.shape[1] else cv2.INTER_AREA)

    def visible_window(s, u):
        h, w = cv2.imread(f"{D}/visuals/{s.f}", cv2.IMREAD_REDUCED_COLOR_8).shape[:2]
        e = easing.rest_to_rest(u)
        return limited_window(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e, w / h, s.lim)

    def bare(s, u, W, H):
        return reduce_and_extract(s.picture(round(W * 1.2)), s.visible_window(u), W, H)


@functools.lru_cache(8)
def read_file(f):
    """the image file f (kept in memory)"""
    return cv2.imread(f)


class LivingPush(RestingPush):
    """Living burst: the poses of one scene, registered, melt into one another under the slow camera.

    ns = the photos of the burst; hold = seconds per pose, crossfade = duration of the passage from one pose to the next; zone =
    where to look for the common points; L = long side at which the poses are registered. A theme gives
    `registered(L)` -> (files of the registered poses, rectangle common to all, as fractions) and
    `blend(t, d)` -> (index of the pose shown, weight 0..1 of the next one).
    """

    def __init__(s, ns, z=(1.0, 1.04), c=None, d=(0, 0), hold=None, crossfade=0.55, zone=None, place=None, corner="bl", L=2048):
        super().__init__(ns[0], z, c, d, place, corner)
        s.ns, s.hold, s.crossfade, s.zone, s.L = list(ns), hold, crossfade, zone, L

    def registered(s, L):
        raise NotImplementedError

    def blend(s, t, d):
        raise NotImplementedError

    def visible_window(s, u):
        R = s.registered(s.L)[1]
        e = easing.rest_to_rest(u)
        return limited_window(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e, None, R)

    def image(s, t, d, W, H, under=None):
        F, R = s.registered(max(s.L, W))
        i, k = s.blend(t - s.lead, d - 2 * s.lead)
        a = read_file(F[i])
        e = easing.rest_to_rest((t - s.lead) / max(0.1, d - 2 * s.lead))
        f = limited_window(s.n, s.z[0] + (s.z[1] - s.z[0]) * e, s.c, s.d, e, a.shape[1] / a.shape[0], R)
        o = reduce_and_extract(a, f, W, H)
        if k > 0:
            o = cv2.addWeighted(o, 1 - k, reduce_and_extract(read_file(F[i + 1]), f, W, H), k, 0)
        return s.label(o, t, d) if s.place else o
