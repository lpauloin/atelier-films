"""Full-frame photo views: the photo fills the screen and the camera moves slowly. Three ways of moving it.

    ClampedFrame      zoom, pan or tilt around the subject found by `photos.framing`; the zoom is capped so that no face
                      and no cut-out subject is cropped (the bright, stone, illuminated, ivory and lacquer styles)
    SoftCentreFrame   a push towards a centre softened towards the middle of the photo; a very wide photo is swept
                      from left to right instead (the white-page and parchment styles)
    WindowFrame       the camera is a rectangle travelling inside the photo, extracted with a bicubic filter; the
                      style says how the rectangle is computed and how the photo is reduced before (the paper,
                      brick and light-writing styles)
    LetterboxFrame    a push capped by the faces, shown between the bars of a very wide format; a panorama is swept with
                      its whole height between the bars; a tilt shows the whole height of a photo; the frame
                      breathes on the first beat of each bar (the dark epic theme)
    BannerFrame       a SoftCentreFrame graded by the look, with a banner of two words laid over it by the look
    SteppedFrame      the photo comes closer in steps, on the beat, never past the zoom that would cut a face (the bright
                      theme and those built on it)
    DriftFrame        a slow drift forward, backward, sideways or upward from the framing of `photos.framing`, the
                      photo always filling the frame; the amount is small enough never to cut a face (the bare theme)

A style subclasses one of them under its own name, keeps its `__init__` (the arguments of its montages) and its
`image`, which lays its label or its finish over `frame(t, d, W, H)`.

The moves themselves are plain functions, usable by any view: `clamped_move`, `soft_centre_move`, `clamp_window`,
`extract`, `drift` (and `drift_placement`, where a drift puts the photo: to follow a point of it on screen).
"""

import math

import cv2
import numpy as np

from atelier.compose import easing
from atelier.core import engine
from atelier.core.engine import smooth, ease_out
from atelier.core import photos
from atelier.core.photos import framing, center, photo, view


# ---------------------------------------------------------------- zoom, pan, tilt capped by the faces
def clamped_move(n, aspect, u, z, anchor=None, pan=None, tilt=None, both=False, zoom_in_move=False, anchor_zoom=9.0):
    """Centre and zoom of the camera at progress u (0 -> 1) on photo `n` of proportion `aspect`; -> (cx, cy, zoom).

    z        (start, end) zoom; it is capped by the largest zoom that crops no face (`photos.framing`)
    anchor    (cx, cy) forces the centre; the cap then becomes `anchor_zoom` (math.inf: no cap)
    pan      (x0, x1): the centre travels sideways; tilt = (y0, y1): it travels up or down
    both     False: a pan hides a tilt given with it; True: the two combine (a diagonal move)
    zoom_in_move   False: during a pan or a tilt the zoom stays at its start value; True: it goes on
    The zoom returned may be below 1 when z asks for it: the caller shows max(1, zoom), the photo always fills the frame.
    """
    cx, cy, zm = framing(n, aspect)
    if anchor:
        cx, cy = anchor
        zm = anchor_zoom
    zoom = min(z[0] + (z[1] - z[0]) * u, max(1.0, zm))
    moving = False
    if pan:
        cx, moving = pan[0] + (pan[1] - pan[0]) * smooth(u), True
    if tilt and (both or not pan):
        cy, moving = tilt[0] + (tilt[1] - tilt[0]) * smooth(u), True
    if moving and not zoom_in_move:
        zoom = z[0]
    return cx, cy, zoom


class ClampedFrame:
    """Full-frame photo that moves forward, sideways (pan) or up and down (tilt), framed on its subject without cropping a face.

    The instance holds n, z = (start, end) zoom, anchor, pan, tilt. A style may change:
    read_factor   the photo is read at this many times the long side of the frame
    both, zoom_in_move, anchor_zoom   see `clamped_move`
    from_zero     True: a negative time counts as the start of the shot
    read(L)       the photo at long side L (its own graded reading)
    check(w, h, W, H, cx, cy, zoom)   called with each framing: the place of a face guard
    """

    read_factor = 1.5
    both = False
    zoom_in_move = False
    anchor_zoom = 9.0
    from_zero = False

    def read(s, L):
        return photo(s.n, L)

    def check(s, w, h, W, H, cx, cy, zoom):
        pass

    def framing(s, u, w, h):
        """(cx, cy, zoom) at progress u for the photo read at w x h; the zoom is at least 1"""
        cx, cy, zoom = clamped_move(s.n, w / h, u, s.z, s.anchor, s.pan, s.tilt, s.both, s.zoom_in_move, s.anchor_zoom)
        return cx, cy, max(1.0, zoom)

    def frame(s, t, d, W, H):
        """the bare photo, t seconds into a shot of d seconds"""
        a = s.read(int(max(W, H) * s.read_factor))
        u = min(1.0, max(0.0, t / max(d, 0.1))) if s.from_zero else min(1.0, t / max(d, 0.1))
        h, w = a.shape[:2]
        cx, cy, zoom = clamped_move(s.n, w / h, u, s.z, s.anchor, s.pan, s.tilt, s.both, s.zoom_in_move, s.anchor_zoom)
        s.check(w, h, W, H, cx, cy, zoom)
        return view(a, W, H, cx, cy, max(1.0, zoom))

    def image(s, t, d, W, H, under=None):
        return s.frame(t, d, W, H)


# ---------------------------------------------------------------- soft centre
def soft_centre_move(a, n, t, u, W, H, z, anchor=None, pan=None, soften=0.7, wide=2.3, sweep=(0.22, 0.78), settle=0.012):
    """The frame W x H cut in the photo `a` (name `n`) at time t, progress u.

    The camera pushes from zoom z[0] to z[1] towards the subject, whose centre (`anchor`, or `photos.center`) is
    brought `soften` of the way from the middle of the photo; a small extra zoom `settle` comes in during the first
    0.8 s. A photo wider than `wide` times its height, or any photo given pan = (x0, x1), is swept sideways instead
    (`sweep` by default), at zoom 1.
    """
    cx, cy = anchor or center(n)
    h, w = a.shape[:2]
    if pan or (pan is None and w / h > wide):
        p0, p1 = pan or sweep
        return view(a, W, H, p0 + (p1 - p0) * smooth(u), cy, 1.0)
    return view(a, W, H, 0.5 + (cx - 0.5) * soften, 0.5 + (cy - 0.5) * soften, z[0] + (z[1] - z[0]) * u + settle * ease_out(t / 0.8, 3))


class SoftCentreFrame:
    """Full-frame photo, slow move towards its subject; a very wide photo is swept sideways. The instance holds n, z, anchor, pan."""

    def frame(s, t, d, W, H):
        """the bare photo, t seconds into a shot of d seconds"""
        a = photo(s.n, int(W * 1.5))
        return soft_centre_move(a, s.n, t, min(1.0, t / max(d, 0.1)), W, H, s.z, s.anchor, s.pan)

    def image(s, t, d, W, H, under=None):
        return s.frame(t, d, W, H)


# ---------------------------------------------------------------- a window travelling inside the photo
def clamp_window(cx, cy, w, h, lim=(0, 0, 1, 1)):
    """The rectangle w x h centred on (cx, cy), pushed back inside `lim` = (x0, y0, x1, y1); -> (x, y, w, h), all as fractions of the photo."""
    return min(max(cx - w / 2, lim[0]), lim[2] - w), min(max(cy - h / 2, lim[1]), lim[3] - h), w, h


def scale_of(a, window, W):
    """Enlargement needed to show the `window` of image `a` on W pixels: below 1 the image is too large and should be reduced first."""
    return W / (window[2] * a.shape[1])


def extract(a, window, W, H):
    """The `window` = (x, y, w, h), fractions of image `a`, as a W x H frame (bicubic; the edge is repeated beyond the image)."""
    x, y, w, h = window
    k = W / (w * a.shape[1])
    return cv2.warpAffine(
        a, np.float32([[k, 0, -x * a.shape[1] * k], [0, k, -y * a.shape[0] * k]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


class WindowFrame:
    """Full-frame photo seen through a rectangle that travels inside it. The shot starts and ends on a still image (`lead` seconds each).

    A style writes `bare(u, W, H)`, the bare frame at progress u (it chooses its window, its easing and how the photo is
    reduced beforehand: those three choices are visible), and `label(o, t, d)` that lays its place name; the instance
    holds `place` (nothing is laid when it is empty). from_zero = False hands `bare` a negative progress during the lead-in
    (a style whose easing clamps it itself).
    """

    lead = 0.25
    from_zero = True

    def bare(s, u, W, H):
        raise NotImplementedError

    def label(s, o, t, d):
        return o

    def image(s, t, d, W, H, under=None):
        o = s.bare((max(0.0, t - s.lead) if s.from_zero else t - s.lead) / max(0.1, d - 2 * s.lead), W, H)
        return s.label(o, t, d) if s.place else o


# ---------------------------------------------------------------- slow drift
def drift_placement(n, w, h, u, W, H, direction="forward", cy=None, strength=1.0):
    """Where a slow drift puts the photo `n` (w x h pixels) in the frame W x H at progress u: -> (scale, tx, ty), a photo pixel (x, y) being drawn at (x * scale + tx, y * scale + ty).

    direction     "forward" / "back": the camera moves forward / backward (zoom up to 9 %, less when a face is near the
             edge); "right" / "left": it slides sideways; "rise": it rises. Sideways and upward moves are made at
             a fixed zoom (up to 7 %).
    cy       forces the height of the centre (fraction of the photo); strength scales the amount of movement
    """
    cx, cy0, zm = photos.framing(n, w / h)  # read at call time: a montage may replace it
    cy = cy if cy is not None else cy0
    forward = direction in ("forward", "back")
    z1 = min(1.09, max(1.0, zm)) if forward else min(1.07, max(1.0, zm))
    k = (z1 - 1) * strength
    z = 1.002 + k * (u if direction != "back" else 1 - u) if forward else 1.002 + k
    S = max(W / w, H / h) * z
    mx, my = S * w - W, S * h - H
    fx, fy = np.clip((cx * S * w - W / 2) / max(mx, 1e-6), 0, 1), np.clip((cy * S * h - H / 2) / max(my, 1e-6), 0, 1)
    q = (u - 0.5) * strength
    if direction == "right":
        fx = 0.5 + q
    if direction == "left":
        fx = 0.5 - q
    if direction == "rise":
        fy = np.clip(fy - q * 0.5, 0, 1)
    return S, -fx * mx, -fy * my


def drift(a, n, u, W, H, direction="forward", cy=None, strength=1.0):
    """The frame W x H cut in the photo `a` (name `n`) at progress u (0 -> 1) of a slow drift; see `drift_placement` for the moves."""
    S, tx, ty = drift_placement(n, a.shape[1], a.shape[0], u, W, H, direction, cy, strength)
    return cv2.warpAffine(
        a, np.float32([[S, 0, tx], [0, S, ty]]), (W, H), flags=cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


class DriftFrame:
    """Full-frame photo; the camera drifts without ever cutting a face. direction: forward, back, left, right, rise (see `drift`)."""

    read_factor = 1.35  # the photo is read at this many times the width of the frame,
    read_max = 4896  # never beyond this width

    def __init__(s, n, direction="forward", cy=None, strength=1.0):
        s.n, s.direction, s.cy, s.strength = n, direction, cy, strength

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        a = photos.photo(s.n, min(s.read_max, int(W * s.read_factor)))  # read at call time: `transitions.depth` swaps it for the depth map
        return drift(a, s.n, min(1.0, t / d), W, H, s.direction, s.cy, s.strength)


# ---------------------------------------------------------------- closer in steps
def stepped_move(n, aspect, t, step, every=2, notches=(1.0, 1.16, 1.36), lead=0.25):
    """Centre and zoom t seconds into a shot that comes closer in steps; -> (cx, cy, zoom).

    A span lasts `every` beats of `step` seconds; `notches` are the zooms of the steps, capped by the largest zoom that crops
    no face. The centre goes from the middle of the photo to its subject as the zoom grows, and each span breathes
    forward a little.
    """
    cx, cy, zm = framing(n, aspect)
    span = step * every
    i = min(len(notches) - 1, int(max(0.0, t - lead) / span))
    u = (max(0.0, t - lead) - i * span) / span
    z = min(notches[i], max(1.0, zm))
    k = (z - 1) / max(0.01, notches[-1] - 1)
    return 0.5 + (cx - 0.5) * min(1.0, k * 1.5), 0.5 + (cy - 0.5) * min(1.0, k * 1.5), z * (1 + 0.025 * min(1.5, u))


class SteppedFrame:
    """The photo comes closer in steps, in time with the music (wide shot, then closer, then on the subject) without ever cutting a face.

    step = seconds of a beat, every = beats per span, notches = the zooms. The look: `finish(a)`, `caption(o, t, d)`.
    """

    def __init__(s, n, step=0.56, every=2, notches=(1.0, 1.16, 1.36), place=None):
        s.n, s.step, s.every, s.notches, s.place, s.said, s.top = n, step, every, notches, place, None, False

    def finish(s, a):
        return a

    def caption(s, o, t, d):
        return o

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        a = photo(s.n, int(max(W, H) * 1.5))
        h, w = a.shape[:2]
        cx, cy, z = stepped_move(s.n, w / h, t, s.step, s.every, s.notches)
        return s.caption(s.finish(view(a, W, H, cx, cy, z)), t, d)


# ---------------------------------------------------------------- soft centre, graded, under a banner
class BannerFrame(SoftCentreFrame):
    """A SoftCentreFrame that the look grades (`finish`) and titles: banner_text = (big, small), a big and a small text that the
    look lays on its own band (`banner(o, t, d, W, H) -> o`, called only when there is a banner_text)."""

    z = (1.0, 1.07)

    def __init__(s, n, z=None, banner_text=None, anchor=None, pan=None):
        s.n, s.z, s.banner_text, s.anchor, s.pan = n, z or type(s).z, banner_text, anchor, pan

    def finish(s, a):
        return a

    def banner(s, o, t, d, W, H):
        return o

    def image(s, t, d, W, H, under=None):
        o = s.finish(s.frame(t, d, W, H))
        return s.banner(o, t, d, W, H) if s.banner_text else o


# ---------------------------------------------------------------- between the bars of a wide format, breathing on the beat
def bar_height(W, H):
    """Height in pixels of each black bar that `engine.BANDS` (the aspect of the film) leaves on a 16:9 frame; 0 on any other frame."""
    return int((H - W / engine.BANDS) / 2) if abs(W / H - 16 / 9) < 0.02 else 0


def letterbox_move(a, n, t, u, W, H, z, anchor=None, pan=None, tilt=None, punch=0.0, wide=2.6, sweep=(0.25, 0.75)):
    """The frame W x H cut in the photo `a` (name `n`) at time t, progress u, for a film shown between bars.

    tilt = (y0, y1): the whole width, travelled vertically. pan = (x0, x1), or a photo wider than `wide` times its
    height (then `sweep`): crossed sideways, its whole height fitting between the bars. Otherwise a push from zoom
    z[0] to z[1] on the subject (`anchor` or `photos.framing`), capped by the zoom that would crop a face, with a small
    settling zoom during the first 0.8 s and `punch` (see `easing.beat_punch`) added to it.
    """
    h, w = a.shape[:2]
    cx, cy, zm = framing(n, w / h)
    my = bar_height(W, H)
    if anchor:
        cx, cy = anchor
        zm = 9.0
    if tilt:
        return view(a, W, H, 0.5, tilt[0] + (tilt[1] - tilt[0]) * smooth(u), 1.0, max(0, my - 3))
    if pan or (pan is None and w / h > wide):
        p0, p1 = pan or sweep
        return view(a, W, H, p0 + (p1 - p0) * smooth(u), 0.5, (1 - 2 * my / H) * 1.012 if my else 1.02, max(0, my - 3))
    zoom = z[0] + (z[1] - z[0]) * u + 0.012 * ease_out(t / 0.8, 3) + 0.010 * punch
    return view(a, W, H, cx, cy, max(1.0, min(zoom, zm)), my)


class LetterboxFrame:
    """Full-frame photo that moves forward slowly between the bars of a wide format, breathing with the music.

    step = duration of one beat (the punch on the beats); bloom = strength of a glint (`engine.bloom`); rays = (x, y) the
    source of light rays (`engine.rays`); said, place, top, k and tight are for the look: `finish(o)` grades the frame,
    `caption(o, t, d)` writes on it.
    """

    def __init__(s, n, z=(1.0, 1.07), said=None, place=None, anchor=None, pan=None, k=1.0, step=None, bloom=0.0, tight=0.7, rays=None, top=False, tilt=None):
        s.top = top
        s.tilt = tilt
        s.n, s.z, s.said, s.place, s.anchor, s.pan, s.k, s.step, s.bloom, s.tight, s.ray = n, z, said, place, anchor, pan, k, step, bloom, tight, rays

    def finish(s, o):
        return o

    def caption(s, o, t, d):
        return o

    def punch(s, t):
        return easing.beat_punch(t, s.step)

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        a = photo(s.n, int(max(W, H) * 1.5))
        b = s.punch(t)
        o = s.finish(letterbox_move(a, s.n, t, min(1.0, t / max(d, 0.1)), W, H, s.z, s.anchor, s.pan, s.tilt, b))
        if s.bloom:
            o = engine.bloom(o, s.bloom * (0.55 + 0.45 * math.sin(t * 2.2) ** 2))
        if s.ray:
            o = engine.rays(o, s.ray[0], s.ray[1], 0.55 * smooth(t / 1.5), t)
        if b > 0.02:
            o = cv2.convertScaleAbs(o, alpha=1 + 0.05 * b)
        return s.caption(o, t, d)


# ---------------------------------------------------------------- the last photo
class FadingEnd:
    """Mixin for the last photo of a film: whatever the view shows fades to black over `crossfade` seconds, black 0.4 s before the end."""

    crossfade = 3.0

    def image(s, t, d, W, H, under=None):
        return cv2.convertScaleAbs(super().image(t, d, W, H), alpha=smooth((d - 0.4 - t) / s.crossfade))
