"""Full-frame photo views: the photo fills the screen and the camera moves slowly. Three ways of moving it.

    ClampedFrame      zoom, pan or tilt around the subject found by `photos.framing`; the zoom is capped so that no face
                      and no cut-out subject is cropped (the bright, stone, miniature, ivory and lacquer styles)
    SoftCentreFrame   a push towards a centre softened towards the middle of the photo; a very wide photo is swept
                      from left to right instead (the white-page and parchment styles)
    WindowFrame       the camera is a rectangle travelling inside the photo, extracted with a bicubic filter; the
                      style says how the rectangle is computed and how the photo is reduced before (the paper,
                      brick and light-writing styles)

A style subclasses one of them under its own name, keeps its `__init__` (the arguments of its montages) and its
`image`, which lays its label or its finish over `frame(t, d, W, H)`.

The moves themselves are plain functions, usable by any view: `clamped_move`, `soft_centre_move`, `clamp_window`,
`extract`.
"""

import cv2
import numpy as np

from atelier.core.engine import lisse, sort
from atelier.core.photos import cadre, centre, photo, vue


# ---------------------------------------------------------------- zoom, pan, tilt capped by the faces
def clamped_move(n, aspect, u, z, ancre=None, pan=None, tilt=None, both=False, zoom_in_move=False, anchor_zoom=9.0):
    """Centre and zoom of the camera at progress u (0 -> 1) on photo `n` of proportion `aspect`; -> (cx, cy, zoom).

    z        (start, end) zoom; it is capped by the largest zoom that crops no face (`photos.framing`)
    ancre    (cx, cy) forces the centre; the cap then becomes `anchor_zoom` (math.inf: no cap)
    pan      (x0, x1): the centre travels sideways; tilt = (y0, y1): it travels up or down
    both     False: a pan hides a tilt given with it; True: the two combine (a diagonal move)
    zoom_in_move   False: during a pan or a tilt the zoom stays at its start value; True: it goes on
    The zoom returned may be below 1 when z asks for it: the caller shows max(1, zoom), the photo always fills the frame.
    """
    cx, cy, zm = cadre(n, aspect)
    if ancre:
        cx, cy = ancre
        zm = anchor_zoom
    zoom = min(z[0] + (z[1] - z[0]) * u, max(1.0, zm))
    moving = False
    if pan:
        cx, moving = pan[0] + (pan[1] - pan[0]) * lisse(u), True
    if tilt and (both or not pan):
        cy, moving = tilt[0] + (tilt[1] - tilt[0]) * lisse(u), True
    if moving and not zoom_in_move:
        zoom = z[0]
    return cx, cy, zoom


class ClampedFrame:
    """Full-frame photo that moves forward, sideways (pan) or up and down (tilt), framed on its subject without cropping a face.

    The instance holds n, z = (start, end) zoom, ancre, pan, tilt. A style may change:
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
        cx, cy, zoom = clamped_move(s.n, w / h, u, s.z, s.ancre, s.pan, s.tilt, s.both, s.zoom_in_move, s.anchor_zoom)
        return cx, cy, max(1.0, zoom)

    def frame(s, t, d, W, H):
        """the bare photo, t seconds into a shot of d seconds"""
        a = s.read(int(max(W, H) * s.read_factor))
        u = min(1.0, max(0.0, t / max(d, 0.1))) if s.from_zero else min(1.0, t / max(d, 0.1))
        h, w = a.shape[:2]
        cx, cy, zoom = clamped_move(s.n, w / h, u, s.z, s.ancre, s.pan, s.tilt, s.both, s.zoom_in_move, s.anchor_zoom)
        s.check(w, h, W, H, cx, cy, zoom)
        return vue(a, W, H, cx, cy, max(1.0, zoom))

    def image(s, t, d, W, H, dessous=None):
        return s.frame(t, d, W, H)


# ---------------------------------------------------------------- soft centre
def soft_centre_move(a, n, t, u, W, H, z, ancre=None, pan=None, soften=0.7, wide=2.3, sweep=(0.22, 0.78), settle=0.012):
    """The frame W x H cut in the photo `a` (name `n`) at time t, progress u.

    The camera pushes from zoom z[0] to z[1] towards the subject, whose centre (`ancre`, or `photos.center`) is
    brought `soften` of the way from the middle of the photo; a small extra zoom `settle` comes in during the first
    0.8 s. A photo wider than `wide` times its height, or any photo given pan = (x0, x1), is swept sideways instead
    (`sweep` by default), at zoom 1.
    """
    cx, cy = ancre or centre(n)
    h, w = a.shape[:2]
    if pan or (pan is None and w / h > wide):
        p0, p1 = pan or sweep
        return vue(a, W, H, p0 + (p1 - p0) * lisse(u), cy, 1.0)
    return vue(a, W, H, 0.5 + (cx - 0.5) * soften, 0.5 + (cy - 0.5) * soften, z[0] + (z[1] - z[0]) * u + settle * sort(t / 0.8, 3))


class SoftCentreFrame:
    """Full-frame photo, slow move towards its subject; a very wide photo is swept sideways. The instance holds n, z, ancre, pan."""

    def frame(s, t, d, W, H):
        """the bare photo, t seconds into a shot of d seconds"""
        a = photo(s.n, int(W * 1.5))
        return soft_centre_move(a, s.n, t, min(1.0, t / max(d, 0.1)), W, H, s.z, s.ancre, s.pan)

    def image(s, t, d, W, H, dessous=None):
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

    A style writes `nu(u, W, H)`, the bare frame at progress u (it chooses its window, its easing and how the photo is
    reduced beforehand: those three choices are visible), and `label(o, t, d)` that lays its place name; the instance
    holds `lieu` (nothing is laid when it is empty). from_zero = False hands `nu` a negative progress during the lead-in
    (a style whose easing clamps it itself).
    """

    lead = 0.25
    from_zero = True

    def nu(s, u, W, H):
        raise NotImplementedError

    def label(s, o, t, d):
        return o

    def image(s, t, d, W, H, dessous=None):
        o = s.nu((max(0.0, t - s.lead) if s.from_zero else t - s.lead) / max(0.1, d - 2 * s.lead), W, H)
        return s.label(o, t, d) if s.lieu else o
