"""Ember theme: a land of volcanoes, where everything is ember and basalt. Photos chained by the movement of the camera, fire and smoke between them.

Views: View, Sequence, TallScan, SideBySide, Wide (the plain views of the bare theme), Film (a video excerpt, full frame),
AnchoredSeries (photos held on one common point), NestedZoom (one fall through photos taken at longer and longer focal lengths),
CoolingSlabs (whole photos as slabs of basalt that cool), FaceTravel (a group photo travelled face by face), EmberMap and Route (the
country at night on its real relief, the route as a lava flow), LevelledMosaic (all the photos of the film draw one of them).
Transitions by name: "burn" (the paper burns), "ember_fade" (goes out like an ember), "smoke" and "ash" (a cloud takes the screen).
Transitions aimed at a point of the photos, for one cut: whip(angle), push(x, y, X, Y), light(x, y), water, same_photo, landmarks(pA, pB),
lens(name, contours); `lava(transition)` gives any of them the colours of fading lava.

Everything here lives in the functional modules (views/, wipes/, maps/, grading/); this module gives the look its names and registers
its transitions. The only texts are place names and true altitudes (`place`).
"""

import cv2
import numpy as np

from atelier.core import engine, photos
from atelier.core.engine import D, FPS
from atelier.grading import fire_colours
from atelier.maps.ember_map import EmberMap, Route  # noqa: F401
from atelier.themes.bare import DIN, Sequence, SideBySide, TallScan, View, Wide, place  # noqa: F401
from atelier.views import clip_view
from atelier.views.anchored import AnchoredSeries  # noqa: F401
from atelier.views.cooling_slabs import CoolingSlabs  # noqa: F401
from atelier.views.face_travel import FaceTravel  # noqa: F401
from atelier.views.nested_zoom import NestedZoom  # noqa: F401
from atelier.views.photo_mosaic import LevelledMosaic  # noqa: F401
from atelier.wipes import bind, camera_moves, openings, smoke, water as water_wipe
from atelier.wipes import fire as fire_wipes


class Film(clip_view.StabilisedClip):
    """A video excerpt, full frame: Film(name, start s, duration s). stab=False for a shot that is already still; cy = height of the framing (0 top, 1 bottom); lum = brightness factor."""

    def __init__(s, n, start, duration, speed=1.0, stab=True, cy=0.5, lum=1.0):
        s.n, s.start, s.duration, s.speed, s.stab, s.cy, s.lum = n, start, duration, speed, stab, cy, lum

    def prep(s):
        chain = f"fps={FPS}" + (",deshake=rx=32:ry=32,crop=iw*0.94:ih*0.94" if s.stab else "") + ",scale=1920:-2:flags=lanczos,format=yuvj420p"
        clip_view.extract(f"{D}/originals/{photos.FILES[s.n]}", s.folder(), chain, s.start, s.duration * s.speed + 0.5)

    def image(s, t, d, W, H, under=None):
        a = cv2.imread(clip_view.nearest_frame(s.folder(), int(t * s.speed * FPS) + 1))
        h, w = a.shape[:2]
        S = max(W / w, H / h)
        M = [[S, 0, -(S * w - W) / 2], [0, S, -(S * h - H) * s.cy]]
        a = cv2.warpAffine(a, np.float32(M), (W, H), flags=cv2.INTER_AREA if S < 0.7 else cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return a if s.lum == 1.0 else cv2.convertScaleAbs(a, alpha=s.lum)


def whip(angle=0.0, length=1.15):
    """Whip of the camera: 0 = to the right, 90 = down, 180 = left, -90 = up."""
    return bind(camera_moves.whip_along, angle, length)


def push(x=0.5, y=0.5, X=0.5, Y=0.5, direction=1, strength=1.0):
    """The camera rushes to (x, y) of the photo before and comes out around (X, Y) of the next; direction=-1: it pulls back."""
    return bind(camera_moves.push_in, x, y, X, Y, direction, strength)


def light(x=0.5, y=0.5, strength=0.8):
    """The next photo opens from a light of this one (the sun, a reflection) at (x, y)."""
    return bind(openings.from_light, x, y, strength)


def landmarks(pA, pB, crossfade=(0.34, 0.95)):
    """The camera advances until two landmarks of one photo lie on the same two of the next."""
    return bind(camera_moves.match_landmarks, pA, pB, crossfade)


def lava(transition):
    """A transition between two images of lava, with the colours of a lava that fades."""

    def tr(a, b, A, B, t, e, W, H):
        return fire_colours.tint(transition(a, b, A, B, t, e, W, H))

    return tr


water = bind(water_wipe.waterline, timed=True)
same_photo = camera_moves.reframe
lens = openings.lens_portal

engine.EXTRA.update(burn=fire_wipes.burn, ember_fade=fire_wipes.ember_fade, smoke=smoke.smoke, ash=smoke.ash)
