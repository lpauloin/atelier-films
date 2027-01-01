"""A montage in the ember theme: photos chained by the movement of the camera, around a volcano. Invented names; it shows how each piece is set.

Read the points on `atelier sheet`: they are fractions of the frame (transitions) or of the photo (series, lenses)."""

import cv2

from atelier import paths
from atelier.core.montage import P, Chapter
from atelier.themes.ember import *
from atelier.views.nested_zoom import link

# the same summit in four lights: where it is in each photo, and how large (x, y, height of the cone as a share of the photo)
SUMMIT = [("P1010101", 0.30, 0.49, 0.27), ("P1010230", 0.43, 0.55, 0.20), ("P1010377", 0.33, 0.33, 0.18), ("P1010412", 0.48, 0.32, 0.37)]

# four photos of the crater from the same railing, at 24, 50, 135 and 300 mm: each one placed in the previous one. A link is the
# similarity found by matching a few common points of the two photos reduced to 1600 pixels wide (cv2.estimateAffinePartial2D).
CRATER = [
    dict(photo="P1010501", lip=0.72),
    dict(photo="P1010502", lip=0.77, fade=(0.62, 1.12), link=link([[0.51, 0, 381], [0, 0.51, 374]]), dim=0.55),
    dict(photo="P1010503", lip=0.86, fade=(0.55, 1.05), link=link([[0.355, -0.008, 533], [0.008, 0.355, 471]])),
    dict(photo="P1010504", lip=0.78, fade=(0.62, 1.15), link=link([[0.44, 0.005, 485], [-0.005, 0.44, 338]]), boil=True, dark_wins=True,
         prepare=lambda a: cv2.fastNlMeansDenoisingColored(a, None, 4, 8, 5, 13)),
]  # fmt: skip

ROUTE = Route([("CATANIA", 37.50, 15.09, None), ("NICOLOSI", 37.61, 15.02, "698 m"), ("ETNA", 37.751, 14.994, "3 357 m")], {1: [(37.70, 15.00)]})
TILES = paths.DATA + "/etna"  # Copernicus GLO-30 tiles N37_E014 and N37_E015 (see docs/data.md)
LENSES = [
    [(0.36, 0.37), (0.40, 0.34), (0.45, 0.36), (0.44, 0.44), (0.40, 0.45), (0.37, 0.43)],
    [(0.49, 0.38), (0.55, 0.35), (0.58, 0.38), (0.57, 0.45), (0.52, 0.46)],
]


def v(name, beats, tr="cut", dt=0.5, **settings):
    return P(View(name, **settings), beats, tr, dt)


def film():
    opening = [
        P(EmberMap(ROUTE, 0, 2, [(37.6, 15.05, 60.0), (37.74, 15.0, 30.0)], TILES), 12),
        P(AnchoredSeries(SUMMIT, passing=1.1, zoom=1.04, rise=True), 24, "ember_fade", 1.6),
    ]
    crater = [
        v("P1010490", 4, "smoke", 1.4),
        v("P1010492", 4, push(0.5, 0.4, 0.5, 0.45), 0.7),  # rush to the crater rim of the photo before, out on the next one
        v("P1010495", 4, whip(0.0), 0.55),
        P(NestedZoom(CRATER, (0.58, 0.60)), 15, "smoke", 1.6, sound=("music/crater.wav", 0.0, -4.0)),
        P(Film("P1010510", 8, 6, stab=False), 5, lava(light(0.6, 0.55)), 0.7),
    ]
    friends = [
        P(FaceTravel("P1010620"), 8, "ash", 1.2),
        v("P1010640", 6, whip(180.0), 0.5),
        v("P1010655", 6, lens("P1010640", LENSES), 1.7),  # the next photo grows in the sunglasses of this one
        v("P1010660", 6, light(0.36, 0.40), 0.9),  # opens from the sun
        v("P1010671", 6, water, 1.5),
        P(CoolingSlabs("P1010680", "P1010681", "P1010684"), 8, "ember_fade", 1.0),
    ]
    end = [
        v("P1010700", 8, "burn", 1.2),
        v("P1010700", 6, same_photo, 1.0, direction="back", strength=0.6),
        # every landscape photo of the film draws the summit: run LevelledMosaic("P1010412", "P1010700").prepare() once before rendering
        P(LevelledMosaic("P1010412", "P1010700"), 24, same_photo, 0.9),
    ]
    return [
        Chapter("dawn", "THEME_A", 0, opening),
        Chapter("crater", "THEME_B", 6, crater, crossfade=4.0),
        Chapter("friends", "THEME_C", 4, friends, crossfade=2.5),
        Chapter("thanks", "THEME_D", 20, end, 4.0, crossfade=3.0),
    ]
