"""Bare theme: nothing but the photos. Full-frame drifts, tall and wide photos travelled, photos side by side, a zooming wall, prepared sequences, an elevation profile.

Views: Suite (3D scene prepared by sequences.py), View (full-frame photo, slow drift), TallScan (vertical photo travelled from bottom to top: the height),
Cote (vertical photos side by side), Large (panorama), Profile (elevation profile of the trek), Wall (giant wall of photos: the camera pulls back from
one photo to the whole wall, then dives into another). Transitions: cloud (the mist passes), moulin (the photo turns on a large gilded cylinder).
place(name, altitude): the only text allowed.

Everything here is generic and lives in the functional modules (views/, text/, wipes/, textures/); this module gives the look its defaults (white
condensed capitals, amber figures, a night-blue wall, the Annapurna trek as profile) and the names the montages use.
"""

import cv2, numpy as np, functools, glob, json, math  # noqa: F401  (montages star-import this module)
from atelier import project
from atelier.core import photos  # noqa: F401
from atelier.core import engine
from atelier.core.engine import smooth, ease_out, D, FPS  # noqa: F401
from atelier.text import captions, glyphs
from atelier.textures import noise
from atelier.views import elevation_profile, full_frame, pano_view, sequence, side_by_side, tall_scan, zoom_wall
from atelier.wipes import drum, mist

# names from before the translation, for montages that star-import this module
from PIL import Image, ImageDraw, ImageFont  # noqa: E402, F401

DIN = glyphs.DIN
CIN = glyphs.CINZEL

lay = glyphs.shadowed
place = captions.place


class Sequence(sequence.TimedSequence):
    """frames computed beforehand in visuals/sequences/<name>/, played from the second `start`; text(image, seconds) draws over them"""

    root, listing, rounding, enlarge = "visuals/sequences", "glob", "round", cv2.INTER_CUBIC

    def fps(s):
        return FPS  # the rate read when this module was imported, as always


class View(full_frame.DriftFrame):
    """full frame; the camera drifts without ever cutting a face; direction (direction): before (forward), arriere (backward), gauche (left), right (right), monte (up)"""


class TallScan(tall_scan.TallScan):
    """vertical photo at full width, travelled from bottom to top"""


class SideBySide(side_by_side.SideBySide):
    """whole vertical photos, side by side, rising one after the other"""


class Wide(pano_view.PanoSweep):
    """panorama: crossed slowly, at full height"""


class Profile(elevation_profile.ElevationProfile):
    """the 80 km elevation profile: the line advances, the summit of Annapurna stays far above"""

    region = "annapurna"


class Wall(zoom_wall.ZoomWall):
    """giant wall of photos: it starts on one full-screen photo, the camera pulls back to the whole wall, then dives into another. names = list ordered by rows of `col`; de, towards = indices (from, to)"""


cloud = mist.mist
prayer_wheel = drum.drum
engine.EXTRA.update(cloud=cloud, prayer_wheel=prayer_wheel)


# helpers of the views, under the names they had here
_word = glyphs.word_mask
_fog = noise.fog
_tile = zoom_wall.tile
_wall = zoom_wall.wall


def _sequence(n):
    return sequence.frame_files(f"{D}/visuals/sequences/{n}", "glob")


def _section():
    return elevation_profile.section(elevation_profile.scale(Profile.region)["trace"])
