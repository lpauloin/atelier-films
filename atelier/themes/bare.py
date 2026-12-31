"""Bare theme: nothing but the photos. Full-frame drifts, tall and wide photos travelled, photos side by side, a zooming wall, prepared sequences, an elevation profile.

Views: Suite (3D scene prepared by sequences.py), Vue (full-frame photo, slow drift), Haut (vertical photo travelled from bottom to top: the height),
Cote (vertical photos side by side), Large (panorama), Profil (elevation profile of the trek), Mur (giant wall of photos: the camera pulls back from
one photo to the whole wall, then dives into another). Transitions: nuage (the mist passes), moulin (the photo turns on a large gilded cylinder).
lieu(nom, altitude): the only text allowed.

Everything here is generic and lives in the functional modules (views/, text/, wipes/, textures/); this module gives the look its defaults (white
condensed capitals, amber figures, a night-blue wall, the Annapurna trek as profile) and the names the montages use.
"""

import cv2, numpy as np, functools, glob, json, math  # noqa: F401  (montages star-import this module)
from atelier import project
from atelier.core import photos  # noqa: F401
from atelier.core import engine
from atelier.core.engine import lisse, sort, D, FPS  # noqa: F401
from atelier.text import captions, glyphs
from atelier.textures import noise
from atelier.views import elevation_profile, full_frame, pano_view, sequence, side_by_side, tall_scan, zoom_wall
from atelier.wipes import drum, mist

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
from PIL import Image, ImageDraw, ImageFont  # noqa: E402, F401

DIN = glyphs.DIN
CIN = glyphs.CINZEL

poser = glyphs.shadowed
lieu = captions.place


class Suite(sequence.TimedSequence):
    """frames computed beforehand in visuels/suites/<nom>/, played from the second `debut`; texte(image, seconds) draws over them"""

    root, listing, rounding, enlarge = "visuels/suites", "glob", "round", cv2.INTER_CUBIC

    def fps(s):
        return FPS  # the rate read when this module was imported, as always


class Vue(full_frame.DriftFrame):
    """full frame; the camera drifts without ever cutting a face; sens (direction): avant (forward), arriere (backward), gauche (left), droite (right), monte (up)"""


class Haut(tall_scan.TallScan):
    """vertical photo at full width, travelled from bottom to top"""


class Cote(side_by_side.SideBySide):
    """whole vertical photos, side by side, rising one after the other"""


class Large(pano_view.PanoSweep):
    """panorama: crossed slowly, at full height"""


class Profil(elevation_profile.ElevationProfile):
    """the 80 km elevation profile: the line advances, the summit of Annapurna stays far above"""

    region = "annapurna"


class Mur(zoom_wall.ZoomWall):
    """giant wall of photos: it starts on one full-screen photo, the camera pulls back to the whole wall, then dives into another. noms = list ordered by rows of `col`; de, vers = indices (from, to)"""


nuage = mist.mist
moulin = drum.drum
engine.EXTRA.update(nuage=nuage, moulin=moulin)


# helpers of the views, under the names they had here
_mot = glyphs.word_mask
_brouillard = noise.fog
_tuile = zoom_wall.tile
_mur = zoom_wall.wall


def _suite(n):
    return sequence.frame_files(f"{D}/visuels/suites/{n}", "glob")


def _coupe():
    return elevation_profile.section(elevation_profile.scale(Profil.region)["trace"])
