"""rock_windows.py: "the film carved in the rock" (Cappadocia, 2009). Shapes borrowed from cave dwellings and from Turkish arts.

Views:
- View: full-screen photo with the place name in two languages (Turkish and French);
- Grave: title engraved in a cliff;
- Window: change of place through a real cave opening;
- Niches: portraits in painted niches carved in the rock;
- Karagoz: Turkish shadow theater, the cut-out subjects become rod puppets.
Transition: ebru (Turkish marbled paper).
Helpers: cad (frame a photo), upper_case (Turkish capitals), two_languages (place name in two languages), graver (engrave a mask into an image).
The photos go through enhance.improve (dark, bright or soft photos); the results are kept in work/improve/."""

import cv2, numpy as np, math, functools, os
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.core import effects
from atelier.image import enhance
from atelier.grading import enhance_cache
from atelier.framing import window
from atelier.text import captions, casing
from atelier.textures import engraving
from atelier.views import backlit_opening, engraved_title, shadow_play, wall_frames
from atelier.core.engine import smooth, ease_out, write_text, text_width
from atelier.core.photos import photo, view, framing, IDX, D
from atelier.themes.bright import FullFrame, Prints, Mosaic, Filmstrip, Scatter, Punch, bright_grade, upright

# names from before the translation, for montages that star-import this module

RAW = set()  # photos that must not be enhanced (the enhancement damages them): they keep the usual gentle color grading


def _enhanced(a, n):
    return enhance_cache.enhanced(a, n, f"{D}/work/enhanced", RAW)


photos.IMPROVE = _enhanced
CREAM = (214, 236, 246)


fitted = window.fitted


upper_case = casing.turkish_upper


def two_languages(o, tr, fr, t, re, y=0.875):
    """place name at the bottom left: the Turkish name in capitals, its French translation in italics below"""
    return captions.two_languages(o, tr, fr, t, re, y, upper_case)


class View(FullFrame):
    """FullFrame from bright, with the place name written in Turkish and in French"""

    def __init__(s, n, tr=None, fr=None, **k):
        FullFrame.__init__(s, n, **k)
        s.tr, s.fr = tr, fr

    def image(s, t, d, W, H, under=None):
        return two_languages(FullFrame.image(s, t, d, W, H), s.tr, s.fr, t, d - t)


engrave = engraving.incise  # engrave(o, c, H): carves the mask c (0-1) into the image o, under a fixed light from the top left


class _Look:
    """what this look gives to the shared views: its framing, its grade, the place name in two languages"""

    def fit(s, n, W, H, z=1.0, anchor=None):
        return fitted(n, W, H, z, anchor)

    def finish(s, o):
        return bright_grade(o)

    def label(s, o, t, re):
        return two_languages(o, s.tr, s.fr, t, re)


class Engraved(_Look, engraved_title.FixedLightTitle):
    """engraved title: a plate is smoothed in the rock (as for an inscription), the Turkish word is carved into it from left to right, then its French translation, smaller"""


class Window(_Look, backlit_opening.BacklitDive):
    """change of place through a real cave opening: the photo nr is taken from inside, against the light; its opening first shows its own landscape, then that of nd, and the camera rushes into it"""


from atelier.wipes import marbling

MARBLE = ((214, 232, 240), (120, 78, 46), (150, 160, 60), (70, 84, 168), (96, 170, 206))  # BGR: the paper, then the four veins of the marbling


def _field(W, H):
    paper, *veins = MARBLE
    return marbling.marbled(W, H, (paper, paper, *(c for v in veins for c in (v, paper))))


def ebru(A, B, e):
    """Turkish marbled paper: the marbling moves across the screen, carries A away and leaves B behind"""
    return marbling.marbling(A, B, e, *_field(A.shape[1], A.shape[0]))


engine.EXTRA.update(ebru=ebru)


class Niches(_Look, wall_frames.ArchedNiches):
    """portraits in niches carved in the rock, bordered with the red frieze of the painted dovecotes; they open one by one"""


class Karagoz(shadow_play.RodPuppets):
    """Turkish shadow theater: the friends, cut out (work/masks), become rod puppets that dance in front of the screen lit by the lamp"""

    def upper(s, text):
        return upper_case(text)
