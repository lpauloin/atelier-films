"""tuf.py: "the film carved in the rock" (Cappadocia, 2009). Shapes borrowed from cave dwellings and from Turkish arts.

Views:
- Vue: full-screen photo with the place name in two languages (Turkish and French);
- Grave: title engraved in a cliff;
- Fenetre: change of place through a real cave opening;
- Niches: portraits in painted niches carved in the rock;
- Karagoz: Turkish shadow theater, the cut-out subjects become rod puppets.
Transition: ebru (Turkish marbled paper).
Helpers: cad (frame a photo), maj (Turkish capitals), deux_langues (place name in two languages), graver (engrave a mask into an image).
The photos go through ameliorer.mieux (dark, bright or soft photos); the results are kept in work/mieux/."""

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
from atelier.core.engine import lisse, sort, ecrire, largeur
from atelier.core.photos import photo, vue, cadre, IDX, D
from atelier.themes.bright import Plein, Tirages, Mosaique, Pellicule, Vrac, Coup, vif, debout

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
effets = effects
ameliorer = enhance

BRUT = set()  # photos that must not be enhanced (the enhancement damages them): they keep the usual gentle color grading


def _mieux(a, n):
    return enhance_cache.enhanced(a, n, f"{D}/work/mieux", BRUT)


photos.MIEUX = _mieux
CREME = (214, 236, 246)


cad = window.fitted


maj = casing.turkish_upper


def deux_langues(o, tr, fr, t, re, y=0.875):
    """place name at the bottom left: the Turkish name in capitals, its French translation in italics below"""
    return captions.two_languages(o, tr, fr, t, re, y, maj)


class Vue(Plein):
    """Plein from tropique, with the place name written in Turkish and in French"""

    def __init__(s, n, tr=None, fr=None, **k):
        Plein.__init__(s, n, **k)
        s.tr, s.fr = tr, fr

    def image(s, t, d, W, H, dessous=None):
        return deux_langues(Plein.image(s, t, d, W, H), s.tr, s.fr, t, d - t)


graver = engraving.incise  # graver(o, c, H): carves the mask c (0-1) into the image o, under a fixed light from the top left


class _Look:
    """what this look gives to the shared views: its framing, its grade, the place name in two languages"""

    def fit(s, n, W, H, z=1.0, ancre=None):
        return cad(n, W, H, z, ancre)

    def finish(s, o):
        return vif(o)

    def label(s, o, t, re):
        return deux_langues(o, s.tr, s.fr, t, re)


class Grave(_Look, engraved_title.FixedLightTitle):
    """engraved title: a plate is smoothed in the rock (as for an inscription), the Turkish word is carved into it from left to right, then its French translation, smaller"""


class Fenetre(_Look, backlit_opening.BacklitDive):
    """change of place through a real cave opening: the photo nr is taken from inside, against the light; its opening first shows its own landscape, then that of nd, and the camera rushes into it"""


from atelier.wipes import marbling

MARBRE = ((214, 232, 240), (120, 78, 46), (150, 160, 60), (70, 84, 168), (96, 170, 206))  # BGR: the paper, then the four veins of the marbling


def _champ(W, H):
    paper, *veins = MARBRE
    return marbling.marbled(W, H, (paper, paper, *(c for v in veins for c in (v, paper))))


def ebru(A, B, e):
    """Turkish marbled paper: the marbling moves across the screen, carries A away and leaves B behind"""
    return marbling.marbling(A, B, e, *_champ(A.shape[1], A.shape[0]))


engine.EXTRA.update(ebru=ebru)


class Niches(_Look, wall_frames.ArchedNiches):
    """portraits in niches carved in the rock, bordered with the red frieze of the painted dovecotes; they open one by one"""


class Karagoz(shadow_play.RodPuppets):
    """Turkish shadow theater: the friends, cut out (work/masques), become rod puppets that dance in front of the screen lit by the lamp"""

    def upper(s, text):
        return maj(text)
