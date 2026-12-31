"""tropique.py: bright and cheerful style, full screen 16:9, true colors. For a trip with friends in the wild.

Views:
- Plein: full-screen photo that slowly moves forward;
- Tirages: vertical photos laid down like prints;
- Pano: stitched panorama traveled from one end to the other;
- Lettres: title in window letters (the landscape shows through the word);
- Poursuite: follow spot moving over the faces of a group;
- HorsCadre: portrait whose head and shoulders stick out of the print;
- Jumelles: an animal watched through binoculars, with its observation sheet;
- Film: video clip;
- Mosaique: split screen of 2 to 4 photos;
- Pellicule: a film strip scrolling at an angle;
- Vrac: prints thrown on the table one after the other;
- Coup: the photo comes closer in steps, on the beat;
- Sequence: a series of frames already computed (Blender…).
Transitions: luma, feuilles (set tropique.FEUILLE = a cutout photo of a leaf), iris, bandes, volets, pose, flash.
Text helpers: lieu (place name at the bottom left), dire (the voice of the film: one or two lines in italics)."""

import cv2, numpy as np, functools, math, os, subprocess
from atelier.core import engine
from atelier.text import captions
from atelier.core import effects
from atelier.core.engine import lisse, sort, ecrire, largeur, D
from atelier.core.photos import photo, vue, coller, cadre, IDX, FICH
from atelier.grading import looks
from atelier.compose import paste
from atelier.framing import window
from atelier.views import effect_shots, filmstrip, pano_view, prints, split_screen
from atelier.views import clip_view, full_frame, sequence

# names from before the translation, for montages that star-import this module
moteur = engine
effets = effects

engine.BANDES = 0
FEUILLE = None
effects._P["bd"] = ("/System/Library/Fonts/Avenir Next Condensed.ttc", 2)  # a single typeface family throughout the film


vif = looks.muted  # the grade of this look: colours barely held back


lieu = captions.corner_name  # lieu(o, s, t, re): the place name in small capitals, bottom left


def dire(o, lignes, t, re, haut=False, T=0.074):
    """the voice of the film: one or two lines in italics, at the bottom (or at the top)"""
    return captions.spoken(o, lignes, t, re, T=T, top=0.165 if haut else None)


def _txt(s, o, t, d):
    re = d - t
    if s.lieu:
        o = lieu(o, s.lieu, t, re)
    if s.dit:
        o = dire(o, s.dit, t, re, s.haut)
    return o


debout = window.upright  # debout(n): the photo stands upright


class Plein(full_frame.ClampedFrame):
    """full-screen photo that slowly moves forward, framed on its subject. z = start and end zoom; pan = (x0, x1); tilt = (y0, y1); ancre = (cx, cy) forces the center"""

    def __init__(s, n, z=(1.0, 1.08), lieu=None, dit=None, pan=None, tilt=None, ancre=None, haut=False, pas=None):
        s.n, s.z, s.lieu, s.dit, s.pan, s.tilt, s.ancre, s.haut = n, z, lieu, dit, pan, tilt, ancre, haut

    def image(s, t, d, W, H, dessous=None):
        return _txt(s, vif(s.frame(t, d, W, H)), t, d)


_fond = prints.backdrop  # _fond(n, W, H, k, flou): the photo blurred and darkened, to lay things on


@functools.lru_cache(12)
def _tirage(n, hp):
    return prints.bordered(n, hp, vif)


class _Look:
    """what this look gives to the shared views: its grade, its place name and narration, its prints kept in memory"""

    def finish(s, a):
        return vif(a)

    def caption(s, o, t, d):
        return _txt(s, o, t, d)

    def print_of(s, n, hp):
        return _tirage(n, hp)

    def strip_of(s, ns, hp):
        return _bande(ns, hp)

    def backdrop(s, n, W, H, k=0.62, flou=6):
        return _fond(n, W, H, k, flou)


class Tirages(_Look, prints.LaidPrints):
    """one to three photos laid down like prints on their own blurred backdrop: for vertical photos, shown whole"""


_pano = pano_view.stitched


class Pano(_Look, pano_view.StitchedPano):
    """stitched panorama (visuels/<file>, made with panorama.py): the camera travels along it from one end to the other, over its full height. x = (start, end) as a fraction of the width"""


class Lettres(effect_shots.WindowLetters):
    """title in window letters: the landscape shows through the word, then we enter a letter (the next shot can be the same photo, as a straight cut)"""


class Poursuite(_Look, effect_shots.FollowSpot):
    """the follow spot moves from one face to the next, then the light comes back; sauf = ranks (from left to right) of the faces not to light"""


class HorsCadre(_Look, effect_shots.OutOfFrame):
    """portrait: the print arrives, the head and shoulders stick out of it (needs work/masques/<n>.png)"""


class Jumelles(effect_shots.Binoculars):
    """an animal seen through binoculars, with its observation sheet"""


class Film(clip_view.StabilisedClip):
    """video clip, slightly stabilized"""

    def __init__(s, n, debut, duree, vitesse=1.0, dit=None, lieu=None, haut=False, cy=0.5):
        s.n, s.debut, s.duree, s.vitesse, s.dit, s.lieu, s.haut, s.cy = n, debut, duree, vitesse, dit, lieu, haut, cy

    def image(s, t, d, W, H, dessous=None):
        return _txt(s, vif(vue(s.raw(t), W, H, 0.5, s.cy, 1.0)), t, d)


# ---------- transitions
from atelier.wipes import accents, band_sweep, blinds, crossing, luma_wipe, openings, page_moves

luma = luma_wipe.luma


def _feuille(H):
    return crossing.leaf_sprite(FEUILLE, H)


def feuilles(A, B, e):
    """real leaves cross the screen and carry the image away"""
    return crossing.leaves(A, B, e, FEUILLE)


engine.EXTRA.update(luma=luma, feuilles=feuilles)

# ---------- animated screens (added to liven up the body of the film: nothing is written, everything is in the motion)
GRILLES = split_screen.GRIDS


class Mosaique(_Look, split_screen.SplitScreen):
    """split screen: 2 to 4 photos arrive one after the other, in time with the music, each framed on its subject. grille = key of GRILLES; tous = beats between two arrivals"""


@functools.lru_cache(4)
def _bande(ns, hp):
    """the film strip: the photos side by side, between two rows of sprocket holes"""
    return filmstrip.strip(ns, hp, vif)


class Pellicule(_Look, filmstrip.Filmstrip):
    """a film strip scrolls at an angle in front of the blurred backdrop: for a series of photos of the same moment"""


_VRAC = prints.ThrownPrints.spots


class Vrac(_Look, prints.ThrownPrints):
    """prints thrown on the table one after the other, in time with the music; the last one lands in the middle, larger"""


# ---------- lively transitions
_C3 = (effects.JAUNE, effects.BLEU, effects.ROUGE)


def iris(A, B, e):
    """a circle opens in the middle, ringed with yellow"""
    return openings.iris(A, B, e, _C3[0])


def bandes(A, B, e):
    """three bands, yellow, blue and red, cross the screen at an angle and leave the new image behind them"""
    return band_sweep.colour_bands(A, B, e, _C3)


volets = blinds.shutters
pose = page_moves.laid_print


engine.EXTRA.update(iris=iris, bandes=bandes, volets=volets, pose=pose)


class Coup(_Look, full_frame.SteppedFrame):
    """the photo comes closer in steps, in time with the music (wide shot, then closer, then on the subject) without ever cutting a face"""


class Sequence(sequence.FrameSequence):
    """series of frames already computed (Blender…) in visuels/<nom>/; it plays once and stays on its last frame"""

    listing, rounding = "glob", "floor"

    def __init__(s, nom, lieu=None):
        s.nom, s.lieu, s.dit, s.haut = nom, lieu, None, False

    def image(s, t, d, W, H, dessous=None):
        return _txt(s, s.frame(t, W, H)[0], t, d)


def _suite(nom):
    return sequence.frame_files(f"{D}/visuels/{nom}", "glob")


flash = accents.white_flash


def zoomer_(o, z):
    return engine.zoomer(o, z)


engine.EXTRA.update(flash=flash)
