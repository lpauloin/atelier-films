"""bright.py: bright and cheerful style, full screen 16:9, true colors. For a trip with friends in the wild.

Views:
- FullFrame: full-screen photo that slowly moves forward;
- Prints: vertical photos laid down like prints;
- Pano: stitched panorama traveled from one end to the other;
- Letters: title in window letters (the landscape shows through the word);
- FollowSpot: follow spot moving over the faces of a group;
- OutOfFrame: portrait whose head and shoulders stick out of the print;
- Binoculars: an animal watched through binoculars, with its observation sheet;
- Film: video clip;
- Mosaic: split screen of 2 to 4 photos;
- Pellicule: a film strip scrolling at an angle;
- Scatter: prints thrown on the table one after the other;
- Coup: the photo comes closer in steps, on the beat;
- Sequence: a series of frames already computed (Blender…).
Transitions: luma, leaves (set bright.LEAF = a cutout photo of a leaf), iris, bands, shutters, laid_print, flash.
Text helpers: lieu (place name at the bottom left), dire (the voice of the film: one or two lines in italics)."""

import cv2, numpy as np, functools, math, os, subprocess
from atelier.core import engine
from atelier.text import captions
from atelier.core import effects
from atelier.core.engine import smooth, ease_out, write_text, text_width, D
from atelier.core.photos import photo, view, framing, IDX, FILES
from atelier.grading import looks
from atelier.compose import paste
from atelier.framing import window
from atelier.views import effect_shots, filmstrip, pano_view, prints, split_screen
from atelier.views import clip_view, full_frame, sequence

# names from before the translation, for montages that star-import this module

engine.BANDS = 0
LEAF = None
effects._P["bd"] = ("/System/Library/Fonts/Avenir Next Condensed.ttc", 2)  # a single typeface family throughout the film


bright_grade = looks.muted  # the grade of this look: colours barely held back


place = captions.corner_name  # place(o, s, t, re): the place name in small capitals, bottom left


def say(o, lines, t, re, top=False, T=0.074):
    """the voice of the film: one or two lines in italics, at the bottom (or at the top)"""
    return captions.spoken(o, lines, t, re, T=T, top=0.165 if top else None)


def _txt(s, o, t, d):
    re = d - t
    if s.place:
        o = place(o, s.place, t, re)
    if s.said:
        o = say(o, s.said, t, re, s.top)
    return o


upright = window.upright  # upright(n): the photo stands upright


class FullFrame(full_frame.ClampedFrame):
    """full-screen photo that slowly moves forward, framed on its subject. z = start and end zoom; pan = (x0, x1); tilt = (y0, y1); anchor = (cx, cy) forces the center"""

    def __init__(s, n, z=(1.0, 1.08), place=None, said=None, pan=None, tilt=None, anchor=None, top=False, step=None):
        s.n, s.z, s.place, s.said, s.pan, s.tilt, s.anchor, s.top = n, z, place, said, pan, tilt, anchor, top

    def image(s, t, d, W, H, under=None):
        return _txt(s, bright_grade(s.frame(t, d, W, H)), t, d)


_background = prints.backdrop  # _background(n, W, H, k, blur): the photo blurred and darkened, to lay things on


@functools.lru_cache(12)
def _print(n, hp):
    return prints.bordered(n, hp, bright_grade)


class _Look:
    """what this look gives to the shared views: its grade, its place name and narration, its prints kept in memory"""

    def finish(s, a):
        return bright_grade(a)

    def caption(s, o, t, d):
        return _txt(s, o, t, d)

    def print_of(s, n, hp):
        return _print(n, hp)

    def strip_of(s, ns, hp):
        return _strip(ns, hp)

    def backdrop(s, n, W, H, k=0.62, blur=6):
        return _background(n, W, H, k, blur)


class Prints(_Look, prints.LaidPrints):
    """one to three photos laid down like prints on their own blurred backdrop: for vertical photos, shown whole"""


_pano = pano_view.stitched


class Pano(_Look, pano_view.StitchedPano):
    """stitched panorama (visuals/<file>, made with panorama.py): the camera travels along it from one end to the other, over its full height. x = (start, end) as a fraction of the width"""


class Letters(effect_shots.WindowLetters):
    """title in window letters: the landscape shows through the word, then we enter a letter (the next shot can be the same photo, as a straight cut)"""


class FollowSpot(_Look, effect_shots.FollowSpot):
    """the follow spot moves from one face to the next, then the light comes back; sauf = ranks (from left to right) of the faces not to light"""


class OutOfFrame(_Look, effect_shots.OutOfFrame):
    """portrait: the print arrives, the head and shoulders stick out of it (needs work/masks/<n>.png)"""


class Binoculars(effect_shots.Binoculars):
    """an animal seen through binoculars, with its observation sheet"""


class Film(clip_view.StabilisedClip):
    """video clip, slightly stabilized"""

    def __init__(s, n, start, duration, speed=1.0, said=None, place=None, top=False, cy=0.5):
        s.n, s.start, s.duration, s.speed, s.said, s.place, s.top, s.cy = n, start, duration, speed, said, place, top, cy

    def image(s, t, d, W, H, under=None):
        return _txt(s, bright_grade(view(s.raw(t), W, H, 0.5, s.cy, 1.0)), t, d)


# ---------- transitions
from atelier.wipes import accents, band_sweep, blinds, crossing, luma_wipe, openings, page_moves

luma = luma_wipe.luma


def _leaf(H):
    return crossing.leaf_sprite(LEAF, H)


def leaves(A, B, e):
    """real leaves cross the screen and carry the image away"""
    return crossing.leaves(A, B, e, LEAF)


engine.EXTRA.update(luma=luma, leaves=leaves)

# ---------- animated screens (added to liven up the body of the film: nothing is written, everything is in the motion)
GRIDS = split_screen.GRIDS


class Mosaic(_Look, split_screen.SplitScreen):
    """split screen: 2 to 4 photos arrive one after the other, in time with the music, each framed on its subject. grille = key of GRIDS; every = beats between two arrivals"""


@functools.lru_cache(4)
def _strip(ns, hp):
    """the film strip: the photos side by side, between two rows of sprocket holes"""
    return filmstrip.strip(ns, hp, bright_grade)


class Filmstrip(_Look, filmstrip.Filmstrip):
    """a film strip scrolls at an angle in front of the blurred backdrop: for a series of photos of the same moment"""


_SCATTER = prints.ThrownPrints.spots


class Scatter(_Look, prints.ThrownPrints):
    """prints thrown on the table one after the other, in time with the music; the last one lands in the middle, larger"""


# ---------- lively transitions
_C3 = (effects.YELLOW, effects.BLUE, effects.RED)


def iris(A, B, e):
    """a circle opens in the middle, ringed with yellow"""
    return openings.iris(A, B, e, _C3[0])


def bands(A, B, e):
    """three bands, yellow, blue and red, cross the screen at an angle and leave the new image behind them"""
    return band_sweep.colour_bands(A, B, e, _C3)


shutters = blinds.shutters
laid_print = page_moves.laid_print


engine.EXTRA.update(iris=iris, bands=bands, shutters=shutters, laid_print=laid_print)


class Punch(_Look, full_frame.SteppedFrame):
    """the photo comes closer in steps, in time with the music (wide shot, then closer, then on the subject) without ever cutting a face"""


class Sequence(sequence.FrameSequence):
    """series of frames already computed (Blender…) in visuals/<name>/; it plays once and stays on its last frame"""

    listing, rounding = "glob", "floor"

    def __init__(s, name, place=None):
        s.name, s.place, s.said, s.top = name, place, None, False

    def image(s, t, d, W, H, under=None):
        return _txt(s, s.frame(t, W, H)[0], t, d)


def _sequence(name):
    return sequence.frame_files(f"{D}/visuals/{name}", "glob")


flash = accents.white_flash


def zoomed_(o, z):
    return engine.zoomed(o, z)


engine.EXTRA.update(flash=flash)
