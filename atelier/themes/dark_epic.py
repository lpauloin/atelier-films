"""dark_epic.py: "Nordic tale" — dark, dramatic look (storm skies, silhouettes), runes and engraved capitals, narration in italics.
No snow added: only the real images. Each view: image(t, d, W, H, under=None) -> BGR image.
Views: FullFrame (full-frame photo that moves forward slowly, with optional narration lines and place name), Hero (the animal stands out from its softened, darkened setting), Narration (a few lines of the tale over the darkened landscape), Titre (the title: large runes, then the name in engraved capitals), Chap (chapter page: title with its runes above), triptych (three or four vertical strips that drop into place, one per beat), Film (video clip, lightly stabilised, same look as the photos).
Transitions: luma (the light breaks through), shattering (the ice shatters), aile (a black wing passes in front of the lens), noir (fade through black)."""

import cv2, numpy as np, functools, math, unicodedata
from atelier.core import engine
from atelier.text import captions, casing
from atelier.core.engine import smooth, ease_out, write_text, text_width, D
from atelier.core.photos import photo, view, subject, center, paste, mask, framing, _noise, ink_mask
from atelier.compose import easing, ornaments
from atelier.views import cutout_hero, full_frame
from atelier.grading import looks
from atelier.textures import vignette

PALE = (232, 236, 240)
ICE = (226, 196, 150)
engine.BANDS = 2.35  # BGR; very wide format
FUTHARK = casing.FUTHARK


runes = casing.runes  # letter-by-letter transliteration into Elder Futhark


_vig = vignette.oval
dark = looks.storm  # the grade of this look: storm sky, restrained colours, bluish shadows, very dark edges


word = captions.writer("lum", 0.06, PALE, 0.04, shadow=0.5)  # word(o, s, x, y, T, name, t, remaining, inter, coul, step, centre, shadow)


def lozenge(o, x, y, r, colour=ICE):
    return ornaments.lozenge(o, x, y, r, colour)


def rule(o, cx, y, l, t, remaining=9.0, colour=ICE):
    """thin ice-blue rule with its three lozenges: it stretches out from the centre and shrinks back before the end"""
    return ornaments.ornate_rule(o, cx, y, l, t, colour, remaining, (1, 0.0022), (0.009, 0.004))


def say(o, lines, t, remaining, y=0.780, T=0.066, shadow=0.78):
    """the narration: lines in italics, centred, one after the other"""
    return captions.spoken(o, lines, t, remaining, y, T, "ital", PALE, 0.7, 1.3, 1.22, 0.02, 0.022, shadow)


night = looks.night_backdrop  # page background: the landscape, blurred and very dark


punch = easing.beat_punch  # punch(t, step): small punch on the first beat of each bar (a single breath per bar)


_hero_cover = cutout_hero.cover


class FullFrame(full_frame.LetterboxFrame):
    """full-frame photo that moves forward slowly. dit = lines of the narration; lieu = small place name at the bottom left; step = duration of one beat (punch on the beats)"""

    def finish(s, o):
        return dark(o, s.k)

    def caption(s, o, t, d):
        re = d - t
        if s.said:
            o = say(o, s.said, t, re, 0.26 + (len(s.said) - 1) * 0.08 if s.top else 0.780, shadow=0.35 if s.top else 0.78)
        if s.place:
            o = word(o, s.place, 0.045, 0.835, 0.036, "lum", t - 0.5, re - 0.1, spacing=0.22, step=0.02, shadow=0.5)
        return o


class Hero(cutout_hero.LiftedSubject):
    """the animal stands out from its setting: setting softened and darkened, the animal moves forward slightly faster than it"""

    def finish(s, o):
        return dark(o, s.k)

    def setting(s, n, L):
        return _decor(n, L)

    def caption(s, o, t, d):
        """its name in engraved capitals under its runes, a line in italics; then the narration"""
        H, W = o.shape[:2]
        re = d - t
        if s.name:
            x = 0.050 if s.side == "g" else 0.95 - text_width(s.name, "lum", 0.080, 0.08) * H / W
            y = 0.49 if s.bottom else 0.0
            o = word(o, runes(s.name), x + 0.002, 0.205 + y, 0.038 - 0.006 * bool(y), "rune", t - 0.4, re - 0.1, spacing=0.10, colour=ICE, step=0.03)
            o = word(o, s.name, x, 0.300 + y - 0.02 * bool(y), 0.080 - 0.016 * bool(y), "lum", t - 0.6, re - 0.1, spacing=0.08)
            if s.subtitle:
                o = word(o, s.subtitle, x + 0.002, 0.360 + y - 0.035 * bool(y), 0.048 - 0.006 * bool(y), "ital", t - 1.0, re - 0.1, spacing=0.03, step=0.02)
        if s.said:
            o = say(o, s.said, t, re)
        return o


_decor = cutout_hero.soft_setting


class Narration:
    """a few lines of the tale over the darkened landscape"""

    def __init__(s, n, lines, T=0.074):
        s.n, s.l, s.T = n, lines, T

    def image(s, t, d, W, H, under=None):
        o = engine.zoomed(night(s.n, W, H), 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))
        re = d - t
        n = len(s.l)
        y0 = 0.5 - (n - 1) * s.T * 0.62
        for i, l in enumerate(s.l):
            o = word(o, l, 0.5, y0 + i * s.T * 1.25 + 0.02, s.T, "ital", t - 0.5 - i * 1.2, re - 0.15, spacing=0.02, step=0.022, centre=True, shadow=0)
        return rule(o, 0.5, y0 + n * s.T * 1.25 + 0.005, 0.16, t - 0.6 - n * 1.2, re)


class Title:
    """the title: large runes, then the name in engraved capitals"""

    def __init__(s, n, big, small="", anchor=(0.5, 0.45)):
        s.n, s.big, s.small, s.anchor = n, big, small, anchor

    def image(s, t, d, W, H, under=None):
        u = min(1.0, t / max(d, 0.1))
        re = d - t
        o = dark(view(photo(s.n, int(W * 1.5)), W, H, s.anchor[0], s.anchor[1], 1.0 + 0.09 * u), 1.0)
        o = (o * (0.50 + 0.25 * smooth(t / 3))).astype(np.uint8)
        o = word(o, runes(s.big), 0.5, 0.420, 0.150, "rune", t - 0.6, re - 0.3, spacing=0.16, colour=ICE, step=0.16, centre=True, shadow=0)
        o = rule(o, 0.5, 0.470, 0.30, t - 2.4, re)
        o = word(o, s.big, 0.5, 0.640, 0.135, "lum", t - 2.8, re - 0.3, spacing=0.22, step=0.09, centre=True, shadow=0)
        if s.small:
            o = word(o, s.small, 0.5, 0.740, 0.056, "ital", t - 4.2, re - 0.3, spacing=0.06, step=0.025, centre=True, shadow=0)
        return o


class ChapterCard:
    """chapter page: the chapter title (e.g. "Le dit du Renard"), with its runes above"""

    def __init__(s, n, title, subtitle="", num=""):
        s.n, s.title, s.subtitle, s.num = n, title, subtitle, num

    def image(s, t, d, W, H, under=None):
        o = engine.zoomed(night(s.n, W, H, 0.5), 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))
        re = d - t
        o = word(o, runes(s.title), 0.5, 0.345, 0.048, "rune", t - 0.2, re - 0.1, spacing=0.12, colour=ICE, step=0.03, centre=True, shadow=0)
        T = min(0.112, 0.112 * 0.84 / (text_width(s.title, "lum", 0.112, 0.12) * H / W))
        o = word(o, s.title, 0.5, 0.545, T, "lum", t - 0.6, re - 0.1, spacing=0.12, step=0.05, centre=True, shadow=0)
        o = rule(o, 0.5, 0.610, 0.30, t - 1.2, re)
        if s.subtitle:
            o = word(o, s.subtitle, 0.5, 0.700, 0.056, "ital", t - 1.5, re - 0.1, spacing=0.03, step=0.02, centre=True, shadow=0)
        return o


def triptych(ns, step, direction=("h", "b", "h", "b"), **k):
    """three or four vertical strips that drop into place, one per beat"""
    n = len(ns)
    return engine.Split(
        [(FullFrame(nm, tight=1.0, step=step, **k), i / n, 0, 1 / n, 1, i * step, direction[i]) for i, nm in enumerate(ns)], background=(8, 6, 4), j=0.004
    )


# ---------- transitions
from atelier.wipes import crossing, luma_wipe, shatter, through

luma = luma_wipe.luma
_cells = shatter.cells
shattering = shatter.falling_pieces
wing = crossing.wing
black = through.through_black


engine.EXTRA.update(luma=luma, shattering=shattering, wing=wing, black=black)

# ---------- videos
import os, subprocess
from atelier.core.photos import FILES
from atelier.views import clip_view

# names from before the translation, for montages that star-import this module


class Film(clip_view.StabilisedClip):
    """video clip (1080p), lightly stabilised, same look as the photos"""

    deinterlace = True  # camcorder files (.MTS)

    def __init__(s, n, start, duration, speed=1.0, k=1.0, said=None, top=False, cy=0.5):
        s.n, s.start, s.duration, s.speed, s.k, s.said, s.top, s.cy = n, start, duration, speed, k, said, top, cy

    def image(s, t, d, W, H, under=None):
        a = s.raw(t)
        o = dark(
            view(a, W, H, 0.5, s.cy, 1.0, int((H - W / engine.BANDS) / 2) if abs(W / H - 16 / 9) < 0.02 else 0), s.k
        )  # cy < .5: the image goes down under the bottom band to keep the heads
        if s.said:
            o = say(o, s.said, t, d - t, 0.26 + (len(s.said) - 1) * 0.08 if s.top else 0.780)
        return o
