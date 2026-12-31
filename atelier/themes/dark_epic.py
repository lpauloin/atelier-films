"""saga.py: "Nordic tale" — dark, dramatic look (storm skies, silhouettes), runes and engraved capitals, narration in italics.
No snow added: only the real images. Each view: image(t, d, W, H, dessous=None) -> BGR image.
Views: Plein (full-frame photo that moves forward slowly, with optional narration lines and place name), Heros (the animal stands out from its softened, darkened setting), Recit (a few lines of the tale over the darkened landscape), Titre (the title: large runes, then the name in engraved capitals), Chap (chapter page: title with its runes above), tri (three or four vertical strips that drop into place, one per beat), Film (video clip, lightly stabilised, same look as the photos).
Transitions: luma (the light breaks through), brise (the ice shatters), aile (a black wing passes in front of the lens), noir (fade through black)."""

import cv2, numpy as np, functools, math, unicodedata
from atelier.core import engine
from atelier.text import captions, casing
from atelier.core.engine import smooth, ease_out, write_text, text_width, D
from atelier.core.photos import photo, view, subject, center, paste, mask, framing, _noise, ink_mask
from atelier.core.photos import _noise
from atelier.compose import easing, ornaments
from atelier.views import cutout_hero, full_frame
from atelier.grading import looks
from atelier.textures import vignette

PALE = (232, 236, 240)
GLACE = (226, 196, 150)
engine.BANDES = 2.35  # BGR; very wide format
FUTHARK = casing.FUTHARK


runes = casing.runes  # letter-by-letter transliteration into Elder Futhark


_vig = vignette.oval
sombre = looks.storm  # the grade of this look: storm sky, restrained colours, bluish shadows, very dark edges


mot = captions.writer("lum", 0.06, PALE, 0.04, ombre=0.5)  # mot(o, s, x, y, T, nom, t, reste, inter, coul, pas, centre, ombre)


def losange(o, x, y, r, coul=GLACE):
    return ornaments.lozenge(o, x, y, r, coul)


def filet(o, cx, y, l, t, reste=9.0, coul=GLACE):
    """thin ice-blue rule with its three lozenges: it stretches out from the centre and shrinks back before the end"""
    return ornaments.ornate_rule(o, cx, y, l, t, coul, reste, (1, 0.0022), (0.009, 0.004))


def dire(o, lignes, t, reste, y=0.780, T=0.066, ombre=0.78):
    """the narration: lines in italics, centred, one after the other"""
    return captions.spoken(o, lignes, t, reste, y, T, "ital", PALE, 0.7, 1.3, 1.22, 0.02, 0.022, ombre)


nuit = looks.night_backdrop  # page background: the landscape, blurred and very dark


punch = easing.beat_punch  # punch(t, pas): small punch on the first beat of each bar (a single breath per bar)


_aff = cutout_hero.cover


class Plein(full_frame.LetterboxFrame):
    """full-frame photo that moves forward slowly. dit = lines of the narration; lieu = small place name at the bottom left; pas = duration of one beat (punch on the beats)"""

    def finish(s, o):
        return sombre(o, s.k)

    def caption(s, o, t, d):
        re = d - t
        if s.dit:
            o = dire(o, s.dit, t, re, 0.26 + (len(s.dit) - 1) * 0.08 if s.haut else 0.780, ombre=0.35 if s.haut else 0.78)
        if s.lieu:
            o = mot(o, s.lieu, 0.045, 0.835, 0.036, "lum", t - 0.5, re - 0.1, inter=0.22, pas=0.02, ombre=0.5)
        return o


class Heros(cutout_hero.LiftedSubject):
    """the animal stands out from its setting: setting softened and darkened, the animal moves forward slightly faster than it"""

    def finish(s, o):
        return sombre(o, s.k)

    def setting(s, n, L):
        return _decor(n, L)

    def caption(s, o, t, d):
        """its name in engraved capitals under its runes, a line in italics; then the narration"""
        H, W = o.shape[:2]
        re = d - t
        if s.nom:
            x = 0.050 if s.cote == "g" else 0.95 - text_width(s.nom, "lum", 0.080, 0.08) * H / W
            y = 0.49 if s.bas else 0.0
            o = mot(o, runes(s.nom), x + 0.002, 0.205 + y, 0.038 - 0.006 * bool(y), "rune", t - 0.4, re - 0.1, inter=0.10, coul=GLACE, pas=0.03)
            o = mot(o, s.nom, x, 0.300 + y - 0.02 * bool(y), 0.080 - 0.016 * bool(y), "lum", t - 0.6, re - 0.1, inter=0.08)
            if s.sous:
                o = mot(o, s.sous, x + 0.002, 0.360 + y - 0.035 * bool(y), 0.048 - 0.006 * bool(y), "ital", t - 1.0, re - 0.1, inter=0.03, pas=0.02)
        if s.dit:
            o = dire(o, s.dit, t, re)
        return o


_decor = cutout_hero.soft_setting


class Recit:
    """a few lines of the tale over the darkened landscape"""

    def __init__(s, n, lignes, T=0.074):
        s.n, s.l, s.T = n, lignes, T

    def image(s, t, d, W, H, dessous=None):
        o = engine.zoomed(nuit(s.n, W, H), 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))
        re = d - t
        n = len(s.l)
        y0 = 0.5 - (n - 1) * s.T * 0.62
        for i, l in enumerate(s.l):
            o = mot(o, l, 0.5, y0 + i * s.T * 1.25 + 0.02, s.T, "ital", t - 0.5 - i * 1.2, re - 0.15, inter=0.02, pas=0.022, centre=True, ombre=0)
        return filet(o, 0.5, y0 + n * s.T * 1.25 + 0.005, 0.16, t - 0.6 - n * 1.2, re)


class Titre:
    """the title: large runes, then the name in engraved capitals"""

    def __init__(s, n, gros, fin="", ancre=(0.5, 0.45)):
        s.n, s.gros, s.fin, s.ancre = n, gros, fin, ancre

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        re = d - t
        o = sombre(view(photo(s.n, int(W * 1.5)), W, H, s.ancre[0], s.ancre[1], 1.0 + 0.09 * u), 1.0)
        o = (o * (0.50 + 0.25 * smooth(t / 3))).astype(np.uint8)
        o = mot(o, runes(s.gros), 0.5, 0.420, 0.150, "rune", t - 0.6, re - 0.3, inter=0.16, coul=GLACE, pas=0.16, centre=True, ombre=0)
        o = filet(o, 0.5, 0.470, 0.30, t - 2.4, re)
        o = mot(o, s.gros, 0.5, 0.640, 0.135, "lum", t - 2.8, re - 0.3, inter=0.22, pas=0.09, centre=True, ombre=0)
        if s.fin:
            o = mot(o, s.fin, 0.5, 0.740, 0.056, "ital", t - 4.2, re - 0.3, inter=0.06, pas=0.025, centre=True, ombre=0)
        return o


class Chap:
    """chapter page: the chapter title (e.g. "Le dit du Renard"), with its runes above"""

    def __init__(s, n, titre, sous="", num=""):
        s.n, s.titre, s.sous, s.num = n, titre, sous, num

    def image(s, t, d, W, H, dessous=None):
        o = engine.zoomed(nuit(s.n, W, H, 0.5), 1.0 + 0.05 * min(1.0, t / max(d, 0.1)))
        re = d - t
        o = mot(o, runes(s.titre), 0.5, 0.345, 0.048, "rune", t - 0.2, re - 0.1, inter=0.12, coul=GLACE, pas=0.03, centre=True, ombre=0)
        T = min(0.112, 0.112 * 0.84 / (text_width(s.titre, "lum", 0.112, 0.12) * H / W))
        o = mot(o, s.titre, 0.5, 0.545, T, "lum", t - 0.6, re - 0.1, inter=0.12, pas=0.05, centre=True, ombre=0)
        o = filet(o, 0.5, 0.610, 0.30, t - 1.2, re)
        if s.sous:
            o = mot(o, s.sous, 0.5, 0.700, 0.056, "ital", t - 1.5, re - 0.1, inter=0.03, pas=0.02, centre=True, ombre=0)
        return o


def tri(ns, pas, sens=("h", "b", "h", "b"), **k):
    """three or four vertical strips that drop into place, one per beat"""
    n = len(ns)
    return engine.Split([(Plein(nm, serre=1.0, pas=pas, **k), i / n, 0, 1 / n, 1, i * pas, sens[i]) for i, nm in enumerate(ns)], fond=(8, 6, 4), j=0.004)


# ---------- transitions
from atelier.wipes import crossing, luma_wipe, shatter, through

luma = luma_wipe.luma
_cellules = shatter.cells
brise = shatter.falling_pieces
aile = crossing.wing
noir = through.through_black


engine.EXTRA.update(luma=luma, brise=brise, aile=aile, noir=noir)

# ---------- videos
import os, subprocess
from atelier.core.photos import FICH
from atelier.views import clip_view

# names from before the translation, for montages that star-import this module


class Film(clip_view.StabilisedClip):
    """video clip (1080p), lightly stabilised, same look as the photos"""

    deinterlace = True  # camcorder files (.MTS)

    def __init__(s, n, debut, duree, vitesse=1.0, k=1.0, dit=None, haut=False, cy=0.5):
        s.n, s.debut, s.duree, s.vitesse, s.k, s.dit, s.haut, s.cy = n, debut, duree, vitesse, k, dit, haut, cy

    def image(s, t, d, W, H, dessous=None):
        a = s.raw(t)
        o = sombre(
            view(a, W, H, 0.5, s.cy, 1.0, int((H - W / engine.BANDES) / 2) if abs(W / H - 16 / 9) < 0.02 else 0), s.k
        )  # cy < .5: the image goes down under the bottom band to keep the heads
        if s.dit:
            o = dire(o, s.dit, t, d - t, 0.26 + (len(s.dit) - 1) * 0.08 if s.haut else 0.780)
        return o
