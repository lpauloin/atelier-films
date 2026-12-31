"""carved_stone.py: « TOUT EST ROCHE » ("everything is rock"; Cappadocia, version A). The film is carved, engraved and lit in the tuff.

Views:
- View: full-screen photo + stone tablet engraved with the place name in two languages;
- Grave: engraved plate carrying the title, the raking light turns during the shot;
- Crossing: change of place by rushing into a real cave opening;
- Lamp: dark photo discovered by lamplight;
- Mullions: twin windows separated by a stone mullion;
- CarvedMap: the route map as an engraved slab, with a red line;
- Shadows: shadow theater on the rock face, then the photo as a fresco;
- Gallery: Blender sequence of the dovecote (prepared by roc_galerie.py);
- Pano: very wide photo traveled over its full height.
Transition: millstone (the stone door rolls across the screen).
Tools: pierre, carve, emboss (tuff material, carving, relief); hole and check_holes (mask of a cave opening and its control sheet);
cut_faces and window_of (check that a framing cuts no face); less_pink (skin tones of flash photos)."""

import cv2, numpy as np, math, functools, os, glob
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.image import enhance
from atelier.grading import enhance_cache, skin
from atelier.textures import engraving, noise, stone
from atelier.framing import face_guard, window
from atelier.text import casing, glyphs, plates
from atelier.maps import engraved_map
from atelier.views import backlit_opening, engraved_title, lamp_light, pano_view, shadow_play, wall_frames
from atelier.core.engine import smooth, ease_out, write_text, text_width
from atelier.core.photos import photo, view, framing, IDX, D
from atelier.themes.bright import FullFrame, Punch, Sequence, bright_grade, upright, flash

# names from before the translation, for montages that star-import this module

RAW = set()  # photos that must not be enhanced


def _enhanced(a, n):
    return enhance_cache.enhanced(a, n, f"{D}/work/enhanced", RAW)


photos.IMPROVE = _enhanced
engine.FONTS["stone_it"] = (project.A + "/fonts/CormorantGaramond-Italic.ttf", 0, 700)

TUFF = np.array((150, 186, 210), np.float32)  # cream of the tuff (BGR)
RED = np.array((44, 52, 150), np.float32)  # red of the dovecote paintings
BLUE = np.array((170, 120, 60), np.float32)  # sky blue, for the engraved water
SOOT = np.array((30, 38, 52), np.float32)


upper_case = casing.turkish_upper


fitted = window.fitted


def _noise(h, w, k, seed):
    return noise.cells(w, h, k, seed)


def tuff(h, w, seed=5, q=1.0):
    """tuff material in the cream of this look: pink and gray horizontal strata, stains, grain, small holes. q = scale (screen height / 720)"""
    return stone.tuff(h, w, seed, q, tuple(TUFF.tolist()))


_shifted = engraving.shifted


carve = engraving.carve  # carves a mask into the stone, lit from one side


emboss = engraving.emboss  # the opposite: the mask stands out in relief


_written_mask = glyphs.written_mask  # _written_mask(W, H, s, x, y, T, pol, spacing=0.0, centre=True): the text as a float mask, to carve


# ---------------------------------------------------------------- place-name tablet
@functools.lru_cache(64)
def _tablet(tr, fr, H):
    """small engraved tuff tablet: the Turkish name in capitals, the French translation below. -> (BGR image, alpha, shadow)"""
    T1, T2 = 0.052, 0.046
    w1 = text_width(upper_case(tr), "lum", T1, 0.08) * H if tr else 0
    w2 = text_width(fr, "stone_it", T2) * H if fr else 0
    mg = int(H * 0.028)
    w = int(max(w1, w2) + 2 * mg + H * 0.01)
    h = int(H * ((T1 * 1.25 if tr else 0) + (T2 * 1.22 if fr else 0)) + 1.5 * mg)
    c = np.zeros((h, w), np.float32)
    y = mg * 0.75 / h
    if tr:
        c = np.maximum(c, _written_mask(w, h, upper_case(tr), mg / w, y + T1 * H * 0.80 / h, T1 * H / h, "lum", 0.08, False))
        y += T1 * 1.25 * H / h
    c2 = _written_mask(w, h, fr, mg / w, y + T2 * H * 0.74 / h, T2 * H / h, "stone_it", centre=False) if fr else c * 0
    p = tuff(h, w, 11, H / 720).copy() * 1.06
    al = np.zeros((h, w), np.float32)
    r = max(2, int(H * 0.006))
    cv2.rectangle(al, (r, r), (w - r - 1, h - r - 1), 1.0, -1)
    al = cv2.GaussianBlur(al, (0, 0), r * 0.55)
    border = np.clip(1 - al, 0, 1)
    p = (
        p * (1 - 0.30 * np.clip(_shifted(border, -r, -r) - border * 0, 0, 1)[..., None]) + (255 - p) * 0.22 * np.clip(_shifted(border, r, r), 0, 1)[..., None]
    )  # bevel: bright at the top left, dark at the bottom right
    p = carve(p, c, -2.3, max(1.5, H * 0.0035), background=0.30, shade=0.8, lum=0.45)
    p = carve(p, c2, -2.3, max(1.2, H * 0.0028), background=0.24, shade=0.7, lum=0.40)
    al = (al > 0.5).astype(np.float32)
    al = cv2.GaussianBlur(al, (0, 0), 0.8)
    return np.clip(p, 0, 255), al


def tablet(o, tr, fr, t, re, x=0.04, y=0.945):
    """places the tablet at the bottom left (bottom edge at y); it rises in 0.4 s and stays until the end of the shot"""
    if not (tr or fr):
        return o
    H, W = o.shape[:2]
    p, al = _tablet(tr, fr, H)
    h, w = al.shape
    e = plates.presence(t, re, 0.30, 0.45, 0.3)
    if e <= 0:
        return o
    x0, y0 = int(x * W), int(y * H - h + (1 - ease_out((t - 0.30) / 0.45, 3)) * H * 0.03)
    return plates.lay_float(o, p, al, x0, y0, e, int(H * 0.010))


class _Look:
    """what this look gives to the shared views: its framing, its grade, its tuff, the place name on its stone tablet"""

    def fit(s, n, W, H, z=1.0, anchor=None):
        return fitted(n, W, H, z, anchor)

    def finish(s, o):
        return bright_grade(o)

    def label(s, o, t, re):
        return tablet(o, s.tr, s.fr, t, re)

    def rock(s, H, W, seed, q):
        return tuff(H, W, seed, q)


class View(FullFrame):
    """full-screen photo that slowly moves forward (FullFrame from bright); the place name is engraved on a stone tablet, in Turkish and in French"""

    def __init__(s, n, tr=None, fr=None, **k):
        FullFrame.__init__(s, n, **k)
        s.tr, s.fr = tr, fr

    def image(s, t, d, W, H, under=None):
        return tablet(FullFrame.image(s, t, d, W, H), s.tr, s.fr, t, d - t)


# ---------------------------------------------------------------- engraved title
class Engraved(_Look, engraved_title.RakingLightTitle):
    """engraved title: a plate smoothed in the rock of the photo n, the Turkish word carved into it, its French translation below, a red dovecote frieze.
    The raking light turns during the shot: the shadows of the letters slide from one edge to the other."""

    fonts = ("lum", "stone_it")
    paint = property(lambda s: RED)  # the red of the dovecotes, read when the plate is made


# ---------------------------------------------------------------- rock openings
HOLES = {}  # name -> dict(mode="bright" | "sombre" | "poly", seed=(x, y), threshold=None, poly=[(x, y)…], filled=True, tenir=False)


@functools.lru_cache(24)
def hole(n, L=1600):
    """mask (float 0-1, size of the photo reduced to L) of the opening in a photo taken from inside a cave, with its settings HOLES[n].
    bright: the bright area that contains the seed point `seed` (backlit shot); sombre: the black area (shaft); poly: outline given by hand, refined by GrabCut"""
    return backlit_opening.opening_mask(photo(n, L), HOLES.get(n, {}), L / 1600)


class Crossing(_Look, backlit_opening.DiveThrough):
    """change of place by rushing into a real rock opening: the photo nr is taken from inside; its opening first shows its own landscape,
    then that of nd, and the camera dives in until nd fills the screen (the next shot picks up nd with a straight cut, start z 1.0)"""

    def settings(s, n):
        return HOLES.get(n, {})

    def read(s, n, L):
        return photo(n, L)

    def opening(s, n):
        return hole(n)


def check_holes(ns, f):
    """control sheet: each photo with its mask in red"""
    backlit_opening.control_sheet(ns, f, hole, photo)


HOLES.update(backlit_opening.settings_of("cappadocia"))  # the openings of the film this look was made for: examples/regions/cappadocia/openings.json


# ---------------------------------------------------------------- by lamplight
class Lamp(_Look, lamp_light.LampLight):
    """dark photo (underground city) discovered by lamplight: the rest is in the dark, the circle of warm light follows a path [(x, y)…] and ends up lighting everything a little"""


# ---------------------------------------------------------------- twin windows
PANELS = wall_frames.PANELS  # "2", "2g", "2d", "3", "3g", "3d": (x, y, width, height) of each window


class Mullions(_Look, wall_frames.MullionedPanels):
    """twin windows cut in the rock: two or three photos separated by a stone mullion that casts its shadow on them; they light up one after the other"""

    layouts = PANELS


# ---------------------------------------------------------------- shadow theater and frescoes
@functools.lru_cache(4)
def _dim_wall(n, W, H, k=0.80):
    return shadow_play.dim_wall(fitted(n, W, H, 1.05), k)


less_pink = skin.less_pink  # flash photos: pink-magenta skin brought back to a flesh tone


@functools.lru_cache(8)
def _fresco(n, W, H, height):
    """the whole photo, at screen size, with the flaking edge of a painted plaster; its mask of the people if there is one. -> (image, alpha, mask, (x0, y0, w, h))"""
    return shadow_play.fresco(photo(n, 2600), n, W, H, height, less_pink)


class Shadows(_Look, shadow_play.WallShadows):
    """shadow theater on the wall of a cave: the friends of the photo n first dance as shadows, by firelight (their cutout is used only as a silhouette);
    then the lamp rises and the whole photo appears at the same place, painted on the rock like a fresco with flaking plaster. shadow=0: the fresco alone; turn = degrees of slow rotation"""

    def __init__(s, n, rock_wall="NA_IMG2376", *a, **k):  # the cave wall of the film this look was made for
        shadow_play.WallShadows.__init__(s, n, rock_wall, *a, **k)

    def wall(s, n, W, H):
        return _dim_wall(n, W, H)

    def painting(s, n, W, H, height):
        return _fresco(n, W, H, height)


# ---------------------------------------------------------------- transition: the stone door
from atelier.wipes import crossing


@functools.lru_cache(2)
def _millstone(R):
    return crossing.millstone(R, tuff, _noise)


def millstone(A, B, e):
    """the stone door of the underground city rolls across the screen: behind it, the new image"""
    return crossing.rolling_disc(A, B, e, _millstone)


engine.EXTRA.update(millstone=millstone)


# ---------------------------------------------------------------- face check
def cut_faces(n, x0, y0, x1, y1, margin=(0.35, 0.55, 0.30)):
    """does the window (x0, y0, x1, y1), in fractions of the photo n, cut a face? A face entirely outside is not counted as cut. -> list of the cut faces"""
    profile = face_guard.Profile(left=margin[0], top=margin[1], right=1 + margin[0], bottom=1 + margin[2], min_area=0.0008, outside="face")
    return [[round(v, 2) for v in b] for b, _ in face_guard.cut_faces(n, (x0, y0, x1, y1), profile)]


window_of = window.fitted_window  # window_of(n, W, H, z=1.0, anchor=None): the window of the photo n shown by cad, in fractions of the photo


# ---------------------------------------------------------------- the engraved map
MAP = engraved_map.load()  # the map of the film this look was made for: examples/maps/engraved_cappadocia.json
PLACES, ROUTE = MAP["places"], MAP["route"]  # name: (lat, lon, side of the name); the stops in order
RIVERS, MOUNTS = MAP["rivers"], MAP["mounts"]  # [[(lat, lon), …]]; (lat, lon, width in degrees, height)
LAT0, LAT1, LONM = MAP["frame"]["lat0"], MAP["frame"]["lat1"], MAP["frame"]["lon_mid"]


def _xy(lat, lon, Wc, Hc):
    return engraved_map.xy(MAP["frame"], lat, lon, Wc, Hc)


class CarvedMap(engraved_map.EngravedMap):
    """the route map is an engraved tuff slab: the camera slowly moves closer, the red line (the paint of the dovecotes) goes from stage to stage.
    stages = (first, last) in ROUTE; views = [(u, lat, lon, zoom)] where zoom 1 = the whole slab, 3 = closest"""

    chart = MAP
    WATER, PAINT = BLUE, RED
    fonts = ("lum", "stone_it")  # names and title; captions
    # the tuff of this look, read when the slab is engraved
    stone = staticmethod(lambda h, w, seed, q: tuff(h, w, seed, q))
    noise = staticmethod(lambda h, w, k, seed: _noise(h, w, k, seed))
    carve = staticmethod(lambda o, c, ang, depth, **k: carve(o, c, ang, depth, **k))
    lettering = staticmethod(lambda W, H, s, x, y, T, font, spacing=0.0, centre=True: _written_mask(W, H, s, x, y, T, font, spacing, centre))
    upper = staticmethod(lambda s: upper_case(s))


def _slab(W, H):
    """the engraved slab, three times the size of the screen: relief of the mountains, river carved and painted blue, engraved names; and its two reductions"""
    return CarvedMap().slab(W, H)


class Gallery(Sequence):
    """Blender sequence of the dovecote (roc_galerie.py): the camera travels along the niches by lamplight and ends full frame on the last photo"""

    def __init__(s, name, tr=None, fr=None, until=0.62):
        Sequence.__init__(s, name)
        s.tr, s.fr, s.until = tr, fr, until

    def image(s, t, d, W, H, under=None):
        return tablet(Sequence.image(s, t, d, W, H).copy(), s.tr, s.fr, t - 0.6, s.until * d - t)


_whole_photo = pano_view.whole_photo  # _whole_photo(n, H): the very wide photo at the height of the frame


class Pano(View):
    """panorama (very wide photo): the camera travels along it over its full height, from x[0] to x[1]"""

    def __init__(s, n, tr=None, fr=None, x=(0.0, 1.0)):
        View.__init__(s, n, tr, fr)
        s.x = x

    def image(s, t, d, W, H, under=None):
        return tablet(bright_grade(pano_view.glide(_whole_photo(s.n, H), t, d, W, H, s.x)), s.tr, s.fr, t, d - t)
