"""colour_plates.py: « les copains d'abord » ("friends first"; Cappadocia, version B). The group of friends is the subject; Cappadocia is the setting.
Lettering: Turkish-red plates (Turkish word in capitals) and turquoise plates (French translation), large white capitals, kilim frieze.

Views:
- View: full-screen photo + place name;
- Titre: day card;
- Strips: the group arrives in vertical strips;
- Divided: the screen splits on the beats, never empty;
- Refrain: freeze frame, the group photo becomes a print;
- Walk: the line of walkers crosses the screen, one photo per beat;
- PhotoBooth: photo-booth strip;
- Turn: the circle of heads turns like the potter's wheel, in an Avanos plate;
- Dance: the photo sways on the beats;
- Grille: the screen fills up with tiles;
- Album: the group photos are laid down one by one;
- MapOfFriends: route map on paper, with pinned prints;
- Loop: montage looping on the beats, faster and faster;
- Portrait: upright portrait shown whole, with a word beside it.
Transitions: kilim, tour, claque (functions tr_kilim, tr_spin, tr_slap).
Every known face of the index is checked at each reframing: the alerts are in colour_plates.ALERTS."""

import cv2, numpy as np, math, functools, os
from atelier import project
from PIL import Image, ImageDraw
from atelier.core import engine
from atelier.core import photos
from atelier.themes import rock_windows
from atelier.grading import enhance_cache, per_photo, skin
from atelier.framing import face_guard, window
from atelier.text import glyphs, plates
from atelier.compose import paste
from atelier.maps import friends_map
from atelier.compose import recent
from atelier.framing import subject_crop
from atelier.views import beat_cuts, print_shots, split_grid, title_card, turning_plate
from atelier.core.engine import smooth, ease_out, font
from atelier.core.photos import photo, view, framing, IDX, D
from atelier.themes.rock_windows import upper_case, RAW
from atelier.themes.bright import FullFrame, Punch, bright_grade, _background, _print, upright

RED = (38, 26, 200)
TURQ = (146, 132, 8)
TURQ_LIGHT = (196, 186, 60)
WHITE = (250, 250, 250)
CREAM = (214, 236, 246)
BROWN = (40, 52, 78)
ALERTS = face_guard.registry("colour_plates")
GUARD = face_guard.Profile(left=0.10, top=0.30, right=1.10, bottom=1.12, min_area=0.0006, out_tol=0.004)  # the hair and the chin this style wants whole

# ---------- shared short-lived cache (the views keep nothing themselves: a 4K render fits in memory)
_RECENT = recent.Recent()
_M = _RECENT.items


def memo(key, maker, size=10):
    """the value kept under the key `key`; made by maker() the first time, the oldest forgotten beyond `size` values"""
    return _RECENT.get(key, maker, size)


# ---------- checked framing
visible_window = window.visible_window


def guard(n, f, ou=""):
    """records an alert if a face of the index (with its hair) is cut by the window f"""
    for b, _ in face_guard.cut_faces(n, f, GUARD):
        ALERTS.add(f"visage coupé {n} {ou} visage {[round(v, 2) for v in b[:4]]} fenêtre {[round(v, 2) for v in f]}")


def fitted_p(n, W, H, z=1.0, anchor=None, L=1920, ou=""):
    """photo n framed in W x H (like rock_windows.fitted) from the photo read at size L, with the face check"""
    a = photo(n, L)
    return subject_crop.subject_crop(apply_tint(a, n) if n.startswith("V_") else a, n, W, H, z, anchor, lambda f: guard(n, f, ou))


LL = window.read_size


# ---------- lettering: colored plates, white capitals
_glyphs = glyphs.tight_mask  # _glyphs(text, name, T): mask of the text, cropped to the ink sideways


_cap_lines = glyphs.cap_lines  # _cap_lines(name, T, bas): rows of the capitals (and of the descenders)


colour_plate_size = plates.colour_plate_size  # colour_plate_size(text, T, name, H) -> (width, height) in pixels


def plate(o, text, x, y, T, name="big", background=RED, colour=WHITE, e=1.0, a=1.0, centre=False, opa=0.94):
    """a colored plate with the text inside; (x, y) = top-left corner in fractions (or top center if `centre` is set); e = opening from left to right; a = opacity. -> (width, height) in pixels"""
    return plates.colour_plate(o, text, x, y, T, name, background, colour, e, a, centre, opa)


def place_label(o, tr, fr, t, re, x=0.045, y=0.775, T=0.064, centre=False, right=False):
    """place name in two languages: red plate (Turkish, capitals), turquoise plate below (French)"""
    a = min(1.0, max(0.0, re / 0.25))
    if a <= 0 or t <= 0 or not (tr or fr):
        return o
    H, W = o.shape[:2]
    if tr:
        xx = 1 - x - colour_plate_size(upper_case(tr), T, "big", H)[0] / W if right else x
        w, h = plate(o, upper_case(tr), xx, y, T, "big", RED, WHITE, ease_out(t / 0.28, 3), a, centre)
        y += h / H + 0.006
    if fr:
        xx = 1 - x - colour_plate_size(fr, T * 0.68, "demi", H)[0] / W if right else x
        plate(o, fr, xx, y, T * 0.68, "demi", TURQ, WHITE, ease_out((t - 0.22) / 0.28, 3), a, centre)
    return o


@functools.lru_cache(8)
def kilim(w, h):
    """kilim frieze: red and turquoise teeth on a cream background, brown rules"""
    o = np.zeros((h, w, 3), np.uint8)
    o[:] = CREAM
    n = max(2, round(w / (h * 0.9)))
    p = w / n
    for i in range(n):
        x0, x1 = i * p, (i + 1) * p
        c = RED if i % 2 == 0 else TURQ
        cv2.fillPoly(o, [np.int32([[x0, h * 0.88], [(x0 + x1) / 2, h * 0.12], [x1, h * 0.88]])], c, cv2.LINE_AA)
        cv2.fillPoly(o, [np.int32([[(x0 + x1) / 2 - p * 0.16, h * 0.88], [(x0 + x1) / 2, h * 0.56], [(x0 + x1) / 2 + p * 0.16, h * 0.88]])], CREAM, cv2.LINE_AA)
    e = max(1, h // 14)
    o[:e] = BROWN
    o[h - e :] = BROWN
    return o


# ---------- what this look gives to the shared views (atelier/views): read when a frame is drawn
class _Look:
    """the graded, checked photo of this look, its plates in two languages, its prints, its colours and its kilim"""

    main, second, ink = property(lambda s: RED), property(lambda s: TURQ), property(lambda s: WHITE)  # title card
    colours, line = property(lambda s: (RED, CREAM, TURQ)), property(lambda s: WHITE)  # strips
    ground = border = paper = beads = property(lambda s: WHITE)
    rim, lines = property(lambda s: TURQ), property(lambda s: RED)  # the plate of the potter's wheel

    def read(s, n, L):
        return photo(n, L)

    def check(s, n, f, what=""):
        guard(n, f, what)

    def crop(s, n, W, H, z=1.0, anchor=None, what="", L=None):
        return fitted_p(n, W, H, z, anchor, L or LL(W, H), what)

    def finish(s, a):
        return bright_grade(a)

    def caption(s, o, t, re, **place):
        return place_label(o, s.tr, s.fr, t, re, **place)

    def remember(s, key, make, size=10):
        return memo(key, make, size)

    def backdrop(s, n, W, H, k=0.62, blur=6):
        return _background(n, W, H, k, blur)

    def print_of(s, n, hp):
        return _print(n, hp)

    def frieze(s, w, h):
        return kilim(w, h)

    def upper(s, text):
        return upper_case(text)

    def plate(s, o, text, x, y, T, font, colour, e=1.0, a=1.0, centre=False, opa=0.94):
        return plate(o, text, x, y, T, font, colour, WHITE, e, a, centre, opa)

    def plate_size(s, text, T, font, H):
        return colour_plate_size(text, T, font, H)


# ---------- simple views
class View(FullFrame):
    """full-screen photo (FullFrame from bright) with the place name in two languages"""

    def __init__(s, n, tr=None, fr=None, right=False, **k):
        FullFrame.__init__(s, n, **k)
        s.tr, s.fr, s.right = tr, fr, right

    def image(s, t, d, W, H, under=None):
        a = photo(s.n, LL(W, H))
        h, w = a.shape[:2]
        cx, cy, zm = framing(s.n, w / h)
        if s.anchor:
            cx, cy = s.anchor
            zm = 9.0
        if not s.pan and not s.tilt:
            guard(s.n, visible_window(w, h, W, H, cx, cy, max(1.0, min(max(s.z), zm))), "View")
        return place_label(FullFrame.image(s, t, d, W, H), s.tr, s.fr, t - 0.35, d - t - 0.25, right=s.right)


class Title(_Look, title_card.PlateTitle):
    """day card: the photo, the day in small letters (turquoise), the place name very large (red), its translation (turquoise), a kilim frieze"""


class Strips(_Look, split_grid.LiftingStrips):
    """the group arrives in vertical strips: the screen is first striped red / cream / turquoise, each strip lifts to reveal a friend, from left to right, in time with the music. cuts = x positions (fractions of the screen) between two people"""


class Divided(_Look, split_grid.SqueezedPanels):
    """the screen splits on the beats: the first photo is full frame, the second enters from the right and squeezes it, then the third. Never an empty screen. anchors = {name: (cx, cy)}"""


class Refrain(_Look, print_shots.Snapshot):
    """freeze frame: the group photo full frame, a flash, and it becomes a whole print laid askew on its own backdrop. It is the refrain of the film (one per day)."""


class Walk(_Look, beat_cuts.PushedWalk):
    """the line of walkers crosses the screen: one photo per beat, each pushes the previous one to the left (motion blur), and drifts gently in the walking direction"""


class PhotoBooth(_Look, print_shots.BoothStrip):
    """photo-booth strip: four upright frames in a white strip laid askew; each frame is revealed on a beat, in a flash"""


# ---------- the evening
class Turn(_Look, turning_plate.TurningPlate):
    """the circle of heads turns like the potter's wheel: the photo is in an Avanos plate (turquoise rim, white beads, red line) that makes a sixth of a turn per beat. c = center (fractions of the photo), r = radius (fraction of the height)"""

    def outside(s, b):
        ALERTS.add(f"visage hors de l'assiette {s.n} {[round(v, 2) for v in b[:4]]}")


class Dance(_Look, beat_cuts.SwayOnBeat):
    """the photo sways on the beats (once to the left, once to the right) and comes closer in steps; notches = successive zooms"""


_SPIRAL = split_grid.SPIRAL  # order in which the tiles arrive, by number of tiles


class Grid(_Look, split_grid.PoppingGrid):
    """the screen fills up: the tiles arrive one per beat (or half beat) on a darkened background photo, the last one in the middle; then they all beat time"""

    orders = property(lambda s: _SPIRAL)

    def word_tile(s, cw, ch):
        """the middle tile carries the text: red, the Turkish word; turquoise band, the French"""
        c = np.zeros((ch, cw, 3), np.uint8)
        c[:] = RED
        T = 0.36
        while colour_plate_size(upper_case(s.tr), T, "big", ch)[0] > cw * 0.92:
            T *= 0.95
        plate(c, upper_case(s.tr), 0.5, 0.16, T, "big", RED, WHITE, 1.0, 1.0, True, 1.0)
        c[int(ch * 0.66) :] = TURQ
        plate(c, s.fr, 0.5, 0.70, 0.19, "demi", TURQ, WHITE, 1.0, 1.0, True, 1.0)
        return c


class Album(_Look, print_shots.AlbumSpread):
    """tender ending: the group photos of the trip are laid down one by one like prints, around the word; slow"""


# ---------- transitions
from atelier.wipes import accents, band_sweep, camera_moves


def tr_kilim(A, B, e):
    """a kilim frieze crosses the screen from left to right and leaves the new image behind it"""
    return band_sweep.frieze(A, B, e, lambda H, bw: np.ascontiguousarray(np.rot90(kilim(H, bw))))


tr_spin = camera_moves.spin  # spin of the wheel (to go from the potter's wheel to the evening)
tr_slap = accents.settle  # hard cut on the beat: the new image arrives slightly too close and settles (no white flash)


engine.EXTRA.update(kilim=tr_kilim, spin=tr_spin, slap=tr_slap)

# ---------- tint: global white balance per photo (blue flash of the evenings, purple backlight); never a local retouch
TINT = {}
from atelier.image import enhance

# names from before the translation, for montages that star-import this module


soft_skin = skin.soft  # over-saturated flesh tones held back, on the true skin hue only, with a smoothed map


enhance.soften_skin = soft_skin


def _enhanced_b(a, n):
    """enhancement of the atelier with the soft skin above; cache specific to this version (work/enhanced_b)"""
    return enhance_cache.enhanced(a, n, f"{D}/work/enhanced_b", RAW)


def apply_tint(a, n):
    """the photo with the tint its name has in TINT: (b, g, r[, saturation])"""
    return per_photo.tint(a, TINT[n]) if TINT.get(n) else a


def _enhanced(a, n):
    return apply_tint(_enhanced_b(a, n), n)


photos.IMPROVE = _enhanced


# ---------- the friends' map: paper, shaded relief, blue river, red line, pinned prints
def _name(o, text, x, y, T, side="d", a=1.0, colour=BROWN, name="bask", halo=CREAM):
    """name written directly on the map: dark letters, light halo. (x, y) in pixels = anchor point; cote: d (to the right), g (to the left), h (above, centered), b (below, centered)"""
    friends_map.write_name(o, text, x, y, T, side, a, colour, name, halo, _glyphs, memo)


def _drawing(o, kind, x, y, u):
    """small ink drawings on the map: fairy chimneys (light cone, brown cap), striped hot-air balloon"""
    friends_map.sketch(o, kind, x, y, u, BROWN, RED, CREAM, TURQ)


class MapOfFriends(friends_map.FriendsMap):
    """route map on paper. stages = [(name, (lat, lon), side of the name, zoom, print or None, (dx, dy) of the print in screen heights)]; mounts = [(name, (lat, lon), height, width in degrees)];
    rivers = [(name or None, [(lat, lon), …])]; the camera starts from the overall view, slowly follows the line and moves closer where the stages are close together"""

    RED, TEAL, CREAM, BROWN, WHITE = RED, TURQ, CREAM, BROWN, WHITE
    # what the look brings to the map, read when a frame is drawn
    remember = staticmethod(lambda key, maker, size=10: memo(key, maker, size))
    glyphs = staticmethod(lambda text, name, T: _glyphs(text, name, T))
    print_of = staticmethod(lambda n, h: _print(n, h))
    label = staticmethod(lambda o, tr, fr, t, re, **k: place_label(o, tr, fr, t, re, **k))


class Loop(_Look, beat_cuts.BeatCuts):
    """montage looping on the beats: the same photos come back, faster and faster; each arrives slightly too close and settles. shots = [(name, beats), …]"""


class Portrait(_Look, print_shots.SidePrint):
    """fine upright portrait shown whole: the print on one side, on its own blurred backdrop, the word on the other side (for the guide, for the girls)"""
