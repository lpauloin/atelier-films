"""pote.py: « les copains d'abord » ("friends first"; Cappadocia, version B). The group of friends is the subject; Cappadocia is the setting.
Lettering: Turkish-red plates (Turkish word in capitals) and turquoise plates (French translation), large white capitals, kilim frieze.

Views:
- Vu: full-screen photo + place name;
- Titre: day card;
- Bandes: the group arrives in vertical strips;
- Divise: the screen splits on the beats, never empty;
- Refrain: freeze frame, the group photo becomes a print;
- Marche: the line of walkers crosses the screen, one photo per beat;
- Maton: photo-booth strip;
- Tourne: the circle of heads turns like the potter's wheel, in an Avanos plate;
- Danse: the photo sways on the beats;
- Grille: the screen fills up with tiles;
- Album: the group photos are laid down one by one;
- CarteAmis: route map on paper, with pinned prints;
- Boucle: montage looping on the beats, faster and faster;
- Portrait: upright portrait shown whole, with a word beside it.
Transitions: kilim, tour, claque (functions tr_kilim, tr_tour, tr_claque).
Every known face of the index is checked at each reframing: the alerts are in pote.ALERTES."""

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
from atelier.core.engine import lisse, sort, police
from atelier.core.photos import photo, vue, cadre, coller, IDX, D
from atelier.themes.rock_windows import maj, BRUT
from atelier.themes.bright import Plein, Coup, vif, _fond, _tirage, debout

ROUGE = (38, 26, 200)
TURQ = (146, 132, 8)
TURQ_CLAIR = (196, 186, 60)
BLANC = (250, 250, 250)
CREME = (214, 236, 246)
BRUN = (40, 52, 78)
ALERTES = face_guard.registry("pote")
GARDE = face_guard.Profile(left=0.10, top=0.30, right=1.10, bottom=1.12, min_area=0.0006, out_tol=0.004)  # the hair and the chin this style wants whole

# ---------- shared short-lived cache (the views keep nothing themselves: a 4K render fits in memory)
_RECENT = recent.Recent()
_M = _RECENT.items


def memo(cle, fab, taille=10):
    """the value kept under the key `cle`; made by fab() the first time, the oldest forgotten beyond `taille` values"""
    return _RECENT.get(cle, fab, taille)


# ---------- checked framing
fen = window.visible_window


def garde(n, f, ou=""):
    """records an alert if a face of the index (with its hair) is cut by the window f"""
    for b, _ in face_guard.cut_faces(n, f, GARDE):
        ALERTES.add(f"visage coupé {n} {ou} visage {[round(v, 2) for v in b[:4]]} fenêtre {[round(v, 2) for v in f]}")


def cadp(n, W, H, z=1.0, ancre=None, L=1920, ou=""):
    """photo n framed in W x H (like tuf.cad) from the photo read at size L, with the face check"""
    a = photo(n, L)
    return subject_crop.subject_crop(teinter(a, n) if n.startswith("V_") else a, n, W, H, z, ancre, lambda f: garde(n, f, ou))


LL = window.read_size


# ---------- lettering: colored plates, white capitals
_glyphes = glyphs.tight_mask  # _glyphes(texte, nom, T): mask of the text, cropped to the ink sideways


_lignes = glyphs.cap_lines  # _lignes(nom, T, bas): rows of the capitals (and of the descenders)


taille_plaque = plates.colour_plate_size  # taille_plaque(texte, T, nom, H) -> (width, height) in pixels


def plaque(o, texte, x, y, T, nom="gros", fond=ROUGE, coul=BLANC, e=1.0, a=1.0, centre=False, opa=0.94):
    """a colored plate with the text inside; (x, y) = top-left corner in fractions (or top center if `centre` is set); e = opening from left to right; a = opacity. -> (width, height) in pixels"""
    return plates.colour_plate(o, texte, x, y, T, nom, fond, coul, e, a, centre, opa)


def etiq(o, tr, fr, t, re, x=0.045, y=0.775, T=0.064, centre=False, droite=False):
    """place name in two languages: red plate (Turkish, capitals), turquoise plate below (French)"""
    a = min(1.0, max(0.0, re / 0.25))
    if a <= 0 or t <= 0 or not (tr or fr):
        return o
    H, W = o.shape[:2]
    if tr:
        xx = 1 - x - taille_plaque(maj(tr), T, "gros", H)[0] / W if droite else x
        w, h = plaque(o, maj(tr), xx, y, T, "gros", ROUGE, BLANC, sort(t / 0.28, 3), a, centre)
        y += h / H + 0.006
    if fr:
        xx = 1 - x - taille_plaque(fr, T * 0.68, "demi", H)[0] / W if droite else x
        plaque(o, fr, xx, y, T * 0.68, "demi", TURQ, BLANC, sort((t - 0.22) / 0.28, 3), a, centre)
    return o


@functools.lru_cache(8)
def kilim(w, h):
    """kilim frieze: red and turquoise teeth on a cream background, brown rules"""
    o = np.zeros((h, w, 3), np.uint8)
    o[:] = CREME
    n = max(2, round(w / (h * 0.9)))
    p = w / n
    for i in range(n):
        x0, x1 = i * p, (i + 1) * p
        c = ROUGE if i % 2 == 0 else TURQ
        cv2.fillPoly(o, [np.int32([[x0, h * 0.88], [(x0 + x1) / 2, h * 0.12], [x1, h * 0.88]])], c, cv2.LINE_AA)
        cv2.fillPoly(o, [np.int32([[(x0 + x1) / 2 - p * 0.16, h * 0.88], [(x0 + x1) / 2, h * 0.56], [(x0 + x1) / 2 + p * 0.16, h * 0.88]])], CREME, cv2.LINE_AA)
    e = max(1, h // 14)
    o[:e] = BRUN
    o[h - e :] = BRUN
    return o


# ---------- what this look gives to the shared views (atelier/views): read when a frame is drawn
class _Look:
    """the graded, checked photo of this look, its plates in two languages, its prints, its colours and its kilim"""

    main, second, ink = property(lambda s: ROUGE), property(lambda s: TURQ), property(lambda s: BLANC)  # title card
    colours, line = property(lambda s: (ROUGE, CREME, TURQ)), property(lambda s: BLANC)  # strips
    ground = border = paper = beads = property(lambda s: BLANC)
    rim, lines = property(lambda s: TURQ), property(lambda s: ROUGE)  # the plate of the potter's wheel

    def read(s, n, L):
        return photo(n, L)

    def check(s, n, f, what=""):
        garde(n, f, what)

    def crop(s, n, W, H, z=1.0, ancre=None, what="", L=None):
        return cadp(n, W, H, z, ancre, L or LL(W, H), what)

    def finish(s, a):
        return vif(a)

    def caption(s, o, t, re, **place):
        return etiq(o, s.tr, s.fr, t, re, **place)

    def remember(s, key, make, size=10):
        return memo(key, make, size)

    def backdrop(s, n, W, H, k=0.62, flou=6):
        return _fond(n, W, H, k, flou)

    def print_of(s, n, hp):
        return _tirage(n, hp)

    def frieze(s, w, h):
        return kilim(w, h)

    def upper(s, text):
        return maj(text)

    def plate(s, o, text, x, y, T, font, colour, e=1.0, a=1.0, centre=False, opa=0.94):
        return plaque(o, text, x, y, T, font, colour, BLANC, e, a, centre, opa)

    def plate_size(s, text, T, font, H):
        return taille_plaque(text, T, font, H)


# ---------- simple views
class Vu(Plein):
    """full-screen photo (Plein from tropique) with the place name in two languages"""

    def __init__(s, n, tr=None, fr=None, droite=False, **k):
        Plein.__init__(s, n, **k)
        s.tr, s.fr, s.droite = tr, fr, droite

    def image(s, t, d, W, H, dessous=None):
        a = photo(s.n, LL(W, H))
        h, w = a.shape[:2]
        cx, cy, zm = cadre(s.n, w / h)
        if s.ancre:
            cx, cy = s.ancre
            zm = 9.0
        if not s.pan and not s.tilt:
            garde(s.n, fen(w, h, W, H, cx, cy, max(1.0, min(max(s.z), zm))), "Vu")
        return etiq(Plein.image(s, t, d, W, H), s.tr, s.fr, t - 0.35, d - t - 0.25, droite=s.droite)


class Titre(_Look, title_card.PlateTitle):
    """day card: the photo, the day in small letters (turquoise), the place name very large (red), its translation (turquoise), a kilim frieze"""


class Bandes(_Look, split_grid.LiftingStrips):
    """the group arrives in vertical strips: the screen is first striped red / cream / turquoise, each strip lifts to reveal a friend, from left to right, in time with the music. coupes = x positions (fractions of the screen) between two people"""


class Divise(_Look, split_grid.SqueezedPanels):
    """the screen splits on the beats: the first photo is full frame, the second enters from the right and squeezes it, then the third. Never an empty screen. ancres = {name: (cx, cy)}"""


class Refrain(_Look, print_shots.Snapshot):
    """freeze frame: the group photo full frame, a flash, and it becomes a whole print laid askew on its own backdrop. It is the refrain of the film (one per day)."""


class Marche(_Look, beat_cuts.PushedWalk):
    """the line of walkers crosses the screen: one photo per beat, each pushes the previous one to the left (motion blur), and drifts gently in the walking direction"""


class Maton(_Look, print_shots.BoothStrip):
    """photo-booth strip: four upright frames in a white strip laid askew; each frame is revealed on a beat, in a flash"""


# ---------- the evening
class Tourne(_Look, turning_plate.TurningPlate):
    """the circle of heads turns like the potter's wheel: the photo is in an Avanos plate (turquoise rim, white beads, red line) that makes a sixth of a turn per beat. c = center (fractions of the photo), r = radius (fraction of the height)"""

    def outside(s, b):
        ALERTES.add(f"visage hors de l'assiette {s.n} {[round(v, 2) for v in b[:4]]}")


class Danse(_Look, beat_cuts.SwayOnBeat):
    """the photo sways on the beats (once to the left, once to the right) and comes closer in steps; crans = successive zooms"""


_SPIRALE = split_grid.SPIRAL  # order in which the tiles arrive, by number of tiles


class Grille(_Look, split_grid.PoppingGrid):
    """the screen fills up: the tiles arrive one per beat (or half beat) on a darkened background photo, the last one in the middle; then they all beat time"""

    orders = property(lambda s: _SPIRALE)

    def word_tile(s, cw, ch):
        """the middle tile carries the text: red, the Turkish word; turquoise band, the French"""
        c = np.zeros((ch, cw, 3), np.uint8)
        c[:] = ROUGE
        T = 0.36
        while taille_plaque(maj(s.tr), T, "gros", ch)[0] > cw * 0.92:
            T *= 0.95
        plaque(c, maj(s.tr), 0.5, 0.16, T, "gros", ROUGE, BLANC, 1.0, 1.0, True, 1.0)
        c[int(ch * 0.66) :] = TURQ
        plaque(c, s.fr, 0.5, 0.70, 0.19, "demi", TURQ, BLANC, 1.0, 1.0, True, 1.0)
        return c


class Album(_Look, print_shots.AlbumSpread):
    """tender ending: the group photos of the trip are laid down one by one like prints, around the word; slow"""


# ---------- transitions
from atelier.wipes import accents, band_sweep, camera_moves


def tr_kilim(A, B, e):
    """a kilim frieze crosses the screen from left to right and leaves the new image behind it"""
    return band_sweep.frieze(A, B, e, lambda H, bw: np.ascontiguousarray(np.rot90(kilim(H, bw))))


tr_tour = camera_moves.spin  # spin of the wheel (to go from the potter's wheel to the evening)
tr_claque = accents.settle  # hard cut on the beat: the new image arrives slightly too close and settles (no white flash)


engine.EXTRA.update(kilim=tr_kilim, tour=tr_tour, claque=tr_claque)

# ---------- tint: global white balance per photo (blue flash of the evenings, purple backlight); never a local retouch
TEINTE = {}
from atelier.image import enhance

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
tuf = rock_windows
ameliorer = enhance


peau_douce = skin.soft  # over-saturated flesh tones held back, on the true skin hue only, with a smoothed map


enhance.peau = peau_douce


def _mieux_b(a, n):
    """enhancement of the atelier with the soft skin above; cache specific to this version (work/mieux_b)"""
    return enhance_cache.enhanced(a, n, f"{D}/work/mieux_b", BRUT)


_mieux_tuf = _mieux_b


def teinter(a, n):
    """the photo with the tint its name has in TEINTE: (b, g, r[, saturation])"""
    return per_photo.tint(a, TEINTE[n]) if TEINTE.get(n) else a


def _mieux(a, n):
    return teinter(_mieux_tuf(a, n), n)


photos.MIEUX = _mieux


# ---------- the friends' map: paper, shaded relief, blue river, red line, pinned prints
def _nom(o, texte, x, y, T, cote="d", a=1.0, coul=BRUN, nom="bask", halo=CREME):
    """name written directly on the map: dark letters, light halo. (x, y) in pixels = anchor point; cote: d (to the right), g (to the left), h (above, centered), b (below, centered)"""
    friends_map.write_name(o, texte, x, y, T, cote, a, coul, nom, halo, _glyphes, memo)


def _dessin(o, genre, x, y, u):
    """small ink drawings on the map: fairy chimneys (light cone, brown cap), striped hot-air balloon"""
    friends_map.sketch(o, genre, x, y, u, BRUN, ROUGE, CREME, TURQ)


class CarteAmis(friends_map.FriendsMap):
    """route map on paper. etapes = [(name, (lat, lon), side of the name, zoom, print or None, (dx, dy) of the print in screen heights)]; monts = [(name, (lat, lon), height, width in degrees)];
    fleuves = [(name or None, [(lat, lon), …])]; the camera starts from the overall view, slowly follows the line and moves closer where the stages are close together"""

    RED, TEAL, CREAM, BROWN, WHITE = ROUGE, TURQ, CREME, BRUN, BLANC
    # what the look brings to the map, read when a frame is drawn
    remember = staticmethod(lambda cle, fab, taille=10: memo(cle, fab, taille))
    glyphs = staticmethod(lambda texte, nom, T: _glyphes(texte, nom, T))
    print_of = staticmethod(lambda n, h: _tirage(n, h))
    label = staticmethod(lambda o, tr, fr, t, re, **k: etiq(o, tr, fr, t, re, **k))


class Boucle(_Look, beat_cuts.BeatCuts):
    """montage looping on the beats: the same photos come back, faster and faster; each arrives slightly too close and settles. plans = [(name, beats), …]"""


class Portrait(_Look, print_shots.SidePrint):
    """fine upright portrait shown whole: the print on one side, on its own blurred backdrop, the word on the other side (for the guide, for the girls)"""
