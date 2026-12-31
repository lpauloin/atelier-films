"""brousse.py: the views of the Madagascar film — full-frame reportage (photos, videos) + animated chapter cards and collages in the manner of printed cloth.
Each view has image(t, d, W, H, under) as in engine.py.
Views: Vid (prepared video clip), Carton (animated chapter card), Collage (cutout subjects popping up as stickers on the beats), Prints (whole photos laid on the cloth like paper prints), Vedette (animal kept sharp while the background softens and darkens), Souvenir (video, then freeze frame that becomes a print), Route (map of the journey: paper-cut island, today's leg is drawn and the vehicle moves along it), wall (full-screen wall of images revealed one after the other), Mosaic (wall of faces, one tile per beat).
Framing helpers: taille, faces, subject, framing, coupe. The style registers itself in the engine at the end of the module (font, look, cloth transitions)."""

import cv2, numpy as np, os, math, functools, subprocess, json
from PIL import Image, ImageDraw
from atelier.core import engine
from atelier.core.engine import *
from atelier.core.engine import _layers, _ease_in_out
from atelier.views import clip_view, freeze_print
from atelier.themes import cloth_motifs
from atelier.text import glyphs, plates
from atelier.compose import easing, paste, stickers
from atelier.framing import subject_box
from atelier.views import collage as collage_view, cutout_hero, face_mosaic, prints, tile_wall
from atelier.maps import cutout_map
from atelier.themes.cloth_motifs import LATERITE, MANGO, LAGOON, IND, LEAF_GREEN, PAP, BLK
from atelier.grading import looks
from atelier.textures import vignette

# names from before the translation, for montages that star-import this module

NAMES = {os.path.splitext(f)[0]: f for f in os.listdir(D + "/originals")}


def F(n):
    return NAMES[n] if n in NAMES else n


text_sticker = (
    glyphs.sticker
)  # text_sticker(txt, T, coul, shadow, name="phosphate"): painted lettering -> sticker (premultiplied rgb, alpha), hard offset shadow


pop = easing.pop  # pop(u): a sticker appearing: grows fast, overshoots a little, settles


def banner(o, txt, t, re, colour=IND, x=0.045, y=0.90, size=0.064):
    """place name: solid label plate, cream letters, slides in from the left; always inside the frame"""
    return plates.band(o, txt, t, re, colour, x, y, size, BLK, PAP)


class Vid(clip_view.PreparedClip):
    """prepared video clip (work/clips/<name>.mp4): start (s), speed; the frames are extracted once as JPEG"""


class TitleCard:
    """animated chapter card: flat colour, two friezes that come in, painted title that drops letter by letter, illustrations that pop up"""

    def __init__(s, colour, title, subtitle=None, elements=(), k=0, title_colour=MANGO, tx=None):
        s.colour, s.title, s.subtitle, s.elements, s.k, s.ct, s.tx = colour, title, subtitle, elements, k, title_colour, tx

    def image(s, t, d, W, H, under=None):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.colour
        b = int(H * 0.11)
        f = cloth_motifs.band(W, b, s.k)
        e = ease_out(t / 0.4, 3)
        g = max(3, int(H * 0.008))
        dx = int((1 - e) * W)
        yb = int(-b + e * b)
        o[max(0, yb) : yb + b] = np.roll(f, -dx, 1)[max(0, -yb) :]
        o[H - b - yb : H - max(0, yb)] = np.roll(f[::-1], dx, 1)[: b + min(0, yb) if yb < 0 else b]
        if e > 0.98:
            o[b : b + g] = PAP
            o[H - b - g : H - b] = PAP
        for i, (n, cx, cy, hh, an) in enumerate(s.elements):  # jerky motion, like cut-out paper
            o = stickers.pop_sticker(o, lambda n=n: cloth_motifs.element(n), cx, cy, hh, an, t, 0.35, 0.16 * i, 0.30, (3.0, 9, i * 2), 1.1, 0.35)
        x = s.tx if s.tx is not None else (0.5 if not s.elements else 0.36)
        words = s.title
        T = int(H * (0.17 if len(words) <= 11 else 0.17 * 11 / len(words)))
        u = (t - 0.18) / 0.28
        if u > 0:
            st = text_sticker(words, T, s.ct, BLK)
            o = cloth_motifs.lay(o, st, x, 0.47 + 0.03 * (1 - ease_out(u, 3)), st[0].shape[0] / H * pop(u), 0, 0)
        if s.subtitle and t > 0.6:
            st = text_sticker(s.subtitle, int(H * 0.066), PAP, None, "din")
            a = min(1.0, (t - 0.6) / 0.25)
            o = cloth_motifs.lay(o, (st[0] * a, st[1] * a), x, 0.635, st[0].shape[0] / H, 0, 0)
        return cloth_motifs.finish(o)


class Collage(collage_view.StickerCollage):
    """collage: flat colour + one frieze + cutout subjects as stickers that pop up one after the other (on the beats); subjects = [(photo, cx, cy, height, angle)]"""

    def ground(s, W, H):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.colour
        b = int(H * 0.09)
        o[H - b :] = cloth_motifs.band(W, b, s.k)
        o[H - b - max(3, int(H * 0.008)) : H - b] = PAP
        return o

    def sticker_of(s, n):
        return _subject(n)

    def draw_title(s, o, t):
        H = o.shape[0]
        st = text_sticker(s.title, int(H * s.tpos[2]), MANGO if s.colour != MANGO else IND, BLK)
        return cloth_motifs.lay(o, st, s.tpos[0], s.tpos[1], st[0].shape[0] / H * pop((t - 0.15) / 0.28), 0, 0)

    def finish(s, o):
        return cloth_motifs.finish(o)


@functools.lru_cache(24)
def _subject(n):
    a = layers.grade(cv2.imread(f"{D}/originals/{F(n)}"))
    m = cv2.imread(f"{D}/work/masks/{n}.png", 0)
    e = 1600 / max(a.shape[:2])
    if e < 1:
        a = cv2.resize(a, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    return cloth_motifs.sticker(a, m)


@functools.lru_cache(40)
def _print(n, hp):
    a = cv2.imread(f"{D}/originals/{F(n)}")
    e = hp / a.shape[0]
    a = layers.grade(cv2.resize(a, None, fx=e, fy=e, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LANCZOS4))
    a = cv2.addWeighted(a, 1.15, cv2.GaussianBlur(a, (0, 0), 1.3), -0.15, 0)
    return stickers.as_print(a, int(0.028 * hp), PAP)


class Prints(prints.PoppedPrints):
    """photos shown WHOLE, like prints laid on the cloth (1 to 3 side by side, vertical or horizontal); they drop one after the other, slightly askew"""

    colour = LAGOON

    def ground(s, W, H):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.colour
        b = int(H * 0.07)
        o[:b] = cloth_motifs.band(W, b, s.k)
        o[b : b + max(3, int(H * 0.007))] = PAP
        return o

    def size_of(s, n):
        return size(n)

    def print_of(s, n, hp):
        return _print(n, hp)

    def finish(s, o):
        return cloth_motifs.finish(o)


class Star(cutout_hero.SharpSubject):
    """animal featured WITHOUT moving it: it stays sharp, the background softens and darkens a little (depth of field), clean tracking move.
    No layers sliding over one another -> no halo and no hole around the animal."""


_soft_mask = cutout_hero.soft_mask


# ---------- newer techniques: "souvenir" freeze frame, map of the journey, wall of images, wall of faces
def _background(W, H, colour, k=1, top=False):
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = colour
    b = int(H * 0.075)
    g = max(3, int(H * 0.007))
    if top:
        o[:b] = cloth_motifs.band(W, b, k)
        o[b : b + g] = PAP
    else:
        o[H - b :] = cloth_motifs.band(W, b, k)
        o[H - b - g : H - b] = PAP
    return o


def _as_print(a, mg=0.022):
    return stickers.as_print(a, int(mg * a.shape[0]), PAP)


class Souvenir(freeze_print.FreezePrint, Vid):
    """the video plays, then FREEZE FRAME: burst of flash, the frame becomes a print that lands askew on the cloth (optional painted caption)"""

    def __init__(s, name, start, freeze, colour=LAGOON, k=1, legend=None, speed=1.0, angle=-3.0):
        Vid.__init__(s, name, start, speed)
        s.freeze, s.colour, s.k, s.leg, s.an = freeze, colour, k, legend, angle

    def play(s, t, d, W, H):
        return Vid.image(s, t, d, W, H)

    def backdrop(s, W, H):
        return _background(W, H, s.colour, s.k)

    def mount(s, a):
        return _as_print(a)

    def lay(s, o, sticker, x, y, height, angle, shadow):
        return cloth_motifs.lay(o, sticker, x, y, height, angle, shadow)

    def caption(s, H):
        return text_sticker(s.leg, int(H * 0.075), MANGO if s.colour != MANGO else IND, BLK)

    def finish(s, o):
        return cloth_motifs.finish(o)


# the journey of the Madagascar film: examples/maps/island_loop.json
_JOURNEY = cutout_map.journey()
STAGES = dict(_JOURNEY["places"])
JOURNEY = list(_JOURNEY["route"])


def _din(T):
    return cloth_motifs.font(T, "din")


def _island(W, H, S, cx, cy, colour):
    return cutout_map.island(D + "/" + _JOURNEY["island"], W, H, S, cx, cy, colour)


def _label(o, txt, x, y, T, colour=IND, e=1.0):
    """label plate centred above the point (x, y) px; stays inside the frame"""
    return cutout_map.plate(o, txt, x, y, T, colour, e, _din, PAP, BLK)


class Route(cutout_map.CutoutRoute):
    """map of the journey: the island in cut-out paper, the route already travelled as a dotted line, today's leg is drawn and the vehicle moves to the stop, whose name pops up"""

    sea, line, dark, reached, plate_left, plate_reached = LAGOON, PAP, BLK, MANGO, IND, LATERITE
    font = staticmethod(_din)

    def stops(s):
        return STAGES, JOURNEY

    def strip(s, W, h):
        return cloth_motifs.band(W, h, s.k)

    def vehicle(s, name):
        return cloth_motifs.element(name)

    def appear(s, u):
        return pop(u)

    def finish(s, o):
        return cloth_motifs.finish(o)


_INDEX = D + "/work/index.jsonl"
_IDX = subject_box.table(_INDEX)  # filled on first use


@functools.lru_cache(4000)
def size(n):
    """(width, height) of the photo as it is seen (EXIF orientation included)"""
    return subject_box.seen_size(f"{D}/originals/{F(n)}")


def _boxes(n, key):
    return subject_box.boxes(n, size(n), key, _INDEX)


def faces(n):
    """face boxes (x, y, width, height as fractions, origin at top left); none if the photo was rotated after the analysis (boxes unusable)"""
    return _boxes(n, "v")


def subject(n):
    """(x0, y0, x1, y1) of what must not be cut: the faces with some air around them, otherwise the attention area (the animal); None if unknown"""
    return subject_box.subject(faces(n), _boxes(n, "a"))


def framing(n, R):
    """(cx, cy) for Slide: the window of aspect ratio R stays centred on the subject (whole faces, whole animal)"""
    w, h = size(n)
    return subject_box.anchor(subject(n), w / h, R)


def cut(n, R, zoom=1.12):
    """true if the subject (face, animal) may be cut when the photo fills a window of aspect ratio R (with the slight zoom of the tracking move)"""
    w, h = size(n)
    return subject_box.may_cut(subject(n), w / h, R, zoom)


def wall(specs, step=0.4, background=PAP, j=0.007):
    """full-screen wall of images: specs = [(photo, x, y, w, h, direction of the tracking move, side it arrives from)]; the tiles are revealed one after the other; each tile stays framed on the faces"""
    return tile_wall.revealed_wall(specs, step, background, j, framing, subject, F)


FORMS = tile_wall.LAYOUTS


@functools.lru_cache(64)
def _tile(n, tw, th, part):
    if n is None:
        o = np.zeros((th, tw, 3), np.uint8)
        o[:] = MANGO
        return cloth_motifs.lay(o, cloth_motifs.element("planche1_0"), 0.5, 0.52, 0.78, 0, 0.3)
    n, box = n if isinstance(n, tuple) else (n, None)  # (photo, (cx, cy, face height) in pixels): one particular face in a group photo
    return layers.grade(face_mosaic.face_crop(cv2.imread(f"{D}/originals/{F(n)}"), faces(n), tw, th, part, box))


class Mosaic(face_mosaic.FaceWall):
    """wall of faces: each tile pops up on a beat (step = beat duration in s); optional painted title in the centre"""

    colour = IND

    def tile(s, n, tw, th):
        return _tile(n, tw, th, s.part)

    def draw_title(s, o, u):
        H = o.shape[0]
        st = text_sticker(s.title, int(H * 0.19), MANGO, BLK)
        return cloth_motifs.lay(o, st, 0.5, 0.5, st[0].shape[0] / H * pop(u), -3, 0)


# ---------- this style registers itself in the engine: round font, soft look, cloth transitions
engine.FONTS["big"] = engine.FONTS["rounded"]


_look = looks.gentle_curve


def _vig15(W, H):
    return vignette.multiplier_u8(W, H, 0.15, 1.5, (160, 90))


_finish = looks.gentle  # the finish of this look: gentle curve, slightly cool shadows, slightly warm highlights, light vignette


engine.FINISH = _finish


from atelier.wipes import accents, band_sweep, camera_moves, page_moves, through


def _cloth_transition(A, B, e, kind):
    """the transitions of the look, by name (genre)"""
    if kind in ("frieze", "frieze-"):  # a panel of cloth crosses the screen and uncovers the next shot
        return band_sweep.cloth_band(A, B, e, lambda H, bw: cv2.rotate(cloth_motifs.band(H, bw, 0), cv2.ROTATE_90_CLOCKWISE), kind == "frieze-")
    if kind in ("lightning", "lightning2"):  # burst of bold colour on the accent, then the next shot
        return accents.colour_burst(A, B, e, cloth_motifs.MANGO if kind == "lightning" else cloth_motifs.LAGOON)
    if kind == "drop":  # the next shot drops from above like a sheet being laid down, with a small bounce
        return page_moves.sheet_drop(A, B, e)
    if kind == "crossfade":
        return through.crossfade(A, B, e)
    if kind in ("slide", "slide-", "rise", "rise-"):  # whip of the camera with motion blur
        return camera_moves.whip(A, B, e, kind.startswith("rise"), -1 if kind.endswith("-") else 1)
    if kind == "zoom":  # we go through the image
        return camera_moves.zoom_through(A, B, e)
    if kind == "sun":  # warm, soft glare
        return camera_moves.sun_glare(A, B, e)
    return B if e >= 0.5 else A


for _g in ("frieze", "frieze-", "lightning", "lightning2", "drop"):
    engine.EXTRA[_g] = (lambda g: lambda A, B, e: _cloth_transition(A, B, e, g))(_g)
