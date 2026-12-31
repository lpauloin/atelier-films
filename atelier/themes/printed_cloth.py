"""brousse.py: the views of the Madagascar film — full-frame reportage (photos, videos) + animated chapter cards and collages in the manner of printed cloth.
Each view has image(t, d, W, H, dessous) as in moteur.py.
Views: Vid (prepared video clip), Carton (animated chapter card), Collage (cutout subjects popping up as stickers on the beats), Tirages (whole photos laid on the cloth like paper prints), Vedette (animal kept sharp while the background softens and darkens), Souvenir (video, then freeze frame that becomes a print), Route (map of the journey: paper-cut island, today's leg is drawn and the vehicle moves along it), mur (full-screen wall of images revealed one after the other), Mosaique (wall of faces, one tile per beat).
Framing helpers: taille, visages, sujet, cadrage, coupe. The style registers itself in the engine at the end of the module (font, look, cloth transitions)."""

import cv2, numpy as np, os, math, functools, subprocess, json
from PIL import Image, ImageDraw
from atelier.core.engine import *
from atelier.core.engine import _couches, _va
from atelier.views import clip_view, freeze_print
from atelier.themes import cloth_motifs
from atelier.text import glyphs, plates
from atelier.compose import easing, paste, stickers
from atelier.framing import subject_box
from atelier.views import collage as collage_view, cutout_hero, face_mosaic, prints, tile_wall
from atelier.maps import cutout_map
from atelier.themes.cloth_motifs import LAT, MAN, LAG, IND, FEU, CRE, NOI
from atelier.grading import looks
from atelier.textures import vignette

# names from before the translation, for montages that star-import this module
lamba = cloth_motifs

NOMS = {os.path.splitext(f)[0]: f for f in os.listdir(D + "/originaux")}


def F(n):
    return NOMS[n] if n in NOMS else n


texte_st = glyphs.sticker  # texte_st(txt, T, coul, ombre, nom="phosphate"): painted lettering -> sticker (premultiplied rgb, alpha), hard offset shadow


pop = easing.pop  # pop(u): a sticker appearing: grows fast, overshoots a little, settles


def bandeau(o, txt, t, re, coul=IND, x=0.045, y=0.90, taille=0.064):
    """place name: solid label plate, cream letters, slides in from the left; always inside the frame"""
    return plates.band(o, txt, t, re, coul, x, y, taille, NOI, CRE)


class Vid(clip_view.PreparedClip):
    """prepared video clip (work/clips/<nom>.mp4): start (s), speed; the frames are extracted once as JPEG"""


class Carton:
    """animated chapter card: flat colour, two friezes that come in, painted title that drops letter by letter, illustrations that pop up"""

    def __init__(s, coul, titre, sous=None, els=(), k=0, ctitre=MAN, tx=None):
        s.coul, s.titre, s.sous, s.els, s.k, s.ct, s.tx = coul, titre, sous, els, k, ctitre, tx

    def image(s, t, d, W, H, dessous=None):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.coul
        b = int(H * 0.11)
        f = cloth_motifs.bande(W, b, s.k)
        e = sort(t / 0.4, 3)
        g = max(3, int(H * 0.008))
        dx = int((1 - e) * W)
        yb = int(-b + e * b)
        o[max(0, yb) : yb + b] = np.roll(f, -dx, 1)[max(0, -yb) :]
        o[H - b - yb : H - max(0, yb)] = np.roll(f[::-1], dx, 1)[: b + min(0, yb) if yb < 0 else b]
        if e > 0.98:
            o[b : b + g] = CRE
            o[H - b - g : H - b] = CRE
        for i, (n, cx, cy, hh, an) in enumerate(s.els):  # jerky motion, like cut-out paper
            o = stickers.pop_sticker(o, lambda n=n: cloth_motifs.element(n), cx, cy, hh, an, t, 0.35, 0.16 * i, 0.30, (3.0, 9, i * 2), 1.1, 0.35)
        x = s.tx if s.tx is not None else (0.5 if not s.els else 0.36)
        mots = s.titre
        T = int(H * (0.17 if len(mots) <= 11 else 0.17 * 11 / len(mots)))
        u = (t - 0.18) / 0.28
        if u > 0:
            st = texte_st(mots, T, s.ct, NOI)
            o = cloth_motifs.poser(o, st, x, 0.47 + 0.03 * (1 - sort(u, 3)), st[0].shape[0] / H * pop(u), 0, 0)
        if s.sous and t > 0.6:
            st = texte_st(s.sous, int(H * 0.066), CRE, None, "din")
            a = min(1.0, (t - 0.6) / 0.25)
            o = cloth_motifs.poser(o, (st[0] * a, st[1] * a), x, 0.635, st[0].shape[0] / H, 0, 0)
        return cloth_motifs.finir(o)


class Collage(collage_view.StickerCollage):
    """collage: flat colour + one frieze + cutout subjects as stickers that pop up one after the other (on the beats); sujets = [(photo, cx, cy, height, angle)]"""

    def ground(s, W, H):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.coul
        b = int(H * 0.09)
        o[H - b :] = cloth_motifs.bande(W, b, s.k)
        o[H - b - max(3, int(H * 0.008)) : H - b] = CRE
        return o

    def sticker_of(s, n):
        return _sujet(n)

    def title(s, o, t):
        H = o.shape[0]
        st = texte_st(s.titre, int(H * s.tpos[2]), MAN if s.coul != MAN else IND, NOI)
        return cloth_motifs.poser(o, st, s.tpos[0], s.tpos[1], st[0].shape[0] / H * pop((t - 0.15) / 0.28), 0, 0)

    def finish(s, o):
        return cloth_motifs.finir(o)


@functools.lru_cache(24)
def _sujet(n):
    a = couches.etalonner(cv2.imread(f"{D}/originaux/{F(n)}"))
    m = cv2.imread(f"{D}/work/masques/{n}.png", 0)
    e = 1600 / max(a.shape[:2])
    if e < 1:
        a = cv2.resize(a, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
        m = cv2.resize(m, a.shape[1::-1], interpolation=cv2.INTER_AREA)
    return cloth_motifs.autocollant(a, m)


@functools.lru_cache(40)
def _tirage(n, hp):
    a = cv2.imread(f"{D}/originaux/{F(n)}")
    e = hp / a.shape[0]
    a = couches.etalonner(cv2.resize(a, None, fx=e, fy=e, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LANCZOS4))
    a = cv2.addWeighted(a, 1.15, cv2.GaussianBlur(a, (0, 0), 1.3), -0.15, 0)
    return stickers.as_print(a, int(0.028 * hp), CRE)


class Tirages(prints.PoppedPrints):
    """photos shown WHOLE, like prints laid on the cloth (1 to 3 side by side, vertical or horizontal); they drop one after the other, slightly askew"""

    colour = LAG

    def ground(s, W, H):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.coul
        b = int(H * 0.07)
        o[:b] = cloth_motifs.bande(W, b, s.k)
        o[b : b + max(3, int(H * 0.007))] = CRE
        return o

    def size_of(s, n):
        return taille(n)

    def print_of(s, n, hp):
        return _tirage(n, hp)

    def finish(s, o):
        return cloth_motifs.finir(o)


class Vedette(cutout_hero.SharpSubject):
    """animal featured WITHOUT moving it: it stays sharp, the background softens and darkens a little (depth of field), clean tracking move.
    No layers sliding over one another -> no halo and no hole around the animal."""


_masque_doux = cutout_hero.soft_mask


# ---------- newer techniques: "souvenir" freeze frame, map of the journey, wall of images, wall of faces
def _fond(W, H, coul, k=1, haut=False):
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = coul
    b = int(H * 0.075)
    g = max(3, int(H * 0.007))
    if haut:
        o[:b] = cloth_motifs.bande(W, b, k)
        o[b : b + g] = CRE
    else:
        o[H - b :] = cloth_motifs.bande(W, b, k)
        o[H - b - g : H - b] = CRE
    return o


def _cadre(a, mg=0.022):
    return stickers.as_print(a, int(mg * a.shape[0]), CRE)


class Souvenir(freeze_print.FreezePrint, Vid):
    """the video plays, then FREEZE FRAME: burst of flash, the frame becomes a print that lands askew on the cloth (optional painted caption)"""

    def __init__(s, nom, debut, gel, coul=LAG, k=1, legende=None, vitesse=1.0, angle=-3.0):
        Vid.__init__(s, nom, debut, vitesse)
        s.gel, s.coul, s.k, s.leg, s.an = gel, coul, k, legende, angle

    def play(s, t, d, W, H):
        return Vid.image(s, t, d, W, H)

    def backdrop(s, W, H):
        return _fond(W, H, s.coul, s.k)

    def mount(s, a):
        return _cadre(a)

    def lay(s, o, sticker, x, y, height, angle, shadow):
        return cloth_motifs.poser(o, sticker, x, y, height, angle, shadow)

    def caption(s, H):
        return texte_st(s.leg, int(H * 0.075), MAN if s.coul != MAN else IND, NOI)

    def finish(s, o):
        return cloth_motifs.finir(o)


# the journey of the Madagascar film: examples/maps/island_loop.json
_VOYAGE = cutout_map.journey()
ETAPES = dict(_VOYAGE["places"])
TRAJET = list(_VOYAGE["route"])


def _din(T):
    return cloth_motifs.police(T, "din")


def _ile(W, H, S, cx, cy, coul):
    return cutout_map.island(D + "/" + _VOYAGE["island"], W, H, S, cx, cy, coul)


def _etiq(o, txt, x, y, T, coul=IND, e=1.0):
    """label plate centred above the point (x, y) px; stays inside the frame"""
    return cutout_map.plate(o, txt, x, y, T, coul, e, _din, CRE, NOI)


class Route(cutout_map.CutoutRoute):
    """map of the journey: the island in cut-out paper, the route already travelled as a dotted line, today's leg is drawn and the vehicle moves to the stop, whose name pops up"""

    sea, line, dark, reached, plate_left, plate_reached = LAG, CRE, NOI, MAN, IND, LAT
    font = staticmethod(_din)

    def stops(s):
        return ETAPES, TRAJET

    def strip(s, W, h):
        return cloth_motifs.bande(W, h, s.k)

    def vehicle(s, name):
        return cloth_motifs.element(name)

    def appear(s, u):
        return pop(u)

    def finish(s, o):
        return cloth_motifs.finir(o)


_INDEX = D + "/work/index.jsonl"
_IDX = subject_box.table(_INDEX)  # filled on first use


@functools.lru_cache(4000)
def taille(n):
    """(width, height) of the photo as it is seen (EXIF orientation included)"""
    return subject_box.seen_size(f"{D}/originaux/{F(n)}")


def _boites(n, cle):
    return subject_box.boxes(n, taille(n), cle, _INDEX)


def visages(n):
    """face boxes (x, y, width, height as fractions, origin at top left); none if the photo was rotated after the analysis (boxes unusable)"""
    return _boites(n, "v")


def sujet(n):
    """(x0, y0, x1, y1) of what must not be cut: the faces with some air around them, otherwise the attention area (the animal); None if unknown"""
    return subject_box.subject(visages(n), _boites(n, "a"))


def cadrage(n, R):
    """(cx, cy) for Glisse: the window of aspect ratio R stays centred on the subject (whole faces, whole animal)"""
    w, h = taille(n)
    return subject_box.anchor(sujet(n), w / h, R)


def coupe(n, R, zoom=1.12):
    """true if the subject (face, animal) may be cut when the photo fills a window of aspect ratio R (with the slight zoom of the tracking move)"""
    w, h = taille(n)
    return subject_box.may_cut(sujet(n), w / h, R, zoom)


def mur(specs, pas=0.4, fond=CRE, j=0.007):
    """full-screen wall of images: specs = [(photo, x, y, w, h, direction of the tracking move, side it arrives from)]; the tiles are revealed one after the other; each tile stays framed on the faces"""
    return tile_wall.revealed_wall(specs, pas, fond, j, cadrage, sujet, F)


FORMES = tile_wall.LAYOUTS


@functools.lru_cache(64)
def _tuile(n, tw, th, part):
    if n is None:
        o = np.zeros((th, tw, 3), np.uint8)
        o[:] = MAN
        return cloth_motifs.poser(o, cloth_motifs.element("planche1_0"), 0.5, 0.52, 0.78, 0, 0.3)
    n, box = n if isinstance(n, tuple) else (n, None)  # (photo, (cx, cy, face height) in pixels): one particular face in a group photo
    return couches.etalonner(face_mosaic.face_crop(cv2.imread(f"{D}/originaux/{F(n)}"), visages(n), tw, th, part, box))


class Mosaique(face_mosaic.FaceWall):
    """wall of faces: each tile pops up on a beat (pas = beat duration in s); optional painted title in the centre"""

    colour = IND

    def tile(s, n, tw, th):
        return _tuile(n, tw, th, s.part)

    def title(s, o, u):
        H = o.shape[0]
        st = texte_st(s.titre, int(H * 0.19), MAN, NOI)
        return cloth_motifs.poser(o, st, 0.5, 0.5, st[0].shape[0] / H * pop(u), -3, 0)


# ---------- this style registers itself in the engine: round font, soft look, cloth transitions
moteur_ = __import__("moteur")
moteur_.POLICES["gros"] = moteur_.POLICES["rond"]


_look = looks.gentle_curve


def _vig15(W, H):
    return vignette.multiplier_u8(W, H, 0.15, 1.5, (160, 90))


_finir = looks.gentle  # the finish of this look: gentle curve, slightly cool shadows, slightly warm highlights, light vignette


moteur_.FINIR = _finir


from atelier.wipes import accents, band_sweep, camera_moves, page_moves, through


def _pagne(A, B, e, genre):
    """the transitions of the look, by name (genre)"""
    if genre in ("frise", "frise-"):  # a panel of cloth crosses the screen and uncovers the next shot
        return band_sweep.cloth_band(A, B, e, lambda H, bw: cv2.rotate(cloth_motifs.bande(H, bw, 0), cv2.ROTATE_90_CLOCKWISE), genre == "frise-")
    if genre in ("eclair", "eclair2"):  # burst of bold colour on the accent, then the next shot
        return accents.colour_burst(A, B, e, cloth_motifs.MAN if genre == "eclair" else cloth_motifs.LAG)
    if genre == "tombe":  # the next shot drops from above like a sheet being laid down, with a small bounce
        return page_moves.sheet_drop(A, B, e)
    if genre == "fondu":
        return through.crossfade(A, B, e)
    if genre in ("glisse", "glisse-", "monte", "monte-"):  # whip of the camera with motion blur
        return camera_moves.whip(A, B, e, genre.startswith("monte"), -1 if genre.endswith("-") else 1)
    if genre == "zoom":  # we go through the image
        return camera_moves.zoom_through(A, B, e)
    if genre == "soleil":  # warm, soft glare
        return camera_moves.sun_glare(A, B, e)
    return B if e >= 0.5 else A


for _g in ("frise", "frise-", "eclair", "eclair2", "tombe"):
    moteur_.EXTRA[_g] = (lambda g: lambda A, B, e: _pagne(A, B, e, g))(_g)
