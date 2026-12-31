"""viet_b.py: "the old friends make their own movie". Painted poster of 1960s Saigon, cinema hall, opening credits, game of the goose on the real map, living photos, gags where the photo acts on the film.
ONE graphic family: the palette of the poster (red, orange, yellow, turquoise, cream), Phosphate for the Vietnamese names, Baskerville italic for the French, the cinema ticket for the place names.
No photo name here: everything comes in as parameters (see examples/vietnam/essai_B/histoire.py). A "beat" = one beat of the music; `pas` = its duration in seconds; in a view, beat 0 falls at t = .25 s (montage.py enters .25 s earlier).

Lettering  : billet() (cinema ticket for a place name), suite() (one ticket over several shots), enseigne() (large painted title).
Views      : Plein (full-frame photo that moves forward slowly), Debout (whole vertical photos on the painted rays), Vivante (living photo: registered poses, still background),
             Salle (cinema hall whose screen opens onto a projected view), Affiche (the poster paints itself, the title lands), Generique (the cast, one painted panel per person),
             Plateau (game of the goose rendered by blender/maps/board_game.py), Convoi (the train of photos pushed by the friends), Secoue (any view, whose frame shakes on given beats),
             Calage (photos locked on two common points: the subject stays put, the rest changes), Scope (the cinema format closes on the photo), Duel (shot/reverse shot inside one photo),
             Piano (the screen is a keyboard, one photo per key), CadreFixe (a cardboard frame pinned in place while the faces change inside), Bascule (photos balancing on a tilting beam),
             Cinemur (open-air cinema: a photo projected on a street wall).
Transitions: saute (the film slips out of the gate), clap (clapperboard), brosse (a big brushstroke crosses the screen).
Preparations (not run as python viet_b.py: called by histoire.preparer()): aligner(), peindre_plateau(), trajet_oie(), partie().

Only the look is written here: the palette and fonts, the gouache settings (soleil, _aplat), the ticket, the painted title, the poster that paints itself (Affiche)
and `_Poster`, which says how the staged views are played in this manner (graded photos, faces kept whole, cream prints on the rays). The views themselves are
generic and live in atelier/views: staging (Plein, Scope), staged_prints (Debout, Bascule, Convoi), registered (Vivante, Generique, Calage, CadreFixe), projected
(Salle, Cinemur), moving_panels (Duel, Piano), shaken (Secoue); the tools in atelier/compose (white_cutout, cover_mark, paste, easing), framing/faces_whole and
textures/pigment."""

import cv2, numpy as np, math, functools, os, json, hashlib
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.maps import light_map, board_game_map
from atelier.compose import spline
from atelier.core.engine import lisse, sort, D
from atelier.core.photos import coller, IDX
from atelier.compose import paste, array_cache, cover_mark, easing, white_cutout
from atelier.framing import faces_whole
from atelier.textures import pigment
from atelier.text import glyphs, held_label, plates
from atelier.framing import face_guard
from atelier.views import burst, moving_panels, projected, registered, shaken, staged_prints, staging
from atelier.grading import per_photo

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
carte_claire = light_map

SUP = "/System/Library/Fonts/Supplemental/"
engine.BANDES = 0
engine.POLICES.update(
    titre=(SUP + "Phosphate.ttc", 1, None),
    filet=(SUP + "Phosphate.ttc", 0, None),
    corps=(SUP + "Rockwell.ttc", 2, None),
    corpsi=(SUP + "Rockwell.ttc", 3, None),
)
ROUGE, ORANGE, JAUNE, TURQ, CREME, NUIT, VERT, BRUN = (
    (44, 66, 205),
    (58, 142, 232),
    (82, 192, 244),
    (150, 158, 72),
    (212, 236, 248),
    (52, 34, 28),
    (92, 128, 62),
    (36, 46, 84),
)  # BGR, picked from the poster
CACHE = D + "/work/viet_b"
os.makedirs(CACHE, exist_ok=True)
AVANT = 0.25  # montage.plan_image gives u = t - t0 + .25


# ------------------------------------------------------------------ tools
cle = array_cache.key  # cle(*a): twelve hexadecimal digits for these parameters


doux = easing.between  # doux(a, b, x): smoothstep of x across [a, b]


elast = easing.damped_bounce  # 0 -> 1 with a small damped bounce


amorti = easing.damped_wobble


def bezier(P, n=400):
    """smooth curve (uniform Catmull-Rom, mirrored ends) through the points P"""
    return spline.catmull_rom(P, n, "reflect", "square")


def visuel(nom):
    """image from visuels/; its originals are never modified"""
    return cv2.imread(f"{D}/visuels/{nom}.png")


_RETOUCHES = json.load(open(project.ROOT + "/examples/maps/board_game_drawings.json", encoding="utf-8"))
TROUS = {
    k: [tuple(p) for p in v] for k, v in _RETOUCHES["holes"].items()
}  # {sheet: [(x, y)]}: one point in each real hole (handle, porthole, blades); any other inner white is kept (foam, smoke, tusks, bowl)
PLEINS = {
    k: [[tuple(p) for p in po] for po in v] for k, v in _RETOUCHES["fills"].items()
}  # outlines to fill: a white area that is not closed by a line (the smoke of the locomotive)
MIROIR = {
    k: [tuple(p) for p in v] for k, v in _RETOUCHES["mirrors"].items()
}  # (x, y, radius, sum of the symmetric x coordinates): the Gemini star, replaced by the opposite leg


detourer_dessin = white_cutout.inked  # detourer_dessin(a, trous=(), pleins=()): drawing on a white background -> (decontaminated colours, alpha)


@functools.lru_cache(16)
def planche_dessins(nom, cols=3, rangs=3):
    """sheet of drawings on a white background -> [(bgr, alpha)] cropped, cleanly cut out; the grey Gemini star (AI watermark) is erased"""
    a = cover_mark.with_mirror(visuel(nom), MIROIR.get(nom, ()))
    return white_cutout.sheet(a, cols, rangs, TROUS.get(nom, ()), PLEINS.get(nom, ()))


controle_detourage = white_cutout.proof  # controle_detourage(sortie, L, decor, k=2): check sheet of cut-outs on black, on magenta and on their setting


poser = paste.paste_cutout  # poser(o, img, al, cx, cy, h, ang=0.0, alpha=1.0): pastes a drawing (bgr, alpha) centred, at height h, rotated


lettrage = glyphs.cropped  # lettrage(txt, nom, T, coul, contour=None, ep=0): text -> tightly cropped (bgr, alpha); T = height in pixels


# ------------------------------------------------------------------ gouache painting (brushstrokes)
gouache = pigment.brushstrokes  # gouache(coul, champ=None, taille=60, seed=1, var=0.09, dens=1.6): flat colours -> painting in brushstrokes oriented by `champ`


# ------------------------------------------------------------------ game of the goose on the real map: the code is in atelier/maps/board_game_map.py
class _LookPlateau(board_game_map.Look):
    """the board in the colours of the poster, painted in gouache, with the drawings of the film"""

    red, orange, yellow, turquoise, cream, night, brown = ROUGE, ORANGE, JAUNE, TURQ, CREME, NUIT, BRUN
    font = "titre"

    def paint(s, colours, field, size, seed, var):
        return gouache(colours, field, size, seed, var)

    def picture(s, name):
        return visuel(name)

    def drawings(s, name):
        return planche_dessins(name)

    def put(s, o, img, al, cx, cy, h, ang=0.0, alpha=1.0):
        return poser(o, img, al, cx, cy, h, ang, alpha)


trajet_oie = board_game_map.track
projection = board_game_map.projection


def peindre_plateau(sortie, etapes, stations, centre, ppd, W=3200, H=2000, cases=63, large=74, noms=(), decor=(), bord=None, dessins="dessins", seed=4):
    """paints the board and writes <sortie>_vif.png, _pale.png, _rang.png and <sortie>.json (see board_game_map.paint_board)"""
    return board_game_map.paint_board(sortie, etapes, stations, centre, ppd, W, H, cases, large, noms, decor, bord, dessins, seed, look=_LookPlateau())


_q = board_game_map.quaternion
_qm = board_game_map.quaternion_product
AXE = board_game_map.FACE_UP


def partie(sortie, plateau, coups, duree, pas, de=None, depart=0, pions=3, joie=0.0, fps=30):
    """one game, frame by frame -> <sortie>.json for board_game.py (see board_game_map.play)"""
    return board_game_map.play(sortie, plateau, coups, duree, pas, de, depart, pions, joie, fps, lead=AVANT)


# ------------------------------------------------------------------ photos: light and framing
ANCRES = {}  # {name: (cx, cy)}: forced framing, when the detection missed some faces
REGL = {}  # {name: (gamma, saturation, (blue, green, red))}: gentle adjustment photo by photo, light only
ALERTES = face_guard.registry("viet_b")  # faces too close to an edge, filled in during trial renders
# every face whole, with its hair; nothing asked above a window that already starts at the top of the photo, no tolerance at the chin
VISAGES = face_guard.Profile(top=0.22, min_area=0.0008, strict_area=True, tol=(0.004, 0.01, 0.004, 0), outside=None, top_free=0.004)


def regler(a, n):
    """the photo with the adjustment its name has in REGL: (gamma, saturation, (blue, green, red))"""
    return per_photo.toned(a, *REGL[n]) if n in REGL else a


@functools.lru_cache(14)
def ph(n, L):
    return regler(photos.photo(n, L), n)


def LL(W):
    return int(W * 1.5)


@functools.lru_cache(400)
def cadrage(n, w, h, W, H, ancre=None):
    """-> (cx, cy, zmax): faces (hair included) whole and preferably in the upper third; ancre forces the centre"""
    ancre = ancre or ANCRES.get(n)
    if ancre:
        return (*ancre, 9.0)
    return faces_whole.framing(n, w, h, W, H)


def plein(a, W, H, cx=0.5, cy=0.5, z=1.0, n=None):
    """the image filling the frame; a face cut by the frame is noted in ALERTES"""
    return faces_whole.guarded(a, W, H, cx, cy, z, n, VISAGES, ALERTES)


# ------------------------------------------------------------------ painted settings
@functools.lru_cache(8)
def _soleil(C, tons, nb, seed):
    f = f"{CACHE}/soleil_{cle(C, tons, nb, seed)}.png"
    if os.path.exists(f):
        return cv2.imread(f)
    T, a = pigment.rays(C, tons, nb)
    o = gouache(T, a, C / 17, seed, 0.08, 1.3)
    cv2.imwrite(f, o)
    return o


def soleil(W, H, t=0.0, tons=(ROUGE, JAUNE, TURQ, CREME, ORANGE), nb=20, seed=2, cx=0.5, cy=0.5, vit=0.05, ombre=0.0):
    """the rays of the poster, in gouache, turning slowly behind the photos"""
    C = 2200
    s = _soleil(C, tons, nb, seed)
    k = 2.3 * W / C
    M = cv2.getRotationMatrix2D((C / 2, C / 2), math.degrees(vit * t), k)
    M[0, 2] += W * cx - C / 2
    M[1, 2] += H * cy - C / 2
    o = cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(o, alpha=1 - ombre) if ombre else o


@functools.lru_cache(12)
def _aplat(W, H, coul, seed):
    f = f"{CACHE}/aplat_{cle(W, H, coul, seed)}.png"
    o = cv2.imread(f) if os.path.exists(f) else None
    if o is None:
        o = gouache(np.full((H, W, 3), coul, np.uint8), None, max(12, H / 9), seed, 0.05, 1.2)
        cv2.imwrite(f, o)
    return o


ombre_portee = paste.quarter_shadow


@functools.lru_cache(40)
def tirage(n, hp, wp=None, bord=0.018, coul=CREME):
    """whole photo with a cream border; wp: cropped to this width"""
    a = ph(n, max(1400, int(hp * 1.6)))
    if wp:
        cx, cy, _ = cadrage(n, a.shape[1], a.shape[0], wp, hp)
        a = plein(a, wp, hp, cx, cy, 1.0, n)
    else:
        a = cv2.resize(a, (max(2, round(a.shape[1] * hp / a.shape[0])), hp), interpolation=cv2.INTER_AREA)
    return paste.with_border(a, max(3, int(hp * bord)), coul)


carte = paste.lay_card  # carte(o, a, cx, cy, ang=0.0, k=1.0, ombre=0.45): lays down a rotated rectangular image, with its shadow


# ------------------------------------------------------------------ lettering
@functools.lru_cache(40)
def _billet(vn, fr, jour, mois, H):
    """cinema ticket: stub with the date, Vietnamese name, French name -> (bgr, alpha)"""
    T = lambda s, n, h, c: lettrage(s, n, int(h * H), c)
    a = T(vn.upper(), "titre", 0.068, ROUGE)
    b = T(fr, "corpsi", 0.050, NUIT) if fr else None
    j = T(jour, "titre", 0.064, CREME)
    mo = T(mois, "corps", 0.034, CREME) if mois else None
    ta = max(j[0].shape[1], mo[0].shape[1] if mo else 0) + int(0.05 * H)
    w = ta + max(a[0].shape[1], b[0].shape[1] if b else 0) + int(0.085 * H)
    h = int(0.172 * H)
    S = 2
    W2, H2 = w * S, h * S
    m = np.full((H2, W2), 255, np.uint8)
    r = int(0.011 * H * S)
    for y in range(r, H2 + r, int(r * 2.9)):
        cv2.circle(m, (0, y), r, 0, -1)
        cv2.circle(m, (W2 - 1, y), r, 0, -1)
    for c in ((ta * S, 0), (ta * S, H2)):
        cv2.circle(m, c, int(r * 1.5), 0, -1)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    o = _aplat(w, h, CREME, 5).copy()
    o[:, :ta] = _aplat(w, h, ROUGE, 6)[:, :ta]
    for y in range(int(0.024 * H), h - int(0.02 * H), int(0.017 * H)):
        cv2.circle(o, (ta, y), max(1, int(0.003 * H)), CREME, -1, cv2.LINE_AA)
    e = int(0.012 * H)
    cv2.rectangle(o, (ta + e, e), (w - e - int(0.012 * H), h - e), ROUGE, max(1, int(0.003 * H)), cv2.LINE_AA)
    x = (ta + w) / 2 - 0.003 * H
    poser(o, *a, x, h * (0.35 if b else 0.5), a[0].shape[0])
    if b:
        poser(o, *b, x, h * 0.73, b[0].shape[0])
    poser(o, *j, ta / 2 + 0.004 * H, h * (0.38 if mo else 0.5), j[0].shape[0])
    if mo:
        poser(o, *mo, ta / 2 + 0.004 * H, h * 0.74, mo[0].shape[0])
    return o, m


def billet(o, vn, fr, jour, mois, t, re, coin="bg"):
    """the ticket comes out of the slot (edge of the screen), settles, leaves again. coin (corner): b/h (bottom, top) + g/d (left, right)"""
    H, W = o.shape[:2]
    a, m = _billet(vn, fr, jour, mois, H)
    e = sort(t / 0.45, 4) * (1 - lisse((0.32 - re) / 0.32) if re < 0.32 else 1)
    if e <= 0:
        return o
    h, w = a.shape[:2]
    mg = int(0.05 * H)
    x = -w + (w + mg) * e if coin[1] == "g" else W - (w + mg) * e
    y = H - mg - h if coin[0] == "b" else mg
    return plates.shadow_paste(o, a, m, int(x), int(y), 12, 0.010 * H, 0.5, -8, -5)


def suite(plans, vn, fr, jour, mois="mai", coin="bg", debut=0.35, coins=None):
    """the same ticket laid over several consecutive shots; returns the shots"""
    return held_label.hold(plans, lambda o, t, re: billet(o, vn, fr, jour, mois, t, re, coin), held_label.on_the_clock, debut, 0.12)


def enseigne(o, vn, fr, t, y=0.45, T=0.17, coul=ROUGE, coulf=NUIT, pas=0.05, x=0.5):
    """large painted title: Vietnamese letters that drop one by one, French underneath"""
    H, W = o.shape[:2]
    F = engine.police("titre", int(T * H))
    tot = F.getlength(vn.upper())
    X = x * W - tot / 2
    for i, c in enumerate(vn.upper()):
        e = elast((t - i * pas) * 1.6)
        if t > i * pas and c != " ":
            al, k = lettrage(c, "titre", int(T * H), coul, CREME, max(2, int(0.006 * H)))
            b = F.getbbox(c)
            cx = X + (b[0] + b[2]) / 2
            cy = y * H + (b[1] + b[3]) / 2 - T * H * 0.5
            s = cv2.convertScaleAbs(cv2.GaussianBlur(k, (0, 0), 0.006 * H), alpha=0.45)
            q = max(0.05, 0.4 + 0.6 * e)
            poser(o, np.zeros_like(al), s, cx + 0.005 * H, cy + 0.008 * H, al.shape[0] * q)
            poser(o, al, k, cx, cy, al.shape[0] * q)
        X += F.getlength(c)
    if fr:
        a, m = lettrage(fr, "corpsi", int(T * 0.46 * H), coulf)
        u = lisse((t - len(vn) * pas - 0.1) / 0.4)
        if u > 0:
            poser(o, a, m, x * W, (y + T * 0.85) * H, a.shape[0], 0, u)
    return o


# ------------------------------------------------------------------ simple views
class _Poster:
    """how the staged views (atelier/views/staging.py) are played in this look: graded photos, every face whole, the gouache rays behind the prints, cream borders, gouache flats, the palette of the poster"""

    lead = property(lambda s: AVANT)
    red, orange, yellow, turquoise = property(lambda s: ROUGE), property(lambda s: ORANGE), property(lambda s: JAUNE), property(lambda s: TURQ)
    paper, night, green, brown = property(lambda s: CREME), property(lambda s: NUIT), property(lambda s: VERT), property(lambda s: BRUN)

    def beat(s, t):
        return battement(t, s.pas)

    def read(s, n, L):
        return ph(n, L)

    def read_width(s, W):
        return LL(W)

    def framing(s, n, w, h, W, H, ancre=None):
        return cadrage(n, w, h, W, H, ancre)

    def show(s, a, W, H, cx, cy, z, n=None):
        return plein(a, W, H, cx, cy, z, n)

    def backdrop(s, W, H, t, *a, **k):
        return soleil(W, H, t, *a, **k)

    def flat(s, W, H, colour, seed):
        return _aplat(W, H, colour, seed)

    def print_of(s, n, hp, wp=None):
        return tirage(n, hp, wp)

    def lay(s, o, a, cx, cy, ang=0.0, k=1.0, ombre=0.45):
        return carte(o, a, cx, cy, ang, k, ombre)

    def picture(s, name, W, H):
        return _fond(name, W, H)

    def cache_path(s, name):
        return f"{CACHE}/{name}"

    def aligned(s, ns, L, **k):
        return aligner(ns, L, **k)


class Plein(_Poster, staging.PushIn):
    """full-frame photo that moves forward slowly; z = (start, end), ancre = (cx, cy), pan = ((x0, y0), (x1, y1))"""


class Debout(_Poster, staged_prints.StandingPrints):
    """vertical photos shown whole on the painted rays; they arrive one by one, on the beats (tous = beats between two of them)"""


# ------------------------------------------------------------------ living photos
def aligner(ns, L=1920, forts=None, seuil=20, tout=False, garde=0.0012):
    """registers the poses of one scene onto the first, to the pixel (SIFT points + MAGSAC homography), evens out the light, then keeps from each pose ONLY what moved: the background is that of the first pose, it cannot jitter.
    forts = polygons (fractions) always taken from the pose; tout = whole pose (background included) -> list of files; mean error printed"""
    F = [f"{CACHE}/viv_{cle(3, tuple(ns), L, forts, seuil, tout, garde, REGL.get(ns[0]))}_{i}.png" for i in range(len(ns))]
    if all(os.path.exists(f) for f in F):
        return F
    infos = burst.keep_what_moved([ph(n, L) for n in ns], F, forts, seuil, tout, garde)
    print("poses recalées", ns[0], [(n, *i) for n, i in zip(ns[1:], infos)], "(points gardés, écart moyen en pixels)", flush=True)
    return F


_lire = staging.load


class Vivante(_Poster, registered.LivingPhoto):
    """living photo: `ns` registered poses, `gamme` = pose to show at each step of `par` beats (back and forth by default). The background stays still."""


# ------------------------------------------------------------------ transitions
from atelier.wipes import band_sweep, stage

saute = stage.film_slip  # reel change: the film slips out of the gate, runs upwards, then locks back in with a small bounce


@functools.lru_cache(2)
def _latte(W, h):
    L = int(W * 1.3)
    o = np.full((h, L, 3), CREME, np.uint8)
    p = int(h * 1.5)
    for i, x in enumerate(range(-p, L + p, p)):
        cv2.fillPoly(o, [np.int32([[x, h], [x + p // 2, h], [x + p, 0], [x + p // 2, 0]])], (ROUGE, NUIT, TURQ)[i % 3], cv2.LINE_AA)
    o = cv2.addWeighted(o, 0.82, gouache(o, None, h / 3, 3, 0.05, 0.8), 0.18, 0)
    return cv2.copyMakeBorder(o[6:-6], 6, 6, 0, 0, cv2.BORDER_CONSTANT, value=BRUN)


def clap(A, B, e):
    """the clapperboard: two striped slats close like scissors on the image, snap shut (the frame jolts), and the next image is there"""
    return stage.clapperboard(A, B, e, _latte)


_bave = band_sweep.ragged_edge


def brosse(A, B, e):
    """the poster painter: a big brushstroke (three colours) crosses the screen and leaves the new image"""
    return band_sweep.brush(A, B, e, _aplat, (JAUNE, ROUGE, TURQ))


engine.EXTRA.update(saute=saute, clap=clap, brosse=brosse)


# ------------------------------------------------------------------ the cinema hall
def battement(t, pas):
    return (t - AVANT) / pas


class Salle(_Poster, projected.CinemaHall):
    """the real red hall. ecran (screen), rideau (curtain) = (x0, y0, x1, y1) as fractions of the photo; contenu = projected view. Timings (in beats): noir = the lights go down (a, b), ouvre = the curtain parts, avance = tracking move up to the screen at full frame.
    sens = -1: everything in reverse (we pull back from the screen, the curtain closes, the lights come back); sur(o, b): drawing on top"""


# ------------------------------------------------------------------ the painted poster and the opening credits
class Affiche:
    """the poster paints itself in big brushstrokes, the title lands, and the gang pops up from behind the painted city. fond = visual; ville = roofline [(x, y) fractions]; bande (the gang) = (photo, (x0, y0, x1, y1) framing as fractions) or None"""

    def __init__(s, fond, pas, vn, fr, ville, bande=None, titre=3.0, surgit=7.0, largeur=0.58, bas=0.945, peint=2.0, decal=0.0):
        s.f, s.pas, s.vn, s.fr, s.v, s.b, s.ti, s.su, s.lg, s.bas, s.pe, s.dec = fond, pas, vn, fr, ville, bande, titre, surgit, largeur, bas, peint, decal
        s.ns = [bande[0]] if bande else []

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas) - s.dec
        A = _fond(s.f, W, H)
        z = 1 + 0.035 * min(1, t / d)
        o = cv2.warpAffine(A, cv2.getRotationMatrix2D((W / 2, H * 0.55), 0, z), (W, H), flags=cv2.INTER_LINEAR)
        if s.b and b > s.su - 0.2:  # the whole photo (never a cut-out friend) rises like a stage set behind the painted roofs
            n, (x0, y0, x1, y1) = s.b
            a = ph(n, 2400)
            hh, ww = a.shape[:2]
            a = a[int(y0 * hh) : int(y1 * hh), int(x0 * ww) : int(x1 * ww)]
            w = int(s.lg * W)
            h = int(a.shape[0] * w / a.shape[1])
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
            q = int(0.012 * H)
            a = cv2.copyMakeBorder(
                cv2.copyMakeBorder(a, q, q, q, q, cv2.BORDER_CONSTANT, value=CREME), q // 2, q // 2, q // 2, q // 2, cv2.BORDER_CONSTANT, value=ROUGE
            )
            e = elast((b - s.su) * s.pas * 1.15, 1.25, 4.2)
            T = o.copy()
            carte(T, a, W / 2, H * s.bas - a.shape[0] * (e - 0.5) + 2 * math.sin(math.pi * 2 * b), 0.6 * math.sin(math.pi * b / 2))
            vi = np.zeros((H, W), np.uint8)
            cv2.fillPoly(
                vi, [np.int32([((px - 0.5) * z * W + W / 2, (py - 0.55) * z * H + H * 0.55) for px, py in [(0, 1.1), *s.v, (1, 1.1)]])], 255, cv2.LINE_AA
            )
            o = coller(T, o, vi, 0, 0)
        if b > s.ti:
            enseigne(o, s.vn, s.fr, (b - s.ti) * s.pas, y=0.305, T=0.18)
        p = lisse(b / s.pe) if s.pe else 1
        if p < 1:
            bl = _aplat(W, H, CREME, 5)
            m = np.zeros((H, W), np.uint8)
            n = 7
            [
                cv2.line(
                    m,
                    (-60, int((i + 0.5) * H / n)),
                    (int(np.clip(p * n * 0.75 - i * 0.62, 0, 1) * W * 1.15) - 60, int((i + 0.5) * H / n + 0.03 * H * math.sin(i))),
                    255,
                    int(H / n * 1.35),
                    cv2.LINE_AA,
                )
                for i in range(n)
                if p * n * 0.75 > i * 0.62
            ]
            o = coller(bl.copy(), o, cv2.GaussianBlur(m, (0, 0), 2), 0, 0)
        return o


ETOILES = {"neons": (1224, 637, 30)}  # {visual: (x, y, radius)}: the Gemini star (AI watermark), filled in


@functools.lru_cache(6)
def _fond(nom, W, H):
    a = visuel(nom)
    if nom in ETOILES:
        a = cover_mark.inpainted(a, *ETOILES[nom])
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)


class Generique(_Poster, registered.CastPanels):
    """the cast in order of appearance: portraits taken from the registered poses of a group photo, one painted panel per person, one per beat, and each person moves from one pose to the next. tetes (heads) = [(cx, cy, frame height)] as fractions of the photo"""


_tete = registered.head_crop


# ------------------------------------------------------------------ the board rendered by Blender
class Plateau(board_game_map.BoardFrames):
    """frames from blender/maps/board_game.py played as they are (fixed view)"""


# ------------------------------------------------------------------ gags: the photo acts on the film
class Convoi(_Poster, staged_prints.PhotoTrain):
    """the friends push: the photo moves back one notch at each push, it turns out to be a wagon on rails, and the whole train follows. ns[0] = the photo that pushes; essais = beats of the trial pushes; then one wagon every `tous` beats"""


def _fond_rail(W, H):
    return Convoi.rails(Convoi.__new__(Convoi), W, H)


secousse = shaken.shake  # secousse(o, t, force=0.022): the whole frame shakes as one block then calms down (no distortion)


class Secoue(_Poster, shaken.Shaken):
    """any view, whose frame shakes on the given beats (stroke of a bell)"""


class Calage(_Poster, registered.TwoPointLock):
    """photos taken from slightly different spots, locked on two common points (head and feet, the two ends of a beam…): the subject no longer moves, the rest changes on each beat. pts = [((xa, ya), (xb, yb))] as fractions; cadre = (cx, cy, width) in the first photo; ratio = width / height of the image shown"""


class Scope(_Poster, staging.ClosingBars):
    """the cinema format closes on the photo (black bands), slow push in; ouvre = beat at which the image opens up again in full (None: never)"""


class Duel(_Poster, moving_panels.PushedPartition):
    """shot/reverse shot inside a single photo: on each beat one gains ground and pushes the partition towards the other; at the end, the whole photo. g, d (left, right) = (x0, x1, cy) of each half; coups = positions of the partition on each beat; fin = beat at which the photo is revealed"""


class Piano(_Poster, moving_panels.PhotoKeyboard):
    """the screen is a keyboard: each white key carries a photo, it goes down on its note and changes photo. touches = [[names…] per key]; notes = [(beat, key)]"""

    NOIRES = moving_panels.PhotoKeyboard.BLACK
    _touche = staticmethod(lambda n, w, h, tete: moving_panels.key_picture(ph, n, w, h, tete))


class CadreFixe(_Poster, registered.PinnedFrame):
    """a cardboard frame through which everyone puts their head, from one photo to the next: the frame is pinned to the pixel, straightened until it fills a rectangle, and it is the friends who change inside it, on the beats. No cutout: the photo is shown, framed right on the edge of the cardboard.
    zones = polygons of the cardboard in each photo [(points, 255 or 0)] (registration uses it alone); coins = its four corners (top-left, top-right, bottom-right, bottom-left) in the ref photo; trou = the opening; secours = order of the photos that complete the cardboard where one photo stops; sauf = {rank: polygons not to borrow (hands)}, filled by extending the cardboard"""


class Bascule(_Poster, staged_prints.BalanceBeam):
    """the photos walk in balance on a leaning trunk: the beam tips to one side then the other on the beats, the photos slide, catch themselves, and the last one falls. chute = beat of the fall (None: nobody falls)"""


class Cinemur(_Poster, projected.WallProjection):
    """open-air cinema: a night photo projected on the wall of a street, the neon signs light up on the beats, we move towards the wall. mur = (x0, y0, x1, y1) as fractions"""
