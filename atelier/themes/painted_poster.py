"""painted_poster.py: "the old friends make their own movie". Painted poster of 1960s Saigon, cinema hall, opening credits, game of the goose on the real map, living photos, gags where the photo acts on the film.
ONE graphic family: the palette of the poster (red, orange, yellow, turquoise, cream), Phosphate for the Vietnamese names, Baskerville italic for the French, the cinema ticket for the place names.
No photo name here: everything comes in as parameters (see examples/vietnam/essai_B/story.py). A "beat" = one beat of the music; `step` = its duration in seconds; in a view, beat 0 falls at t = .25 s (montage.py enters .25 s earlier).

Lettering  : billet() (cinema ticket for a place name), suite() (one ticket over several shots), signboard() (large painted title).
Views      : FullFrame (full-frame photo that moves forward slowly), Standing (whole vertical photos on the painted rays), Living (living photo: registered poses, still background),
             Salle (cinema hall whose screen opens onto a projected view), Poster (the poster paints itself, the title lands), Credits (the cast, one painted panel per person),
             Board (game of the goose rendered by blender/maps/board_game.py), Convoy (the train of photos pushed by the friends), Shaking (any view, whose frame shakes on given beats),
             PointLock (photos locked on two common points: the subject stays put, the rest changes), Scope (the cinema format closes on the photo), Duel (shot/reverse shot inside one photo),
             Piano (the screen is a keyboard, one photo per key), FixedFrame (a cardboard frame pinned in place while the faces change inside), Bascule (photos balancing on a tilting beam),
             CinemaWall (open-air cinema: a photo projected on a street wall).
Transitions: saute (the film slips out of the gate), clap (clapperboard), brush (a big brushstroke crosses the screen).
Preparations (not run as python painted_poster.py: called by story.preparer()): aligner(), paint_board(), goose_track(), game().

Only the look is written here: the palette and fonts, the gouache settings (soleil, _flat_colour), the ticket, the painted title, the poster that paints itself (Poster)
and `_Poster`, which says how the staged views are played in this manner (graded photos, faces kept whole, cream prints on the rays). The views themselves are
generic and live in atelier/views: staging (FullFrame, Scope), staged_prints (Standing, Bascule, Convoy), registered (Living, Credits, PointLock, FixedFrame), projected
(Salle, CinemaWall), moving_panels (Duel, Piano), shaken (Shaking); the tools in atelier/compose (white_cutout, cover_mark, paste, easing), framing/faces_whole and
textures/pigment."""

import cv2, numpy as np, math, functools, os, json, hashlib
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.maps import light_map, board_game_map
from atelier.compose import spline
from atelier.core.engine import smooth, ease_out, D
from atelier.core.photos import IDX
from atelier.compose import paste, array_cache, cover_mark, easing, white_cutout
from atelier.framing import faces_whole
from atelier.textures import pigment
from atelier.text import glyphs, held_label, plates
from atelier.framing import face_guard
from atelier.views import burst, moving_panels, projected, registered, shaken, staged_prints, staging
from atelier.grading import per_photo

# names from before the translation, for montages that star-import this module

SUP = "/System/Library/Fonts/Supplemental/"
engine.BANDS = 0
engine.FONTS.update(
    title=(SUP + "Phosphate.ttc", 1, None),
    rule=(SUP + "Phosphate.ttc", 0, None),
    body=(SUP + "Rockwell.ttc", 2, None),
    body_italic=(SUP + "Rockwell.ttc", 3, None),
)
RED, ORANGE, YELLOW, TURQ, CREAM, NIGHT, GREEN, BROWN = (
    (44, 66, 205),
    (58, 142, 232),
    (82, 192, 244),
    (150, 158, 72),
    (212, 236, 248),
    (52, 34, 28),
    (92, 128, 62),
    (36, 46, 84),
)  # BGR, picked from the poster
CACHE = D + "/work/painted_poster"
os.makedirs(CACHE, exist_ok=True)
LEAD = 0.25  # montage.shot_frame gives u = t - t0 + .25


# ------------------------------------------------------------------ tools
key = array_cache.key  # key(*a): twelve hexadecimal digits for these parameters


soft = easing.between  # soft(a, b, x): smoothstep of x across [a, b]


elast = easing.damped_bounce  # 0 -> 1 with a small damped bounce


damped_wobble = easing.damped_wobble


def bezier(P, n=400):
    """smooth curve (uniform Catmull-Rom, mirrored ends) through the points P"""
    return spline.catmull_rom(P, n, "reflect", "square")


def visual(name):
    """image from visuals/; its originals are never modified"""
    return cv2.imread(f"{D}/visuals/{name}.png")


_RETOUCHES = json.load(open(project.ROOT + "/examples/maps/board_game_drawings.json", encoding="utf-8"))
HOLES = {
    k: [tuple(p) for p in v] for k, v in _RETOUCHES["holes"].items()
}  # {sheet: [(x, y)]}: one point in each real hole (handle, porthole, blades); any other inner white is kept (foam, smoke, tusks, bowl)
SOLIDS = {
    k: [[tuple(p) for p in po] for po in v] for k, v in _RETOUCHES["fills"].items()
}  # outlines to fill: a white area that is not closed by a line (the smoke of the locomotive)
MIRROR = {
    k: [tuple(p) for p in v] for k, v in _RETOUCHES["mirrors"].items()
}  # (x, y, radius, sum of the symmetric x coordinates): the Gemini star, replaced by the opposite leg


cut_out_drawing = white_cutout.inked  # cut_out_drawing(a, holes=(), solids=()): drawing on a white background -> (decontaminated colours, alpha)


@functools.lru_cache(16)
def drawing_sheet(name, cols=3, rows=3):
    """sheet of drawings on a white background -> [(bgr, alpha)] cropped, cleanly cut out; the grey Gemini star (AI watermark) is erased"""
    a = cover_mark.with_mirror(visual(name), MIRROR.get(name, ()))
    return white_cutout.sheet(a, cols, rows, HOLES.get(name, ()), SOLIDS.get(name, ()))


check_cutout = white_cutout.proof  # check_cutout(sortie, L, decor, k=2): check sheet of cut-outs on black, on magenta and on their setting


lay = paste.paste_cutout  # lay(o, img, al, cx, cy, h, ang=0.0, alpha=1.0): pastes a drawing (bgr, alpha) centred, at height h, rotated


lettering = glyphs.cropped  # lettering(txt, name, T, coul, contour=None, ep=0): text -> tightly cropped (bgr, alpha); T = height in pixels


# ------------------------------------------------------------------ gouache painting (brushstrokes)
gouache = (
    pigment.brushstrokes
)  # gouache(coul, field=None, size=60, seed=1, var=0.09, density=1.6): flat colours -> painting in brushstrokes oriented by `field`


# ------------------------------------------------------------------ game of the goose on the real map: the code is in atelier/maps/board_game_map.py
class _BoardLook(board_game_map.Look):
    """the board in the colours of the poster, painted in gouache, with the drawings of the film"""

    red, orange, yellow, turquoise, cream, night, brown = RED, ORANGE, YELLOW, TURQ, CREAM, NIGHT, BROWN
    font = "title"

    def paint(s, colours, field, size, seed, var):
        return gouache(colours, field, size, seed, var)

    def picture(s, name):
        return visual(name)

    def drawings(s, name):
        return drawing_sheet(name)

    def put(s, o, img, al, cx, cy, h, ang=0.0, alpha=1.0):
        return lay(o, img, al, cx, cy, h, ang, alpha)


goose_track = board_game_map.track
projection = board_game_map.projection


def paint_board(output, stages, stations, centre, ppd, W=3200, H=2000, squares=63, width=74, names=(), decor=(), border=None, drawings="dessins", seed=4):
    """paints the board and writes <sortie>_vif.png, _pale.png, _photo_row.png and <sortie>.json (see board_game_map.paint_board)"""
    return board_game_map.paint_board(output, stages, stations, centre, ppd, W, H, squares, width, names, decor, border, drawings, seed, look=_BoardLook())


_q = board_game_map.quaternion
_qm = board_game_map.quaternion_product
AXIS = board_game_map.FACE_UP


def game(output, board, moves, duration, step, de=None, departure=0, pawns=3, joy=0.0, fps=30):
    """one game, frame by frame -> <sortie>.json for board_game.py (see board_game_map.play)"""
    return board_game_map.play(output, board, moves, duration, step, de, departure, pawns, joy, fps, lead=LEAD)


# ------------------------------------------------------------------ photos: light and framing
ANCHORS = {}  # {name: (cx, cy)}: forced framing, when the detection missed some faces
ADJUSTMENTS = {}  # {name: (gamma, saturation, (blue, green, red))}: gentle adjustment photo by photo, light only
ALERTS = face_guard.registry("painted_poster")  # faces too close to an edge, filled in during trial renders
# every face whole, with its hair; nothing asked above a window that already starts at the top of the photo, no tolerance at the chin
FACES = face_guard.Profile(top=0.22, min_area=0.0008, strict_area=True, tol=(0.004, 0.01, 0.004, 0), outside=None, top_free=0.004)


def adjust(a, n):
    """the photo with the adjustment its name has in ADJUSTMENTS: (gamma, saturation, (blue, green, red))"""
    return per_photo.toned(a, *ADJUSTMENTS[n]) if n in ADJUSTMENTS else a


@functools.lru_cache(14)
def ph(n, L):
    return adjust(photos.photo(n, L), n)


def LL(W):
    return int(W * 1.5)


@functools.lru_cache(400)
def framing(n, w, h, W, H, anchor=None):
    """-> (cx, cy, zmax): faces (hair included) whole and preferably in the upper third; anchor forces the centre"""
    anchor = anchor or ANCHORS.get(n)
    if anchor:
        return (*anchor, 9.0)
    return faces_whole.framing(n, w, h, W, H)


def full(a, W, H, cx=0.5, cy=0.5, z=1.0, n=None):
    """the image filling the frame; a face cut by the frame is noted in ALERTS"""
    return faces_whole.guarded(a, W, H, cx, cy, z, n, FACES, ALERTS)


# ------------------------------------------------------------------ painted settings
@functools.lru_cache(8)
def _sun(C, tones, nb, seed):
    f = f"{CACHE}/soleil_{key(C, tones, nb, seed)}.png"
    if os.path.exists(f):
        return cv2.imread(f)
    T, a = pigment.rays(C, tones, nb)
    o = gouache(T, a, C / 17, seed, 0.08, 1.3)
    cv2.imwrite(f, o)
    return o


def sun(W, H, t=0.0, tones=(RED, YELLOW, TURQ, CREAM, ORANGE), nb=20, seed=2, cx=0.5, cy=0.5, speed=0.05, shadow=0.0):
    """the rays of the poster, in gouache, turning slowly behind the photos"""
    C = 2200
    s = _sun(C, tones, nb, seed)
    k = 2.3 * W / C
    M = cv2.getRotationMatrix2D((C / 2, C / 2), math.degrees(speed * t), k)
    M[0, 2] += W * cx - C / 2
    M[1, 2] += H * cy - C / 2
    o = cv2.warpAffine(s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(o, alpha=1 - shadow) if shadow else o


@functools.lru_cache(12)
def _flat_colour(W, H, colour, seed):
    f = f"{CACHE}/aplat_{key(W, H, colour, seed)}.png"
    o = cv2.imread(f) if os.path.exists(f) else None
    if o is None:
        o = gouache(np.full((H, W, 3), colour, np.uint8), None, max(12, H / 9), seed, 0.05, 1.2)
        cv2.imwrite(f, o)
    return o


quarter_shadow = paste.quarter_shadow


@functools.lru_cache(40)
def photo_print(n, hp, wp=None, border=0.018, colour=CREAM):
    """whole photo with a cream border; wp: cropped to this width"""
    a = ph(n, max(1400, int(hp * 1.6)))
    if wp:
        cx, cy, _ = framing(n, a.shape[1], a.shape[0], wp, hp)
        a = full(a, wp, hp, cx, cy, 1.0, n)
    else:
        a = cv2.resize(a, (max(2, round(a.shape[1] * hp / a.shape[0])), hp), interpolation=cv2.INTER_AREA)
    return paste.with_border(a, max(3, int(hp * border)), colour)


lay_card = paste.lay_card  # lay_card(o, a, cx, cy, ang=0.0, k=1.0, shadow=0.45): lays down a rotated rectangular image, with its shadow


# ------------------------------------------------------------------ lettering
@functools.lru_cache(40)
def _ticket(vn, fr, day, month, H):
    """cinema ticket: stub with the date, Vietnamese name, French name -> (bgr, alpha)"""
    T = lambda s, n, h, c: lettering(s, n, int(h * H), c)
    a = T(vn.upper(), "title", 0.068, RED)
    b = T(fr, "body_italic", 0.050, NIGHT) if fr else None
    j = T(day, "title", 0.064, CREAM)
    mo = T(month, "body", 0.034, CREAM) if month else None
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
    o = _flat_colour(w, h, CREAM, 5).copy()
    o[:, :ta] = _flat_colour(w, h, RED, 6)[:, :ta]
    for y in range(int(0.024 * H), h - int(0.02 * H), int(0.017 * H)):
        cv2.circle(o, (ta, y), max(1, int(0.003 * H)), CREAM, -1, cv2.LINE_AA)
    e = int(0.012 * H)
    cv2.rectangle(o, (ta + e, e), (w - e - int(0.012 * H), h - e), RED, max(1, int(0.003 * H)), cv2.LINE_AA)
    x = (ta + w) / 2 - 0.003 * H
    lay(o, *a, x, h * (0.35 if b else 0.5), a[0].shape[0])
    if b:
        lay(o, *b, x, h * 0.73, b[0].shape[0])
    lay(o, *j, ta / 2 + 0.004 * H, h * (0.38 if mo else 0.5), j[0].shape[0])
    if mo:
        lay(o, *mo, ta / 2 + 0.004 * H, h * 0.74, mo[0].shape[0])
    return o, m


def ticket(o, vn, fr, day, month, t, re, corner="bg"):
    """the ticket comes out of the slot (edge of the screen), settles, leaves again. coin (corner): b/h (bottom, top) + g/d (left, right)"""
    H, W = o.shape[:2]
    a, m = _ticket(vn, fr, day, month, H)
    e = ease_out(t / 0.45, 4) * (1 - smooth((0.32 - re) / 0.32) if re < 0.32 else 1)
    if e <= 0:
        return o
    h, w = a.shape[:2]
    mg = int(0.05 * H)
    x = -w + (w + mg) * e if corner[1] == "g" else W - (w + mg) * e
    y = H - mg - h if corner[0] == "b" else mg
    return plates.shadow_paste(o, a, m, int(x), int(y), 12, 0.010 * H, 0.5, -8, -5)


def held_ticket(shots, vn, fr, day, month="mai", corner="bg", start=0.35, corners=None):
    """the same ticket laid over several consecutive shots; returns the shots"""
    return held_label.hold(shots, lambda o, t, re: ticket(o, vn, fr, day, month, t, re, corner), held_label.on_the_clock, start, 0.12)


def signboard(o, vn, fr, t, y=0.45, T=0.17, colour=RED, french_colour=NIGHT, step=0.05, x=0.5):
    """large painted title: Vietnamese letters that drop one by one, French underneath"""
    H, W = o.shape[:2]
    F = engine.font("title", int(T * H))
    tot = F.getlength(vn.upper())
    X = x * W - tot / 2
    for i, c in enumerate(vn.upper()):
        e = elast((t - i * step) * 1.6)
        if t > i * step and c != " ":
            al, k = lettering(c, "title", int(T * H), colour, CREAM, max(2, int(0.006 * H)))
            b = F.getbbox(c)
            cx = X + (b[0] + b[2]) / 2
            cy = y * H + (b[1] + b[3]) / 2 - T * H * 0.5
            s = cv2.convertScaleAbs(cv2.GaussianBlur(k, (0, 0), 0.006 * H), alpha=0.45)
            q = max(0.05, 0.4 + 0.6 * e)
            lay(o, np.zeros_like(al), s, cx + 0.005 * H, cy + 0.008 * H, al.shape[0] * q)
            lay(o, al, k, cx, cy, al.shape[0] * q)
        X += F.getlength(c)
    if fr:
        a, m = lettering(fr, "body_italic", int(T * 0.46 * H), french_colour)
        u = smooth((t - len(vn) * step - 0.1) / 0.4)
        if u > 0:
            lay(o, a, m, x * W, (y + T * 0.85) * H, a.shape[0], 0, u)
    return o


# ------------------------------------------------------------------ simple views
class _Poster:
    """how the staged views (atelier/views/staging.py) are played in this look: graded photos, every face whole, the gouache rays behind the prints, cream borders, gouache flats, the palette of the poster"""

    lead = property(lambda s: LEAD)
    red, orange, yellow, turquoise = property(lambda s: RED), property(lambda s: ORANGE), property(lambda s: YELLOW), property(lambda s: TURQ)
    paper, night, green, brown = property(lambda s: CREAM), property(lambda s: NIGHT), property(lambda s: GREEN), property(lambda s: BROWN)

    def beat(s, t):
        return beats_elapsed(t, s.step)

    def read(s, n, L):
        return ph(n, L)

    def read_width(s, W):
        return LL(W)

    def framing(s, n, w, h, W, H, anchor=None):
        return framing(n, w, h, W, H, anchor)

    def show(s, a, W, H, cx, cy, z, n=None):
        return full(a, W, H, cx, cy, z, n)

    def backdrop(s, W, H, t, *a, **k):
        return sun(W, H, t, *a, **k)

    def flat(s, W, H, colour, seed):
        return _flat_colour(W, H, colour, seed)

    def print_of(s, n, hp, wp=None):
        return photo_print(n, hp, wp)

    def lay(s, o, a, cx, cy, ang=0.0, k=1.0, shadow=0.45):
        return lay_card(o, a, cx, cy, ang, k, shadow)

    def picture(s, name, W, H):
        return _background(name, W, H)

    def cache_path(s, name):
        return f"{CACHE}/{name}"

    def aligned(s, ns, L, **k):
        return align(ns, L, **k)


class FullFrame(_Poster, staging.PushIn):
    """full-frame photo that moves forward slowly; z = (start, end), anchor = (cx, cy), pan = ((x0, y0), (x1, y1))"""


class Standing(_Poster, staged_prints.StandingPrints):
    """vertical photos shown whole on the painted rays; they arrive one by one, on the beats (every = beats between two of them)"""


# ------------------------------------------------------------------ living photos
def align(ns, L=1920, strong=None, threshold=20, whole=False, guard=0.0012):
    """registers the poses of one scene onto the first, to the pixel (SIFT points + MAGSAC homography), evens out the light, then keeps from each pose ONLY what moved: the background is that of the first pose, it cannot jitter.
    strong = polygons (fractions) always taken from the pose; tout = whole pose (background included) -> list of files; mean error printed"""
    F = [f"{CACHE}/viv_{key(3, tuple(ns), L, strong, threshold, whole, guard, ADJUSTMENTS.get(ns[0]))}_{i}.png" for i in range(len(ns))]
    if all(os.path.exists(f) for f in F):
        return F
    infos = burst.keep_what_moved([ph(n, L) for n in ns], F, strong, threshold, whole, guard)
    print("poses recalées", ns[0], [(n, *i) for n, i in zip(ns[1:], infos)], "(points gardés, écart moyen en pixels)", flush=True)
    return F


_read_file = staging.load


class Living(_Poster, registered.LivingPhoto):
    """living photo: `ns` registered poses, `pattern` = pose to show at each step of `par` beats (back and forth by default). The background stays still."""


# ------------------------------------------------------------------ transitions
from atelier.wipes import band_sweep, stage

jump = stage.film_slip  # reel change: the film slips out of the gate, runs upwards, then locks back in with a small bounce


@functools.lru_cache(2)
def _slat(W, h):
    L = int(W * 1.3)
    o = np.full((h, L, 3), CREAM, np.uint8)
    p = int(h * 1.5)
    for i, x in enumerate(range(-p, L + p, p)):
        cv2.fillPoly(o, [np.int32([[x, h], [x + p // 2, h], [x + p, 0], [x + p // 2, 0]])], (RED, NIGHT, TURQ)[i % 3], cv2.LINE_AA)
    o = cv2.addWeighted(o, 0.82, gouache(o, None, h / 3, 3, 0.05, 0.8), 0.18, 0)
    return cv2.copyMakeBorder(o[6:-6], 6, 6, 0, 0, cv2.BORDER_CONSTANT, value=BROWN)


def clap(A, B, e):
    """the clapperboard: two striped slats close like scissors on the image, snap shut (the frame jolts), and the next image is there"""
    return stage.clapperboard(A, B, e, _slat)


_ragged_edge = band_sweep.ragged_edge


def brush(A, B, e):
    """the poster painter: a big brushstroke (three colours) crosses the screen and leaves the new image"""
    return band_sweep.brush(A, B, e, _flat_colour, (YELLOW, RED, TURQ))


engine.EXTRA.update(jump=jump, clap=clap, brush=brush)


# ------------------------------------------------------------------ the cinema hall
def beats_elapsed(t, step):
    return (t - LEAD) / step


class Hall(_Poster, projected.CinemaHall):
    """the real red hall. screen (screen), rideau (curtain) = (x0, y0, x1, y1) as fractions of the photo; content = projected view. Timings (in beats): noir = the lights go down (a, b), opens = the curtain parts, advance = tracking move up to the screen at full frame.
    direction = -1: everything in reverse (we pull back from the screen, the curtain closes, the lights come back); on_top(o, b): drawing on top"""


# ------------------------------------------------------------------ the painted poster and the opening credits
class Poster:
    """the poster paints itself in big brushstrokes, the title lands, and the gang pops up from behind the painted city. fond = visual; ville = roofline [(x, y) fractions]; bande (the gang) = (photo, (x0, y0, x1, y1) framing as fractions) or None"""

    def __init__(s, background, step, vn, fr, skyline, gang=None, title=3.0, pops_up=7.0, width=0.58, bottom=0.945, painted=2.0, shift=0.0):
        s.f, s.step, s.vn, s.fr, s.v, s.b, s.ti, s.su, s.lg, s.bottom, s.pe, s.offset = (
            background,
            step,
            vn,
            fr,
            skyline,
            gang,
            title,
            pops_up,
            width,
            bottom,
            painted,
            shift,
        )
        s.ns = [gang[0]] if gang else []

    def image(s, t, d, W, H, under=None):
        b = beats_elapsed(t, s.step) - s.offset
        A = _background(s.f, W, H)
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
                cv2.copyMakeBorder(a, q, q, q, q, cv2.BORDER_CONSTANT, value=CREAM), q // 2, q // 2, q // 2, q // 2, cv2.BORDER_CONSTANT, value=RED
            )
            e = elast((b - s.su) * s.step * 1.15, 1.25, 4.2)
            T = o.copy()
            lay_card(T, a, W / 2, H * s.bottom - a.shape[0] * (e - 0.5) + 2 * math.sin(math.pi * 2 * b), 0.6 * math.sin(math.pi * b / 2))
            vi = np.zeros((H, W), np.uint8)
            cv2.fillPoly(
                vi, [np.int32([((px - 0.5) * z * W + W / 2, (py - 0.55) * z * H + H * 0.55) for px, py in [(0, 1.1), *s.v, (1, 1.1)]])], 255, cv2.LINE_AA
            )
            o = photos.paste(T, o, vi, 0, 0)
        if b > s.ti:
            signboard(o, s.vn, s.fr, (b - s.ti) * s.step, y=0.305, T=0.18)
        p = smooth(b / s.pe) if s.pe else 1
        if p < 1:
            bl = _flat_colour(W, H, CREAM, 5)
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
            o = photos.paste(bl.copy(), o, cv2.GaussianBlur(m, (0, 0), 2), 0, 0)
        return o


STARS = {"neons": (1224, 637, 30)}  # {visual: (x, y, radius)}: the Gemini star (AI watermark), filled in


@functools.lru_cache(6)
def _background(name, W, H):
    a = visual(name)
    if name in STARS:
        a = cover_mark.inpainted(a, *STARS[name])
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)


class Credits(_Poster, registered.CastPanels):
    """the cast in order of appearance: portraits taken from the registered poses of a group photo, one painted panel per person, one per beat, and each person moves from one pose to the next. heads (heads) = [(cx, cy, frame height)] as fractions of the photo"""


_head_crop = registered.head_crop


# ------------------------------------------------------------------ the board rendered by Blender
class Board(board_game_map.BoardFrames):
    """frames from blender/maps/board_game.py played as they are (fixed view)"""


# ------------------------------------------------------------------ gags: the photo acts on the film
class Convoy(_Poster, staged_prints.PhotoTrain):
    """the friends push: the photo moves back one notch at each push, it turns out to be a wagon on rails, and the whole train follows. ns[0] = the photo that pushes; trials = beats of the trial pushes; then one wagon every `every` beats"""


def _rail_background(W, H):
    return Convoy.rails(Convoy.__new__(Convoy), W, H)


shake = shaken.shake  # shake(o, t, strength=0.022): the whole frame shakes as one block then calms down (no distortion)


class Shaking(_Poster, shaken.Shaken):
    """any view, whose frame shakes on the given beats (stroke of a bell)"""


class PointLock(_Poster, registered.TwoPointLock):
    """photos taken from slightly different spots, locked on two common points (head and feet, the two ends of a beam…): the subject no longer moves, the rest changes on each beat. pts = [((xa, ya), (xb, yb))] as fractions; cadre = (cx, cy, width) in the first photo; ratio = width / height of the image shown"""


class Scope(_Poster, staging.ClosingBars):
    """the cinema format closes on the photo (black bands), slow push in; opens = beat at which the image opens up again in full (None: never)"""


class Duel(_Poster, moving_panels.PushedPartition):
    """shot/reverse shot inside a single photo: on each beat one gains ground and pushes the partition towards the other; at the end, the whole photo. g, d (left, right) = (x0, x1, cy) of each half; moves = positions of the partition on each beat; fin = beat at which the photo is revealed"""


class Piano(_Poster, moving_panels.PhotoKeyboard):
    """the screen is a keyboard: each white key carries a photo, it goes down on its note and changes photo. touches = [[names…] per key]; notes = [(beat, key)]"""

    BLACK_KEYS = moving_panels.PhotoKeyboard.BLACK
    _key_picture = staticmethod(lambda n, w, h, head: moving_panels.key_picture(ph, n, w, h, head))


class FixedFrame(_Poster, registered.PinnedFrame):
    """a cardboard frame through which everyone puts their head, from one photo to the next: the frame is pinned to the pixel, straightened until it fills a rectangle, and it is the friends who change inside it, on the beats. No cutout: the photo is shown, framed right on the edge of the cardboard.
    zones = polygons of the cardboard in each photo [(points, 255 or 0)] (registration uses it alone); corners = its four corners (top-left, top-right, bottom-right, bottom-left) in the ref photo; hole = the opening; fallback = order of the photos that complete the cardboard where one photo stops; sauf = {rank: polygons not to borrow (hands)}, filled by extending the cardboard"""


class Seesaw(_Poster, staged_prints.BalanceBeam):
    """the photos walk in balance on a leaning trunk: the beam tips to one side then the other on the beats, the photos slide, catch themselves, and the last one falls. chute = beat of the fall (None: nobody falls)"""


class CinemaWall(_Poster, projected.WallProjection):
    """open-air cinema: a night photo projected on the wall of a street, the neon signs light up on the beats, we move towards the wall. wall = (x0, y0, x1, y1) as fractions"""
