"""ivory_cartouche.py: the final Cappadocia film (made in December 2026): the best of carved_stone.py, colour_plates.py and illuminated.py, brought together.
ONE graphic family: that of illuminated (ivory cartouche with a gold rule, serif capitals for Turkish, italics for French), reserved for the lettering, the title cards and the map.
All photos are shown FULL FRAME. The cave-dwelling elements (rock window, lamp, wall of niches, shadows) come from carved_stone, redone without stretched edges.

ENHANCEMENT CHAIN (a single one for the whole film, plugged in here after all the imports, each of which plugs in its own):
  1. `enhance.improve` from the atelier, with the soft skin of colour_plates (`colour_plates.soft_skin`, which replaces `enhance.soften_skin`: only true flesh tones are kept, smoothed map);
     own cache: work/enhanced_ivory_cartouche/. The photos in `RAW` only go through the gentle color grading (`photos.soft_grade`).
  2. then, photo by photo: `TINT` (global white balance, from colour_plates), `WARMTH` (warming of the blue shadows, from illuminated), `EVENING` (magenta skin of flash photos, `illuminated.evening`), `SOFT` (denoising),
     `RED` (reds held back).
  The three extended visuals (V_…_long) do not go through `photos.IMPROVE`: `ph()` applies step 2 to them. illuminated.EVENING, illuminated.WARMTH and colour_plates.TINT stay empty.

Views:
- View: full-frame photo that slowly moves forward; Punch: the photo comes closer in steps, on the beat; End: last image, fades to black; Black: black screen;
- Title: title card of illuminated, date enlarged;
- Map: painted map of illuminated, small names enlarged; Journey: fixed map with a continuous dotted route;
- Passage: passage through a real rock opening, from carved_stone, without stretched edges;
- Refrain: group photo of the day, from colour_plates, as a print on ivory;
- Wall: wall of niches in 2D on a real rock face;
- Night: the shadows darken, entering the evening;
- Circle: the circle of heads turns at the bottom of a shaft;
- Glow: dark photo discovered by lamplight (carved_stone.Lamp);
- Burst: reprise of the evening photos in hard cuts on the beats; Parts: split screen with panels of unequal widths;
- Portrait: upright portrait shown whole, full screen.
Transitions: slap (hard cut on the beat), arc (the Ottoman arch opens to full frame).
Lettering: `place()` puts a cartouche on one shot or on several consecutive shots.
Check: each reframing compares its window with the faces of the index -> ALERTS."""

import cv2, numpy as np, math, functools, os
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.image import enhance
from atelier.grading import enhance_cache, per_photo
from atelier.framing import face_guard, window
from atelier.compose import paste
from atelier.text import held_label, plates
from atelier.views import full_frame
from atelier.views import beat_cuts, carved_openings, dive_through, print_shots, whole_portrait
from atelier.framing import shot_checks, subject_crop
from atelier.grading import dimming
from atelier.maps import painted_map
from atelier.themes import bright
from atelier.themes import rock_windows
from atelier.themes import carved_stone
from atelier.themes import illuminated
from atelier.themes import colour_plates
from atelier.core.engine import smooth, ease_out, write_text
from atelier.core.photos import view, framing, IDX, D
from atelier.themes.bright import bright_grade
from atelier.themes.illuminated import upper_case, C, PAPER, INK, SEPIA, lay, cartouche, cartouche_form, pil_text, spaced_width, paper_stock, poly
from atelier.themes.carved_stone import Lamp

UNGRADED = set()  # photos left with their original light (already bright: the color grading would burn the skin)
RAW, TINT, WARMTH, EVENING, SOFT, RED, SHADOW = set(), {}, {}, {}, {}, {}, {}
ALERTS = face_guard.registry("ivory_cartouche")
GUARD = face_guard.Profile(left=0.12, top=0.32, right=1.12, bottom=1.12, min_area=0.0006, out_tol=0.004)  # the hair and the chin this style wants whole


def adjust(o, n):
    """step 2 of the chain: photo-by-photo adjustments (color only, never a local retouch of a face), from the tables of this module"""
    return per_photo.adjust(o, n, soften=SOFT, tints=TINT, warmth=WARMTH, shadows=SHADOW, evenings=EVENING, red=RED)


def _enhanced(a, n):
    if n in UNGRADED:
        return adjust(a, n)
    return adjust(enhance_cache.enhanced(a, n, f"{D}/work/enhanced_ivory_cartouche", RAW), n)


enhance.soften_skin = colour_plates.soft_skin
photos.IMPROVE = _enhanced
photos.photo.cache_clear()


@functools.lru_cache(16)
def ph(n, L):
    """the photo as the film shows it (the whole chain), read at size L"""
    a = photos.photo(n, L)
    return adjust(a, n) if n.startswith("V_") else a


LL = window.read_size


# ---------------------------------------------------------------- checked framing
visible_window = window.visible_window


def boxes(n):
    """faces of the index, with their hair: [(x0, y0, x1, y1)] in fractions of the photo"""
    return [box for _, box in face_guard.faces(n, GUARD)]


def guard(n, f, ou=""):
    """records an alert if a face of the index (with its hair) is cut by the window f"""
    for _, (x0, y0, x1, y1) in face_guard.cut_faces(n, f, GUARD):
        ALERTS.add(f"face cut off {n} {ou} face {[round(v, 2) for v in (x0, y0, x1, y1)]} window {[round(v, 2) for v in f]}")


def fitted_guarded(n, W, H, z=1.0, anchor=None, ou="", L=None):
    """photo n as the film shows it, framed in W x H on its subject (or on anchor) at zoom z, with the face check"""
    return subject_crop.subject_crop(ph(n, L or LL(W, H)), n, W, H, z, anchor, lambda f: guard(n, f, ou))


# ---------------------------------------------------------------- what this look gives to the shared views (atelier/views): read when a frame is drawn
class _Look:
    """the photo as this film shows it, checked against the faces of the index; the ivory cartouche; the memory shared with colour_plates"""

    def read(s, n, L):
        return ph(n, L)

    def check(s, n, f, what=""):
        guard(n, f, what)

    def crop(s, n, W, H, z=1.0, anchor=None, what="", L=None):
        return fitted_guarded(n, W, H, z, anchor, what, L)

    def finish(s, a):
        return bright_grade(a)

    def caption(s, o, t, re, **place):
        return place_label(o, s.tr, s.fr, t, re, **place)

    def remember(s, key, make, size=10):
        return colour_plates.memo(key, make, size)


# ---------------------------------------------------------------- lettering: the cartouche of illuminated
def place_label(o, tr, fr, t, re, side="l", top=False, T=0.050, y=None):
    """ivory cartouche with a gold rule: Turkish in capitals and French in italics, TOGETHER; t = time since the entrance, re = time remaining. side: "l" (left), "r" (right) or "c" (centered)"""
    if not (tr or fr):
        return o
    return plates.corner_label(o, lambda: illuminated._plate(tr, fr, o.shape[0], T), t, re, side, top, y, slide=0.02, centre="*")


def label_rect(tr, fr, W, H, side="l", top=False, T=0.050, y=None):
    h, w = illuminated._plate(tr, fr, H, T)[0].shape[:2]
    return plates.corner_box(w, h, W, H, int(T * H * 0.5), side, top, y, centre="*")


def place(tu, fr, shots, side="l", top=False, T=0.050, y=None, start=0.0, before=0.0):
    """puts the cartouche (Turkish + French) on one shot or on several CONSECUTIVE shots (joined by cuts): the name stays for the whole group.
    start = seconds after the entrance; before = seconds removed at the end"""
    shots = held_label.as_list(shots)
    held_label.hold(shots, lambda o, t, re: place_label(o, tu, fr, t, re, side, top, T, y), held_label.from_first_shot, start, before, over=False)
    for p in shots:
        p.place_label = (tu, fr, side, top, T, y, shots)
    return shots


# ---------------------------------------------------------------- full-frame photo
class View(full_frame.ClampedFrame):
    """full-frame photo that slowly moves forward. z = (start, end), capped so that no face of the index is cut; anchor = (cx, cy) forces the center (z is then free);
    pan = (x0, x1), tilt = (y0, y1): tracking move. The photo always covers the frame (photos.view): no stretched edge."""

    form = "full"
    both = True  # a pan and a tilt given together make a diagonal move

    def __init__(s, n, z=(1.0, 1.06), anchor=None, pan=None, tilt=None, step=None):
        s.n, s.z, s.anchor, s.pan, s.tilt = n, z, anchor, pan, tilt

    def read(s, L):
        return ph(s.n, L)

    def check(s, w, h, W, H, cx, cy, zoom):
        guard(s.n, visible_window(w, h, W, H, cx, cy, max(1.0, zoom)), "View")

    def windows(s, W, H):
        a = ph(s.n, 400)
        h, w = a.shape[:2]
        return [visible_window(w, h, W, H, *s.framing(u, w, h)) for u in (0.0, 0.5, 1.0)]

    def image(s, t, d, W, H, under=None):
        return bright_grade(s.frame(t, d, W, H))


class Punch(View):
    """the photo comes closer in steps, in time with the music (from bright.Punch), without cutting a face"""

    form = "punch"

    def __init__(s, n, step=0.6, every=2, notches=(1.0, 1.14, 1.30), anchor=None):
        s.n, s.step, s.every, s.notches, s.anchor, s.pan, s.tilt = n, step, every, notches, anchor, None, None
        s.z = (notches[0], notches[-1])

    def image(s, t, d, W, H, under=None):
        a = ph(s.n, LL(W, H))
        h, w = a.shape[:2]
        cx, cy, z = beat_cuts.settling_steps(s.n, w / h, t, s.step, s.every, s.notches, s.anchor)
        guard(s.n, visible_window(w, h, W, H, cx, cy, z), "Punch")
        return bright_grade(view(a, W, H, cx, cy, z))


class Night(View):
    """entering the evening through shadow: the photo of the real shadows of the walkers on the rock darkens and warms up to the glow of a cellar"""

    form = "night"

    def image(s, t, d, W, H, under=None):
        return dimming.nightfall(View.image(s, t, d, W, H), min(1.0, t / max(d, 0.1)), t)


# ---------------------------------------------------------------- title card (from illuminated), date enlarged by 30 %
class Title(illuminated.Title):
    form = "title_card"

    def image(s, t, d, W, H, under=None):
        o, xc, T, yt = illuminated._title(s.tr, s.fr, s.n, s.date, s.anchor, s.g, W, H)
        o = o.copy()
        hc = max(T, 0.07) * 1.75
        o = write_text(o, upper_case(s.tr), xc / W, 0.435 + hc / 2 + T * 0.22, T, "lum", colour=INK, t=t - 0.10, out=9.0, spacing=0.08, step=0.022)
        o = write_text(o, s.fr, xc / W, yt / H + 0.085, 0.066, "ital", colour=C("#3a2416"), t=t - 0.30, out=9.0, step=0.010)
        if s.date:
            o = write_text(o, s.date, xc / W, 0.908, 0.052, "bask", colour=C("#3a2416"), t=t - 0.50, out=9.0, spacing=0.04, step=0.006)
        return engine.zoomed(o, 1.0 + 0.028 * min(1.0, t / max(d, 0.1)))


# ---------------------------------------------------------------- the painted map (from illuminated), small names enlarged by 30 %
MAP = painted_map.load(
    painted_map.SAMPLE.replace(".json", "_route.json")
)  # examples/maps/painted_cappadocia_route.json: the map of illuminated, completed for this film
SMALL_NAMES = MAP["enlarged"]
FRAMINGS = MAP["framings"]  # those of illuminated, some moved to leave a 40 px margin around the visible names


@functools.lru_cache(2)
def _map(S, big=1.0):
    """the map of illuminated painted S pixels high with its small names enlarged (big = 1: only those of SMALL_NAMES), kept in work/ivory_cartouche"""

    def paint():
        orig = illuminated.pil_text

        def gr(o, s, x, y, T, *a, **k):
            return orig(o, s, x, y, T * (SMALL_NAMES.get(s, 1.0) if big == 1.0 else (1.12 if s in SMALL_NAMES else 1.05 if s == "KAPADOKYA" else big)), *a, **k)

        illuminated.pil_text = gr
        try:
            return illuminated._paint(S)
        finally:
            illuminated.pil_text = orig

    a, b, e = painted_map.kept(f"{D}/work/ivory_cartouche", f"map_{S}" + ("" if big == 1.0 else f"_big{int(big * 100)}"), paint)
    return a, b, e, illuminated.cell_noise(a.shape[1], a.shape[0], max(6, S // 18), 5) + 0.5


class Map(illuminated.Map):
    """the map of illuminated: the camera glides from the framing `de` to the framing `a`, the stage `stage` gets painted; stages 1..seen are already there.
    title = (Turkish, French, date, x, y): the name of the day and its date are placed ON the map, in a cartouche, once the route is drawn (no separate title card any more). big = enlarged names (final map)"""

    form = "map"
    framings = property(lambda s: FRAMINGS)

    def __init__(s, de, a, stage=None, seen=None, arrival=0.55, when=(0.18, 0.42), title=None, big=1.0, when_title=0.36):
        illuminated.Map.__init__(s, de, a, stage, seen, arrival, when)
        s.title, s.big, s.qt = title, big, when_title

    def painting(s, S):
        return _map(S, s.big)

    def image(s, t, d, W, H, under=None):
        o = s.frame(t, d, W, H)
        if s.title:
            tu, fr, date, tx, ty = s.title
            tt = t - s.qt * d
            ee = ease_out(tt / 0.35, 3)
            if ee > 0:
                img, m = illuminated._plate(tu, fr, H, 0.056)
                hh, ww = img.shape[:2]
                o = lay(o, img, m, int(tx * W - ww / 2), int(ty * H - hh / 2 + (1 - ee) * H * 0.02), ee, shadow=0.45)
                if date:
                    e2 = ease_out((tt - 0.25) / 0.35, 3)
                    img2, m2 = illuminated._plate(None, date, H, 0.044)
                    o = lay(o, img2, m2, int(tx * W - img2.shape[1] / 2), int(ty * H + hh / 2 - H * 0.012), e2, shadow=0.35)
        return o


# ---------------------------------------------------------------- passage through a real rock opening (from carved_stone), without stretched edges
class Passage(_Look, dive_through.DiveThrough):
    """change of place by rushing into a real rock opening (carved_stone.HOLES): the opening of the photo nr shows the photo nd, the camera dives in until nd fills the screen.
    The next shot picks up nd with a straight cut (View, start z 1.0, same anchor). Redone from carved_stone.Crossing: the rock ALWAYS covers the frame (bounded translation), no edge pixel is repeated."""

    form = "passage"

    def opening(s, nr):
        return carved_stone.hole(nr), carved_stone.HOLES.get(nr, {}).get("centre", (0.5, 0.5))


# ---------------------------------------------------------------- refrain: the group photo of the day (from colour_plates), on ivory, cartouche of illuminated
@functools.lru_cache(12)
def _print(n, hp, wmax):
    return print_shots.fitted_print(ph(n, 2400), hp, wmax, bright_grade)


class Refrain(_Look, print_shots.Snapshot):
    """freeze frame: the group photo full frame, a flash, and it becomes a WHOLE print laid slightly askew on the ivory paper; below it, the day in a cartouche"""

    form = "refrain"
    push, scale, centre, shadow = 0.04, (1.20, 0.20, 0.015), 0.435, ((0.006, 0.014), 0.014, 0.42)
    flash, flash_without_click, flash_over_caption = (0.85, 0.20), False, True
    caption_wait, caption_at = 0.15, dict(side="c", y=0.915, T=0.046)

    def __init__(s, n, tr=None, fr=None, step=0.6, click=2, anchor=None, z=1.0, ang=-2.0):
        print_shots.Snapshot.__init__(s, n, tr, fr, step, click, anchor, z, ang)

    def table(s, u, W, H):
        return engine.zoomed(illuminated._blank_page(W, H, 2), 1.0 + 0.02 * u).copy()

    def whole_print(s, W, H):
        return _print(s.n, int(H * 0.74), int(W * 0.86))


# ---------------------------------------------------------------- the wall of niches, in 2D, on a real rock face
_arch = carved_openings.arch  # _arch(w, h): mask of a niche, a rectangle under a round arch


_shifted = carved_openings.shifted  # _shifted(m, dx, dy): the mask moved by (dx, dy) pixels


class Wall(_Look, carved_openings.NicheWall):
    """wall of niches: the rock face is a real photo of rock (full frame); each niche is carved into it (shadow cast by the top-left edge, lit ridge at the bottom right, dark back),
    bordered with the red paint of the dovecotes, and receives a portrait cut to the shape of the niche. The niches light up one by one, in time with the music.
    niches = [(name, (cx, cy) anchor in the photo, zoom)]; the whole face is checked against the index."""

    form = "wall"
    shape = staticmethod(lambda w, h: _arch(w, h))


# ---------------------------------------------------------------- the ring of heads
class Circle(_Look, carved_openings.TurningShaft):
    """the photo of the circle of heads slowly turns at the bottom of a cave shaft: a ROUND, SHARP iris carved in the real rock (same rock face as the niches, same cast shadow),
    which picks up the match cut of the Derinkuyu shaft. All the heads are inside the circle (radius checked against the index). c = center of the ring, r = radius (fraction of the height of the photo)"""

    form = "circle"

    def __init__(s, n, c=(0.5, 0.5), r=0.5, turns=0.30, step=None, departure=-0.12, rock_wall="NA_IMG2376"):
        carved_openings.TurningShaft.__init__(s, n, c, r, turns, step, departure, rock_wall)

    def faces(s):
        return boxes(s.n)

    def outside(s, box):
        ALERTS.add(f"face outside the circle {s.n} {[round(v, 2) for v in box]}")


# ---------------------------------------------------------------- transitions
from atelier.wipes import accents, openings


def slap(A, B, e):
    """hard cut on the beat (from colour_plates): the new image arrives slightly too close and settles"""
    return accents.settle(A, B, e, 0.07)


engine.EXTRA.update(slap=slap)


# ---------------------------------------------------------------- automated checks
def forms(L):
    """runs of more than three shots of the same form"""

    def form(p):
        f = getattr(p.view, "form", engine.class_key(p.view))
        return "pano" if f == "full" and getattr(p.view, "pan", None) else f

    return [f'more than three "{f}" shots in a row, at {p.t0:.0f} s' for f, p in shot_checks.same_form_runs(L, form)]


names = shot_checks.names_of  # names(v): the photos a view shows


def labels(L, W=1280, H=720, margin=40):
    """cartouches less than 40 px from a face of the index, or shown for less than 3 s"""

    def cartouche_of(p):
        e = getattr(p, "place_label", None)
        return (e, e[6]) if e else None

    faults = shot_checks.label_faults(
        L,
        cartouche_of,
        lambda e: label_rect(e[0], e[1], W, H, e[2], e[3], e[4], e[5]),
        lambda p: p.view.windows(W, H) if isinstance(p.view, View) else None,
        lambda p: boxes(p.view.n),
        W,
        H,
        margin,
    )
    R = []
    for kind, e, *more in faults:
        if kind == "brief":
            shots, duration = more
            R.append(f'cartouche "{e[0]}" too brief: {duration:.1f} s at {shots[0].t0:.0f} s')
        else:
            R.append(f'cartouche "{e[0]}" less than {margin} px from a face: {more[0].view.n} at {more[0].t0:.0f} s')
    return sorted(set(R))


class Glow(Lamp):
    """dark photo discovered by lamplight (carved_stone.Lamp)"""

    form = "lamp"


class Burst(_Look, beat_cuts.BeatCuts):
    """reprise of the photos of the evening, faster and faster, in hard cuts on the beats (idea from colour_plates.Loop): shots = [(name, beats, anchor)]; each photo arrives slightly too close and settles"""

    form = "burst"
    shot_kind, punch, settle, memory, rewind, check_punch = "burst", 0.04, 0.15, 8, True, False

    def __init__(s, shots, step=0.6):
        s.shots, s.step = list(shots), step
        s.ns = [p[0] for p in shots]


class Parts(colour_plates.Divided):
    """colour_plates.Divided with panels of unequal widths: weights = shares of the width (so as to slice neither a hand nor an elbow)"""

    form = "Divided"

    def __init__(s, ns, weights, **k):
        colour_plates.Divided.__init__(s, ns, **k)
        s.weights = weights

    def caption(s, o, t, re, **place):
        return o


class End(View):
    """last image: it fades to black during the last `black` seconds of the shot (at the same time as the music)"""

    def __init__(s, n, black=5.0, **k):
        View.__init__(s, n, **k)
        s.black = black

    def image(s, t, d, W, H, under=None):
        return dimming.closing_fade(View.image(s, t, d, W, H), t, d, s.black)


class Black:
    """black screen (half a second of true silence at the end)"""

    form = "black"

    def image(s, t, d, W, H, under=None):
        return np.zeros((H, W, 3), np.uint8)


def arc(A, B, e):
    """the Ottoman-arch vignette of the title cards opens to full frame: the new image is inside the arch, with its gold rule, which grows until it fills the screen"""
    return openings.arch(A, B, e, illuminated._arc, lambda o, rule: illuminated.gild(o, rule, 3))


engine.EXTRA.update(arc=arc)


class Portrait(_Look, whole_portrait.WholePortrait):
    """upright portrait shown WHOLE, full screen: the photo takes the full height, its sides are extended by its own background (the rock face) mirrored, heavily blurred and slightly darkened;
    nothing is cut. Very slow zoom; fades to black during the last `black` seconds (last shot of the film). x = position of the center of the photo (fraction of the width)"""

    form = "portrait"


class Journey(painted_map.PaintedRoute):
    """FIXED map with a continuous route: always the same overall view, nothing zooms or glides. The journey advances as a dotted line behind a big red dot; each day starts again from the previous day's arrival;
    past stages stay, pale; the drawings and names of the day appear when the dot passes them. Name of the day always at the top left. stage = 1 to 6, or "all": the whole journey retraced in one stroke (final map).
    Why: the moving map (Map) was hard to follow; hence a fixed view, a dotted line that advances and a real route."""

    form = "map"
    TITLE = MAP["title_at"]
    LINKS = MAP["links"]  # where the dot passes between the previous day's arrival and the day's start
    trip = property(lambda s: dict(places=illuminated.PLACES, route=illuminated.JOURNEY, links=s.LINKS))
    remember = staticmethod(lambda key, maker, size: colour_plates.memo(key, maker, size))

    @staticmethod
    def _path(k, H):
        """-> (link with the previous day or None, route of the day), points in pixels"""
        return Journey(k).path(k, H)

    def painting(s, S):
        return _map(S, 1.25)

    def dashes(s, m, P, ep, step):
        illuminated.route(m, P, (255, 255, 255), ep, step)

    def still_vivid(s, E):
        if s.stage != 3:
            return None
        yy, xx = np.mgrid[0 : E.shape[0], 0 : E.shape[1]].astype(np.float32) / E.shape[0]
        return (E == 2) & (xx < 0.245) & (yy > 0.40) & (yy < 0.625)  # Selime, drawn the day before, is the stage of the day: it stays vivid

    def draw_title(s, o, title, W, H):
        tu, fr, date = title
        img, m = illuminated._plate(tu, fr, H, 0.051)
        x, y = s.TITLE
        o = lay(o, img, m, int(x * W - img.shape[1] / 2), int(y * H - img.shape[0] / 2), 1.0, shadow=0.45)
        i2, m2 = illuminated._plate(None, date, H, 0.044)
        return lay(o, i2, m2, int(x * W - i2.shape[1] / 2), int(y * H + img.shape[0] / 2 - H * 0.012), 1.0, shadow=0.35)
