"""kapa.py: the final film « Cappadoce » (Cappadocia, made in December 2026): the best of versions A (roc.py), B (pote.py) and C (mini.py), brought together.
ONE graphic family: that of C (ivory cartouche with a gold rule, serif capitals for Turkish, italics for French), reserved for the lettering, the title cards and the map.
All photos are shown FULL FRAME. The cave-dwelling elements (rock window, lamp, wall of niches, shadows) come from A, redone without stretched edges.

ENHANCEMENT CHAIN (a single one for the whole film, plugged in here after all the imports, each of which plugs in its own):
  1. `ameliorer.mieux` from the atelier, with the soft skin of B (`pote.peau_douce`, which replaces `ameliorer.peau`: only true flesh tones are kept, smoothed map);
     own cache: work/mieux_k/. The photos in `BRUT` only go through the gentle color grading (`photos.etalon`).
  2. then, photo by photo: `TEINTE` (global white balance, from B), `CHAUD` (warming of the blue shadows, from C), `SOIR` (magenta skin of flash photos, `mini.soir` from C), `DOUX` (denoising),
     `ROUGE` (reds held back).
  The three extended visuals (V_…_long) do not go through `photos.MIEUX`: `ph()` applies step 2 to them. mini.SOIR, mini.CHAUD and pote.TEINTE stay empty.

Views:
- Vue: full-frame photo that slowly moves forward; Coup: the photo comes closer in steps, on the beat; Fin: last image, fades to black; Noir: black screen;
- Titre: title card of C, date enlarged;
- Carte: painted map of C, small names enlarged; Trajet: fixed map with a continuous dotted route;
- Passage: passage through a real rock opening, from A, without stretched edges;
- Refrain: group photo of the day, from B, as a print on ivory;
- Mur: wall of niches in 2D on a real rock face;
- Nuit: the shadows darken, entering the evening;
- Ronde: the circle of heads turns at the bottom of a shaft;
- Lueur: dark photo discovered by lamplight (roc.Lampe from A);
- Rafale: reprise of the evening photos in hard cuts on the beats; Parts: split screen with panels of unequal widths;
- Portrait: upright portrait shown whole, full screen.
Transitions: claque (hard cut on the beat), arc (the Ottoman arch opens to full frame).
Lettering: `lieu()` puts a cartouche on one shot or on several consecutive shots.
Check: each reframing compares its window with the faces of the index -> ALERTES."""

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
from atelier.core.engine import lisse, sort, ecrire
from atelier.core.photos import vue, cadre, IDX, D
from atelier.themes.bright import vif
from atelier.themes.illuminated import maj, C, PAPIER, ENCRE, SEPIA, poser, cartouche, forme_cartouche, pil_texte, larg_px, papier, poly
from atelier.themes.carved_stone import Lampe

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
ameliorer = enhance
tropique = bright
tuf = rock_windows
roc = carved_stone
mini = illuminated
pote = colour_plates

NU = set()  # photos left with their original light (already bright: the color grading would burn the skin)
BRUT, TEINTE, CHAUD, SOIR, DOUX, ROUGE, OMBRE = set(), {}, {}, {}, {}, {}, {}
ALERTES = face_guard.registry("kapa")
GARDE = face_guard.Profile(left=0.12, top=0.32, right=1.12, bottom=1.12, min_area=0.0006, out_tol=0.004)  # the hair and the chin this style wants whole


def regler(o, n):
    """step 2 of the chain: photo-by-photo adjustments (color only, never a local retouch of a face), from the tables of this module"""
    return per_photo.adjust(o, n, soften=DOUX, tints=TEINTE, warmth=CHAUD, shadows=OMBRE, evenings=SOIR, red=ROUGE)


def _mieux(a, n):
    if n in NU:
        return regler(a, n)
    return regler(enhance_cache.enhanced(a, n, f"{D}/work/mieux_k", BRUT), n)


enhance.peau = colour_plates.peau_douce
photos.MIEUX = _mieux
photos.photo.cache_clear()


@functools.lru_cache(16)
def ph(n, L):
    """the photo as the film shows it (the whole chain), read at size L"""
    a = photos.photo(n, L)
    return regler(a, n) if n.startswith("V_") else a


LL = window.read_size


# ---------------------------------------------------------------- checked framing
fen = window.visible_window


def boites(n):
    """faces of the index, with their hair: [(x0, y0, x1, y1)] in fractions of the photo"""
    return [box for _, box in face_guard.faces(n, GARDE)]


def garde(n, f, ou=""):
    """records an alert if a face of the index (with its hair) is cut by the window f"""
    for _, (x0, y0, x1, y1) in face_guard.cut_faces(n, f, GARDE):
        ALERTES.add(f"visage coupé {n} {ou} visage {[round(v, 2) for v in (x0, y0, x1, y1)]} fenêtre {[round(v, 2) for v in f]}")


def cadk(n, W, H, z=1.0, ancre=None, ou="", L=None):
    """photo n as the film shows it, framed in W x H on its subject (or on ancre) at zoom z, with the face check"""
    return subject_crop.subject_crop(ph(n, L or LL(W, H)), n, W, H, z, ancre, lambda f: garde(n, f, ou))


# ---------------------------------------------------------------- what this look gives to the shared views (atelier/views): read when a frame is drawn
class _Look:
    """the photo as this film shows it, checked against the faces of the index; the ivory cartouche; the memory shared with pote"""

    def read(s, n, L):
        return ph(n, L)

    def check(s, n, f, what=""):
        garde(n, f, what)

    def crop(s, n, W, H, z=1.0, ancre=None, what="", L=None):
        return cadk(n, W, H, z, ancre, what, L)

    def finish(s, a):
        return vif(a)

    def caption(s, o, t, re, **place):
        return etq(o, s.tr, s.fr, t, re, **place)

    def remember(s, key, make, size=10):
        return colour_plates.memo(key, make, size)


# ---------------------------------------------------------------- lettering: the cartouche of C
def etq(o, tr, fr, t, re, cote="g", haut=False, T=0.050, y=None):
    """ivory cartouche with a gold rule: Turkish in capitals and French in italics, TOGETHER; t = time since the entrance, re = time remaining. cote: g (left), d (right) or c (centered)"""
    if not (tr or fr):
        return o
    return plates.corner_label(o, lambda: illuminated._plaque(tr, fr, o.shape[0], T), t, re, cote, haut, y, slide=0.02, centre="*")


def rect_etq(tr, fr, W, H, cote="g", haut=False, T=0.050, y=None):
    h, w = illuminated._plaque(tr, fr, H, T)[0].shape[:2]
    return plates.corner_box(w, h, W, H, int(T * H * 0.5), cote, haut, y, centre="*")


def lieu(tu, fr, plans, cote="g", haut=False, T=0.050, y=None, debut=0.0, avant=0.0):
    """puts the cartouche (Turkish + French) on one shot or on several CONSECUTIVE shots (joined by cuts): the name stays for the whole group.
    debut = seconds after the entrance; avant = seconds removed at the end"""
    plans = held_label.as_list(plans)
    held_label.hold(plans, lambda o, t, re: etq(o, tu, fr, t, re, cote, haut, T, y), held_label.from_first_shot, debut, avant, over=False)
    for p in plans:
        p.etq = (tu, fr, cote, haut, T, y, plans)
    return plans


# ---------------------------------------------------------------- full-frame photo
class Vue(full_frame.ClampedFrame):
    """full-frame photo that slowly moves forward. z = (start, end), capped so that no face of the index is cut; ancre = (cx, cy) forces the center (z is then free);
    pan = (x0, x1), tilt = (y0, y1): tracking move. The photo always covers the frame (photos.vue): no stretched edge."""

    forme = "plein"
    both = True  # a pan and a tilt given together make a diagonal move

    def __init__(s, n, z=(1.0, 1.06), ancre=None, pan=None, tilt=None, pas=None):
        s.n, s.z, s.ancre, s.pan, s.tilt = n, z, ancre, pan, tilt

    cadrage = full_frame.ClampedFrame.framing

    def read(s, L):
        return ph(s.n, L)

    def check(s, w, h, W, H, cx, cy, zoom):
        garde(s.n, fen(w, h, W, H, cx, cy, max(1.0, zoom)), "Vue")

    def fenetres(s, W, H):
        a = ph(s.n, 400)
        h, w = a.shape[:2]
        return [fen(w, h, W, H, *s.cadrage(u, w, h)) for u in (0.0, 0.5, 1.0)]

    def image(s, t, d, W, H, dessous=None):
        return vif(s.frame(t, d, W, H))


class Coup(Vue):
    """the photo comes closer in steps, in time with the music (from tropique.Coup), without cutting a face"""

    forme = "coup"

    def __init__(s, n, pas=0.6, tous=2, crans=(1.0, 1.14, 1.30), ancre=None):
        s.n, s.pas, s.tous, s.crans, s.ancre, s.pan, s.tilt = n, pas, tous, crans, ancre, None, None
        s.z = (crans[0], crans[-1])

    def image(s, t, d, W, H, dessous=None):
        a = ph(s.n, LL(W, H))
        h, w = a.shape[:2]
        cx, cy, z = beat_cuts.settling_steps(s.n, w / h, t, s.pas, s.tous, s.crans, s.ancre)
        garde(s.n, fen(w, h, W, H, cx, cy, z), "Coup")
        return vif(vue(a, W, H, cx, cy, z))


class Nuit(Vue):
    """entering the evening through shadow: the photo of the real shadows of the walkers on the rock darkens and warms up to the glow of a cellar"""

    forme = "nuit"

    def image(s, t, d, W, H, dessous=None):
        return dimming.nightfall(Vue.image(s, t, d, W, H), min(1.0, t / max(d, 0.1)), t)


# ---------------------------------------------------------------- title card (from C), date enlarged by 30 %
class Titre(illuminated.Titre):
    forme = "carton"

    def image(s, t, d, W, H, dessous=None):
        o, xc, T, yt = illuminated._titre(s.tr, s.fr, s.n, s.date, s.ancre, s.g, W, H)
        o = o.copy()
        hc = max(T, 0.07) * 1.75
        o = ecrire(o, maj(s.tr), xc / W, 0.435 + hc / 2 + T * 0.22, T, "lum", coul=ENCRE, t=t - 0.10, sortie=9.0, inter=0.08, pas=0.022)
        o = ecrire(o, s.fr, xc / W, yt / H + 0.085, 0.066, "ital", coul=C("#3a2416"), t=t - 0.30, sortie=9.0, pas=0.010)
        if s.date:
            o = ecrire(o, s.date, xc / W, 0.908, 0.052, "bask", coul=C("#3a2416"), t=t - 0.50, sortie=9.0, inter=0.04, pas=0.006)
        return engine.zoomer(o, 1.0 + 0.028 * min(1.0, t / max(d, 0.1)))


# ---------------------------------------------------------------- the painted map (from C), small names enlarged by 30 %
CARTE = painted_map.load(
    painted_map.SAMPLE.replace(".json", "_route.json")
)  # examples/maps/painted_cappadocia_route.json: the map of C, completed for this film
PETITS = CARTE["enlarged"]
CADRES = CARTE["framings"]  # those of C, some moved to leave a 40 px margin around the visible names


@functools.lru_cache(2)
def _carte(S, gros=1.0):
    """the map of C painted S pixels high with its small names enlarged (gros = 1: only those of PETITS), kept in work/kapa"""

    def paint():
        orig = illuminated.pil_texte

        def gr(o, s, x, y, T, *a, **k):
            return orig(o, s, x, y, T * (PETITS.get(s, 1.0) if gros == 1.0 else (1.12 if s in PETITS else 1.05 if s == "KAPADOKYA" else gros)), *a, **k)

        illuminated.pil_texte = gr
        try:
            return illuminated._peindre(S)
        finally:
            illuminated.pil_texte = orig

    a, b, e = painted_map.kept(f"{D}/work/kapa", f"carte_{S}" + ("" if gros == 1.0 else f"_g{int(gros * 100)}"), paint)
    return a, b, e, illuminated.bruit(a.shape[1], a.shape[0], max(6, S // 18), 5) + 0.5


class Carte(illuminated.Carte):
    """the map of C: the camera glides from the framing `de` to the framing `a`, the stage `etape` gets painted; stages 1..vu are already there.
    titre = (Turkish, French, date, x, y): the name of the day and its date are placed ON the map, in a cartouche, once the route is drawn (no separate title card any more). gros = enlarged names (final map)"""

    forme = "carte"
    framings = property(lambda s: CADRES)

    def __init__(s, de, a, etape=None, vu=None, arrive=0.55, quand=(0.18, 0.42), titre=None, gros=1.0, quand_titre=0.36):
        illuminated.Carte.__init__(s, de, a, etape, vu, arrive, quand)
        s.titre, s.gros, s.qt = titre, gros, quand_titre

    def painting(s, S):
        return _carte(S, s.gros)

    def image(s, t, d, W, H, dessous=None):
        o = s.frame(t, d, W, H)
        if s.titre:
            tu, fr, date, tx, ty = s.titre
            tt = t - s.qt * d
            ee = sort(tt / 0.35, 3)
            if ee > 0:
                img, m = illuminated._plaque(tu, fr, H, 0.056)
                hh, ww = img.shape[:2]
                o = poser(o, img, m, int(tx * W - ww / 2), int(ty * H - hh / 2 + (1 - ee) * H * 0.02), ee, ombre=0.45)
                if date:
                    e2 = sort((tt - 0.25) / 0.35, 3)
                    img2, m2 = illuminated._plaque(None, date, H, 0.044)
                    o = poser(o, img2, m2, int(tx * W - img2.shape[1] / 2), int(ty * H + hh / 2 - H * 0.012), e2, ombre=0.35)
        return o


# ---------------------------------------------------------------- passage through a real rock opening (from A), without stretched edges
class Passage(_Look, dive_through.DiveThrough):
    """change of place by rushing into a real rock opening (roc.TROUS): the opening of the photo nr shows the photo nd, the camera dives in until nd fills the screen.
    The next shot picks up nd with a straight cut (Vue, start z 1.0, same anchor). Redone from roc.Traversee: the rock ALWAYS covers the frame (bounded translation), no edge pixel is repeated."""

    forme = "passage"

    def opening(s, nr):
        return carved_stone.trou(nr), carved_stone.TROUS.get(nr, {}).get("centre", (0.5, 0.5))


# ---------------------------------------------------------------- refrain: the group photo of the day (from B), on ivory, cartouche of C
@functools.lru_cache(12)
def _tirage(n, hp, wmax):
    return print_shots.fitted_print(ph(n, 2400), hp, wmax, vif)


class Refrain(_Look, print_shots.Snapshot):
    """freeze frame: the group photo full frame, a flash, and it becomes a WHOLE print laid slightly askew on the ivory paper; below it, the day in a cartouche"""

    forme = "refrain"
    push, scale, centre, shadow = 0.04, (1.20, 0.20, 0.015), 0.435, ((0.006, 0.014), 0.014, 0.42)
    flash, flash_without_click, flash_over_caption = (0.85, 0.20), False, True
    caption_wait, caption_at = 0.15, dict(cote="c", y=0.915, T=0.046)

    def __init__(s, n, tr=None, fr=None, pas=0.6, clic=2, ancre=None, z=1.0, ang=-2.0):
        print_shots.Snapshot.__init__(s, n, tr, fr, pas, clic, ancre, z, ang)

    def table(s, u, W, H):
        return engine.zoomer(illuminated._page_vide(W, H, 2), 1.0 + 0.02 * u).copy()

    def whole_print(s, W, H):
        return _tirage(s.n, int(H * 0.74), int(W * 0.86))


# ---------------------------------------------------------------- the wall of niches, in 2D, on a real rock face
_arche = carved_openings.arch  # _arche(w, h): mask of a niche, a rectangle under a round arch


_dec = carved_openings.shifted  # _dec(m, dx, dy): the mask moved by (dx, dy) pixels


class Mur(_Look, carved_openings.NicheWall):
    """wall of niches: the rock face is a real photo of rock (full frame); each niche is carved into it (shadow cast by the top-left edge, lit ridge at the bottom right, dark back),
    bordered with the red paint of the dovecotes, and receives a portrait cut to the shape of the niche. The niches light up one by one, in time with the music.
    niches = [(name, (cx, cy) anchor in the photo, zoom)]; the whole face is checked against the index."""

    forme = "mur"
    shape = staticmethod(lambda w, h: _arche(w, h))


# ---------------------------------------------------------------- the ring of heads
class Ronde(_Look, carved_openings.TurningShaft):
    """the photo of the circle of heads slowly turns at the bottom of a cave shaft: a ROUND, SHARP iris carved in the real rock (same rock face as the niches, same cast shadow),
    which picks up the match cut of the Derinkuyu shaft. All the heads are inside the circle (radius checked against the index). c = center of the ring, r = radius (fraction of the height of the photo)"""

    forme = "ronde"

    def __init__(s, n, c=(0.5, 0.5), r=0.5, tours=0.30, pas=None, depart=-0.12, paroi="NA_IMG2376"):
        carved_openings.TurningShaft.__init__(s, n, c, r, tours, pas, depart, paroi)

    def faces(s):
        return boites(s.n)

    def outside(s, box):
        ALERTES.add(f"visage hors de la ronde {s.n} {[round(v, 2) for v in box]}")


# ---------------------------------------------------------------- transitions
from atelier.wipes import accents, openings


def claque(A, B, e):
    """hard cut on the beat (from B): the new image arrives slightly too close and settles"""
    return accents.settle(A, B, e, 0.07)


engine.EXTRA.update(claque=claque)


# ---------------------------------------------------------------- automated checks
def formes(L):
    """runs of more than three shots of the same form"""

    def forme(p):
        f = getattr(p.vue, "forme", engine.class_key(p.vue))
        return "pano" if f == "plein" and getattr(p.vue, "pan", None) else f

    return [f"plus de trois plans « {f} » à la suite à {p.t0:.0f} s" for f, p in shot_checks.same_form_runs(L, forme)]


noms = shot_checks.names_of  # noms(v): the photos a view shows


def etiquettes(L, W=1280, H=720, marge=40):
    """cartouches less than 40 px from a face of the index, or shown for less than 3 s"""

    def cartouche_de(p):
        e = getattr(p, "etq", None)
        return (e, e[6]) if e else None

    faults = shot_checks.label_faults(
        L,
        cartouche_de,
        lambda e: rect_etq(e[0], e[1], W, H, e[2], e[3], e[4], e[5]),
        lambda p: p.vue.fenetres(W, H) if isinstance(p.vue, Vue) else None,
        lambda p: boites(p.vue.n),
        W,
        H,
        marge,
    )
    R = []
    for kind, e, *more in faults:
        if kind == "brief":
            plans, dur = more
            R.append(f"cartouche « {e[0]} » trop bref : {dur:.1f} s à {plans[0].t0:.0f} s")
        else:
            R.append(f"cartouche « {e[0]} » à moins de {marge} px d'un visage : {more[0].vue.n} à {more[0].t0:.0f} s")
    return sorted(set(R))


class Lueur(Lampe):
    """dark photo discovered by lamplight (roc.Lampe from A)"""

    forme = "lampe"


class Rafale(_Look, beat_cuts.BeatCuts):
    """reprise of the photos of the evening, faster and faster, in hard cuts on the beats (idea from pote.Boucle): plans = [(name, beats, anchor)]; each photo arrives slightly too close and settles"""

    forme = "rafale"
    name, punch, settle, memory, rewind, check_punch = "rafale", 0.04, 0.15, 8, True, False

    def __init__(s, plans, pas=0.6):
        s.plans, s.pas = list(plans), pas
        s.ns = [p[0] for p in plans]


class Parts(colour_plates.Divise):
    """pote.Divise with panels of unequal widths: poids = shares of the width (so as to slice neither a hand nor an elbow)"""

    forme = "Divise"

    def __init__(s, ns, poids, **k):
        colour_plates.Divise.__init__(s, ns, **k)
        s.poids = poids

    def caption(s, o, t, re, **place):
        return o


class Fin(Vue):
    """last image: it fades to black during the last `noir` seconds of the shot (at the same time as the music)"""

    def __init__(s, n, noir=5.0, **k):
        Vue.__init__(s, n, **k)
        s.noir = noir

    def image(s, t, d, W, H, dessous=None):
        return dimming.closing_fade(Vue.image(s, t, d, W, H), t, d, s.noir)


class Noir:
    """black screen (half a second of true silence at the end)"""

    forme = "noir"

    def image(s, t, d, W, H, dessous=None):
        return np.zeros((H, W, 3), np.uint8)


def arc(A, B, e):
    """the Ottoman-arch vignette of the title cards opens to full frame: the new image is inside the arch, with its gold rule, which grows until it fills the screen"""
    return openings.arch(A, B, e, illuminated._arc, lambda o, rule: illuminated.dorer(o, rule, 3))


engine.EXTRA.update(arc=arc)


class Portrait(_Look, whole_portrait.WholePortrait):
    """upright portrait shown WHOLE, full screen: the photo takes the full height, its sides are extended by its own background (the rock face) mirrored, heavily blurred and slightly darkened;
    nothing is cut. Very slow zoom; fades to black during the last `noir` seconds (last shot of the film). x = position of the center of the photo (fraction of the width)"""

    forme = "portrait"


class Trajet(painted_map.PaintedRoute):
    """FIXED map with a continuous route: always the same overall view, nothing zooms or glides. The journey advances as a dotted line behind a big red dot; each day starts again from the previous day's arrival;
    past stages stay, pale; the drawings and names of the day appear when the dot passes them. Name of the day always at the top left. etape = 1 to 6, or "tout": the whole journey retraced in one stroke (final map).
    Why: the moving map (Carte) was hard to follow; hence a fixed view, a dotted line that advances and a real route."""

    forme = "carte"
    TITRE = CARTE["title_at"]
    LIENS = CARTE["links"]  # where the dot passes between the previous day's arrival and the day's start
    trip = property(lambda s: dict(places=illuminated.LIEUX, route=illuminated.TRAJET, links=s.LIENS))
    remember = staticmethod(lambda cle, fab, taille: colour_plates.memo(cle, fab, taille))

    @staticmethod
    def _chemin(k, H):
        """-> (link with the previous day or None, route of the day), points in pixels"""
        return Trajet(k).path(k, H)

    def painting(s, S):
        return _carte(S, 1.25)

    def dashes(s, m, P, ep, pas):
        illuminated.route(m, P, (255, 255, 255), ep, pas)

    def still_vivid(s, E):
        if s.etape != 3:
            return None
        yy, xx = np.mgrid[0 : E.shape[0], 0 : E.shape[1]].astype(np.float32) / E.shape[0]
        return (E == 2) & (xx < 0.245) & (yy > 0.40) & (yy < 0.625)  # Selime, drawn the day before, is the stage of the day: it stays vivid

    def title(s, o, titre, W, H):
        tu, fr, date = titre
        img, m = illuminated._plaque(tu, fr, H, 0.051)
        x, y = s.TITRE
        o = poser(o, img, m, int(x * W - img.shape[1] / 2), int(y * H - img.shape[0] / 2), 1.0, ombre=0.45)
        i2, m2 = illuminated._plaque(None, date, H, 0.044)
        return poser(o, i2, m2, int(x * W - i2.shape[1] / 2), int(y * H + img.shape[0] / 2 - H * 0.012), 1.0, ombre=0.35)
