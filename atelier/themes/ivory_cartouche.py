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
from atelier.grading import enhance_cache
from atelier.framing import face_guard, window
from atelier.compose import paste
from atelier.views import full_frame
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
    """step 2 of the chain: photo-by-photo adjustments (color only, never a local retouch of a face)"""
    if n in DOUX:
        h, c = DOUX[n]
        o = cv2.fastNlMeansDenoisingColored(o, None, h, c, 5, 15)
    if n in TEINTE:
        g = TEINTE[n]
        f = o.astype(np.float32) * np.array(g[:3], np.float32)
        if len(g) > 3:
            m = f.mean(2, keepdims=True)
            f = m + (f - m) * g[3]
        o = np.clip(f, 0, 255).astype(np.uint8)
    if n in CHAUD:
        k, ga = CHAUD[n]
        lab = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] = 255 * (lab[..., 0] / 255) ** ga
        lab[..., 2] += k
        lab[..., 1] += k * 0.25
        o = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if n in OMBRE:
        lift, chaud = OMBRE[n]
        lab = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
        w = np.clip(1 - lab[..., 0] / 185, 0, 1) ** 1.3
        lab[..., 0] += lift * w * np.clip(lab[..., 0] / 60, 0, 1)
        lab[..., 2] += chaud * w
        lab[..., 1] += chaud * 0.3 * w
        o = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if n in SOIR:
        o = illuminated.soir(o, SOIR[n])
    if n in ROUGE:
        lab = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
        a = lab[..., 1] - 128
        lab[..., 1] = 128 + np.where(a > 0, a * ROUGE[n], a)
        o = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return o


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
    a = ph(n, L or LL(W, H))
    h, w = a.shape[:2]
    cx, cy, zm = cadre(n, w / h)
    if ancre:
        cx, cy = ancre
    garde(n, fen(w, h, W, H, cx, cy, z), ou)
    return vue(a, W, H, cx, cy, z)


# ---------------------------------------------------------------- lettering: the cartouche of C
def etq(o, tr, fr, t, re, cote="g", haut=False, T=0.050, y=None):
    """ivory cartouche with a gold rule: Turkish in capitals and French in italics, TOGETHER; t = time since the entrance, re = time remaining. cote: g (left), d (right) or c (centered)"""
    if not (tr or fr):
        return o
    e = sort(t / 0.35, 3) * min(1.0, max(0.0, re / 0.25))
    if e <= 0:
        return o
    H, W = o.shape[:2]
    img, al = illuminated._plaque(tr, fr, H, T)
    h, w = img.shape[:2]
    x = int(W * 0.030 - (1 - e) * W * 0.02) if cote == "g" else int(W * 0.970 - w + (1 - e) * W * 0.02) if cote == "d" else (W - w) // 2
    yy = int(y * H - h / 2) if y is not None else (int(H * 0.045) if haut else int(H * 0.955 - h))
    return poser(o, img, al, x, yy, e)


def rect_etq(tr, fr, W, H, cote="g", haut=False, T=0.050, y=None):
    img, al = illuminated._plaque(tr, fr, H, T)
    h, w = img.shape[:2]
    m = int(T * H * 0.5)
    x = int(W * 0.030) if cote == "g" else int(W * 0.970 - w) if cote == "d" else (W - w) // 2
    yy = int(y * H - h / 2) if y is not None else (int(H * 0.045) if haut else int(H * 0.955 - h))
    return x + m, yy + m, x + w - m, yy + h - m


def lieu(tu, fr, plans, cote="g", haut=False, T=0.050, y=None, debut=0.0, avant=0.0):
    """puts the cartouche (Turkish + French) on one shot or on several CONSECUTIVE shots (joined by cuts): the name stays for the whole group.
    debut = seconds after the entrance; avant = seconds removed at the end"""
    plans = plans if isinstance(plans, list) else [plans]
    for p in plans:
        p.dessus = lambda o, tl, re, p=p: etq(o, tu, fr, p.t0 + tl - plans[0].t0 - debut, plans[-1].t1 - p.t0 - tl - avant, cote, haut, T, y)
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
        cx, cy, zm = cadre(s.n, w / h)
        if s.ancre:
            cx, cy = s.ancre
            zm = 9.0
        tb = max(0.0, t - 0.25)
        i = min(len(s.crans) - 1, int(tb / (s.pas * s.tous)))
        v = tb - i * s.pas * s.tous
        z = min(s.crans[i], max(1.0, zm)) * (1 + 0.03 * (1 - sort(v / 0.18, 2)) * (1 if i else 0))
        k = min(1.0, (z - 1) / max(0.01, s.crans[-1] - 1) * 1.5)
        c = (0.5 + (cx - 0.5) * k, 0.5 + (cy - 0.5) * k)
        garde(s.n, fen(w, h, W, H, c[0], c[1], z), "Coup")
        return vif(vue(a, W, H, c[0], c[1], z))


class Nuit(Vue):
    """entering the evening through shadow: the photo of the real shadows of the walkers on the rock darkens and warms up to the glow of a cellar"""

    forme = "nuit"

    def image(s, t, d, W, H, dessous=None):
        o = Vue.image(s, t, d, W, H).astype(np.float32)
        u = min(1.0, t / max(d, 0.1))
        k = lisse((u - 0.22) / 0.56)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        feu = np.clip(1.15 - np.hypot((x - W * 0.5) / W, (y - H * 0.62) / H) * 1.3, 0.0, 1.0)
        L = (1 - k) + k * (0.30 + 0.50 * feu * (1 + 0.05 * math.sin(t * 13.0) + 0.03 * math.sin(t * 29.0)))
        o = o * L[..., None] * (1 + k * (np.array((0.72, 0.95, 1.18), np.float32) - 1))
        return np.clip(o, 0, 255).astype(np.uint8)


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
PETITS = {"HASAN DAĞI": 1.30, "ERCİYES DAĞI": 1.30, "Kızılırmak": 1.30}

CADRES = dict(illuminated.CADRES)
CADRES.update(
    {2: (0.37, 0.715, 1.72), 1: (0.825, 0.715, 2.05), 3: (0.98, 0.70, 1.62), 4: (1.42, 0.645, 2.4), 6: (1.27, 0.20, 2.05), "fin": (0.889, 0.5, 1.0)}
)  # 40 px margin around the visible names


@functools.lru_cache(2)
def _carte(S, gros=1.0):
    d = f"{D}/work/kapa"
    f = f"{d}/carte_{S}" + ("" if gros == 1.0 else f"_g{int(gros * 100)}")
    if not os.path.exists(f + "_c.png"):
        os.makedirs(d, exist_ok=True)
        orig = illuminated.pil_texte

        def gr(o, s, x, y, T, *a, **k):
            return orig(o, s, x, y, T * (PETITS.get(s, 1.0) if gros == 1.0 else (1.12 if s in PETITS else 1.05 if s == "KAPADOKYA" else gros)), *a, **k)

        illuminated.pil_texte = gr
        try:
            a, b, e = illuminated._peindre(S)
        finally:
            illuminated.pil_texte = orig
        t = f".{os.getpid()}.png"
        for nom, im in (("_a", a), ("_e", e), ("_c", b)):
            cv2.imwrite(f + nom + t, im)
            os.replace(f + nom + t, f + nom + ".png")
    a, b, e = cv2.imread(f + "_a.png"), cv2.imread(f + "_c.png"), cv2.imread(f + "_e.png", 0)
    return a, b, e, illuminated.bruit(a.shape[1], a.shape[0], max(6, S // 18), 5) + 0.5


class Carte(illuminated.Carte):
    """the map of C: the camera glides from the framing `de` to the framing `a`, the stage `etape` gets painted; stages 1..vu are already there.
    titre = (Turkish, French, date, x, y): the name of the day and its date are placed ON the map, in a cartouche, once the route is drawn (no separate title card any more). gros = enlarged names (final map)"""

    forme = "carte"

    def __init__(s, de, a, etape=None, vu=None, arrive=0.55, quand=(0.18, 0.42), titre=None, gros=1.0, quand_titre=0.36):
        illuminated.Carte.__init__(s, de, a, etape, vu, arrive, quand)
        s.titre, s.gros, s.qt = titre, gros, quand_titre

    def image(s, t, d, W, H, dessous=None):
        S = min(3 * H, 4320)
        A, Cc, E, N = _carte(S, s.gros)
        Wm, Hm = A.shape[1], A.shape[0]
        u = min(1.0, t / max(d, 0.1))
        k = engine._va(min(1.0, u / s.arrive)) if s.arrive < 1 else engine._va(u)
        (x0, y0, z0), (x1, y1, z1) = CADRES[s.de], CADRES[s.a]
        z = math.exp(math.log(z0) + (math.log(z1) - math.log(z0)) * k) * (1 + 0.03 * u)
        cx, cy = x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
        w, h = Wm / z, Hm / z
        X0 = int(min(max(0, cx * S - w / 2), Wm - w))
        Y0 = int(min(max(0, cy * S - h / 2), Hm - h))
        X1, Y1 = int(X0 + w), int(Y0 + h)
        it = cv2.INTER_AREA if w > W * 1.05 else cv2.INTER_LINEAR
        a = cv2.resize(A[Y0:Y1, X0:X1], (W, H), interpolation=it)
        c = cv2.resize(Cc[Y0:Y1, X0:X1], (W, H), interpolation=it)
        e = cv2.resize(E[Y0:Y1, X0:X1], (W, H), interpolation=cv2.INTER_NEAREST)
        al = (e <= s.vu).astype(np.float32)
        al[e == 0] = 0
        if s.etape:
            n = cv2.resize(N[Y0:Y1, X0:X1], (W, H), interpolation=cv2.INTER_LINEAR)
            p = lisse((u - s.quand[0]) / s.quand[1])
            al = np.where(e == s.etape, np.clip((p * 1.5 - n) / 0.22, 0, 1), al)
        al = cv2.GaussianBlur(al, (0, 0), 1.2)[..., None]
        o = (a * (1 - al) + c * al).astype(np.uint8)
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
class Passage:
    """change of place by rushing into a real rock opening (roc.TROUS): the opening of the photo nr shows the photo nd, the camera dives in until nd fills the screen.
    The next shot picks up nd with a straight cut (Vue, start z 1.0, same anchor). Redone from roc.Traversee: the rock ALWAYS covers the frame (bounded translation), no edge pixel is repeated."""

    forme = "passage"

    def __init__(s, nr, nd, ancre=None, depart=0.20, pas=None, halo=0.30):
        s.nr, s.nd, s.ancre, s.depart, s.halo = nr, nd, ancre, depart, halo
        s.n = nd
        s._c = {}

    def _prep(s, W, H):
        if (W, H) not in s._c:
            c = carved_stone.TROUS.get(s.nr, {})
            a = ph(s.nr, int(max(W, H) * 2.0))
            h, w = a.shape[:2]
            m = cv2.resize(carved_stone.trou(s.nr), (w, h), interpolation=cv2.INTER_LINEAR)
            S = max(W / w, H / h)
            cx, cy = c.get("centre", (0.5, 0.5))
            tx = min(0, max(W - S * w, W / 2 - S * cx * w))
            ty = min(0, max(H - S * h, H / 2 - S * cy * h))
            M0 = np.float32([[S, 0, tx], [0, S, ty]])
            m0 = cv2.warpAffine(m, M0, (W, H), flags=cv2.INTER_AREA)
            dist = cv2.distanceTransform((m0 > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
            _, rmax, _, ctr = cv2.minMaxLoc(dist)
            Zf = math.hypot(W, H) / 2 / max(rmax, 6.0) * 1.30
            s._c = {(W, H): (a, m, M0, np.array(ctr, np.float32), Zf)}
        return s._c[(W, H)]

    def image(s, t, d, W, H, dessous=None):
        a, m, M0, c, Zf = s._prep(W, H)
        h, w = a.shape[:2]
        u = min(1.0, t / max(d, 0.1))
        al = lisse((u - s.depart * 0.35) / (s.depart * 0.65))
        e = min(1.0, max(0.0, (u - s.depart) / (0.94 - s.depart)))
        e = e**2.2 * (3 - 2 * e)
        ctr = np.array([W / 2, H / 2], np.float32)

        def M(zz):
            tx, ty = c + (ctr - c) * e - c * zz
            A = np.float32([[zz, 0, tx], [0, zz, ty], [0, 0, 1]]) @ np.vstack([M0, [0, 0, 1]])
            A[0, 2] = min(0.0, max(W - A[0, 0] * w, A[0, 2]))  # the rock always covers the frame
            A[1, 2] = min(0.0, max(H - A[1, 1] * h, A[1, 2]))
            return A[:2].astype(np.float32)

        z = math.exp(math.log(Zf) * e) * (1 + 0.03 * min(1.0, u / max(0.01, s.depart)))
        fl = cv2.INTER_AREA if z * M0[0, 0] < 0.6 else cv2.INTER_LINEAR
        rw = cv2.warpAffine(a, M(z), (W, H), flags=fl).astype(np.float32)
        mw = cv2.warpAffine(m, M(z), (W, H), flags=cv2.INTER_LINEAR)
        v = e * (1 - e) * 4
        if v > 0.08:
            for k in (1 + 0.015 * v, 1 + 0.03 * v, 1 + 0.045 * v, 1 + 0.06 * v):
                rw += cv2.warpAffine(a, M(z * k), (W, H), flags=cv2.INTER_LINEAR)
            rw /= 5
        if e >= 1:
            mw[:] = 1.0
        dd = cadk(s.nd, W, H, 1.0 + 0.16 * (1 - e) ** 1.5, s.ancre, "Passage").astype(np.float32)
        k = (mw * al)[..., None]
        hal = cv2.GaussianBlur(mw, (0, 0), H / 30) * (1 - mw) * al
        rw = rw * (1.0 - 0.30 * e) + dd.mean((0, 1)) * s.halo * hal[..., None]
        return vif(np.clip(rw * (1 - k) + dd * k, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- refrain: the group photo of the day (from B), on ivory, cartouche of C
@functools.lru_cache(12)
def _tirage(n, hp, wmax):
    a = ph(n, 2400)
    k = min(hp / a.shape[0], wmax / a.shape[1])
    a = cv2.resize(a, (max(2, round(a.shape[1] * k)), max(2, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
    return paste.with_border(vif(a), max(4, int(hp * 0.020)), (248, 250, 250))


class Refrain:
    """freeze frame: the group photo full frame, a flash, and it becomes a WHOLE print laid slightly askew on the ivory paper; below it, the day in a cartouche"""

    forme = "refrain"

    def __init__(s, n, tr=None, fr=None, pas=0.6, clic=2, ancre=None, z=1.0, ang=-2.0):
        s.n, s.tr, s.fr, s.pas, s.clic, s.ancre, s.z, s.ang = n, tr, fr, pas, clic, ancre, z, ang

    def image(s, t, d, W, H, dessous=None):
        tb = t - 0.25
        tc = s.clic * s.pas
        u = min(1.0, t / max(d, 0.1))
        if tb < tc and tc > 0:
            return vif(cadk(s.n, W, H, s.z * (1.0 + 0.04 * max(0.0, tb) / tc), s.ancre, "Refrain"))
        e = sort((tb - tc) / 0.30, 3)
        a = _tirage(s.n, int(H * 0.74), int(W * 0.86))
        h, w = a.shape[:2]
        o = engine.zoomer(illuminated._page_vide(W, H, 2), 1.0 + 0.02 * u).copy()
        k = (1.20 - 0.20 * e) * (1 + 0.015 * u)
        M = cv2.getRotationMatrix2D((w / 2, h / 2), s.ang * e, k)
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H * 0.435 - h / 2
        paste.paste_print(o, a, M, (H * 0.006, H * 0.014), H * 0.014, 0.42)
        o = etq(o, s.tr, s.fr, tb - tc - 0.15, d - t - 0.25, "c", y=0.915, T=0.046)
        f = max(0.0, 1 - (tb - tc) / 0.20) if tc > 0 else 0.0
        return cv2.addWeighted(o, 1 - 0.85 * f, np.full_like(o, 255), 0.85 * f, 0) if f > 0 else o


# ---------------------------------------------------------------- the wall of niches, in 2D, on a real rock face
def _arche(w, h):
    m = np.zeros((h, w), np.uint8)
    cv2.rectangle(m, (0, w // 2), (w - 1, h - 1), 255, -1)
    cv2.ellipse(m, (w // 2, w // 2), (w // 2, w // 2), 0, 180, 360, 255, -1, cv2.LINE_AA)
    return m


def _dec(m, dx, dy):
    return cv2.warpAffine(m, np.float32([[1, 0, dx], [0, 1, dy]]), (m.shape[1], m.shape[0]))


class Mur:
    """wall of niches: the rock face is a real photo of rock (full frame); each niche is carved into it (shadow cast by the top-left edge, lit ridge at the bottom right, dark back),
    bordered with the red paint of the dovecotes, and receives a portrait cut to the shape of the niche. The niches light up one by one, in time with the music.
    niches = [(name, (cx, cy) anchor in the photo, zoom)]; the whole face is checked against the index."""

    forme = "mur"

    def __init__(s, paroi, niches, pas=0.6, tous=1, tr=None, fr=None, miroir=False, z=1.0, ancre=None, depart=1, rangs=1):
        s.paroi, s.niches, s.pas, s.tous, s.tr, s.fr, s.miroir, s.z, s.ancre, s.depart, s.rangs = (
            paroi,
            list(niches),
            pas,
            tous,
            tr,
            fr,
            miroir,
            z,
            ancre,
            depart,
            rangs,
        )
        s.ns = [x[0] for x in niches]

    def geom(s, W, H):
        n = len(s.niches)
        if s.rangs == 1:
            w = int(min(W * 0.186, W * 0.90 / n - W * 0.045)) // 2 * 2
            h = int(w * 1.40)
            e = (W - n * w) / (n + 1)
            return [(int(e + i * (w + e)), int(H * 0.445 - h / 2 + (H * 0.012 if i % 2 else -H * 0.012)), w, h) for i in range(n)]
        n1 = (n + 1) // 2
        w = int(W * (0.132 if n > 5 else 0.150)) // 2 * 2
        h = int(w * 1.40)
        G = []
        for r, nb in enumerate((n1, n - n1)):
            e = W * 0.075
            x0 = (W - nb * w - (nb - 1) * e) / 2
            for i in range(nb):
                G.append(
                    (
                        int(x0 + i * (w + e)),
                        int(H * ((0.222 if r == 0 else 0.640) if n > 5 else (0.212 if r == 0 else 0.655)) - h / 2 + (H * 0.008 if (i + r) % 2 else -H * 0.008)),
                        w,
                        h,
                    )
                )
        return G

    def _prep(s, W, H):
        def fab():
            mur = cadk(s.paroi, W, H, s.z, s.ancre, "Mur")
            if s.miroir:
                mur = mur[:, ::-1]
            mur = mur.astype(np.float32)
            g = mur.mean(2, keepdims=True)
            mur = np.clip((g + (mur - g) * 0.85) * np.array((0.93, 1.0, 1.05), np.float32), 0, 255)
            G = s.geom(W, H)
            rouge = np.array((46, 50, 150), np.float32)
            vide = mur.copy()
            pleins = []
            rng = np.random.default_rng(7)
            usure = cv2.resize(rng.random((H // 6, W // 6), dtype=np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
            for i, ((x0, y0, w, h), (n, anc, zz)) in enumerate(zip(G, s.niches)):
                m = np.zeros((H, W), np.uint8)
                m[y0 : y0 + h, x0 : x0 + w] = _arche(w, h)
                mf = cv2.GaussianBlur(m, (0, 0), 1.0).astype(np.float32) / 255
                d = max(3, int(w * 0.11))
                port = (
                    np.clip(mf - cv2.GaussianBlur(_dec(mf, d, d * 1.25), (0, 0), d * 0.55), 0, 1) * mf
                )  # shadow cast into the hollow by the top and left edges
                bord = cv2.GaussianBlur(mf, (0, 0), w * 0.09)
                occl = (1 - np.clip((bord - 0.5) * 2, 0, 1)) * mf  # the back gets darker near the edges
                ar_l = np.clip(_dec(mf, -3, -3) - mf, 0, 1)  # lit ridge, at the bottom right, on the stone
                ar_o = np.clip(_dec(mf, 3, 3) - mf, 0, 1)  # ridge in shadow, at the top left
                ar_l, ar_o = cv2.GaussianBlur(ar_l, (0, 0), 1.2), cv2.GaussianBlur(ar_o, (0, 0), 1.2)
                # red paint around the niche: two lines and dots, worn, through which the stone shows
                cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                c = cnt[0][:, 0, :].astype(np.float32)
                ctr = np.array([x0 + w / 2, y0 + h * 0.55], np.float32)
                pe = np.zeros((H, W), np.float32)
                ep = max(2, int(w * 0.013))
                for dec in (1.07, 1.16):
                    cv2.polylines(pe, [np.int32(ctr + (c - ctr) * dec)], True, 1.0, ep, cv2.LINE_AA)
                for k in range(0, len(c), max(8, int(w * 0.085))):
                    pt = ctr + (c[k] - ctr) * 1.115
                    cv2.circle(pe, (int(pt[0]), int(pt[1])), max(2, int(w * 0.011)), 1.0, -1, cv2.LINE_AA)
                pe = cv2.GaussianBlur(pe, (0, 0), 0.7) * np.clip(0.35 + usure * 1.1, 0, 1) * 0.80
                for im in (vide,):
                    im *= 1 - pe[..., None]
                    im += rouge * pe[..., None] * (0.55 + 0.45 * mur.mean(2, keepdims=True) / 200)
                    im *= 1 - 0.55 * ar_o[..., None]
                    im += (255 - im) * 0.28 * ar_l[..., None]
                fond = mur * 0.42 * np.array((0.90, 0.97, 1.04), np.float32)  # empty niche: the stone at the back, in shadow
                omb = (1 - 0.62 * port) * (1 - 0.38 * occl)
                vide = vide * (1 - mf[..., None]) + fond * omb[..., None] * mf[..., None]
                p = cadk(n, w, h, zz, anc, "Mur niche", L=3600).astype(np.float32)
                p = vif(np.clip(p, 0, 255).astype(np.uint8)).astype(np.float32) * np.array((0.95, 0.99, 1.02), np.float32) * 0.97
                pl = np.zeros((H, W, 3), np.float32)
                pl[y0 : y0 + h, x0 : x0 + w] = p
                pleins.append((pl * (1 - 0.50 * port)[..., None] * (1 - 0.16 * occl)[..., None], mf))
            return np.clip(vide, 0, 255), pleins

        return colour_plates.memo(("mur", s.paroi, tuple(s.ns), s.miroir, W, H), fab, 4)

    def image(s, t, d, W, H, dessous=None):
        vide, pleins = s._prep(W, H)
        tb = t - 0.25
        o = vide.copy()
        for i, (pl, mf) in enumerate(pleins):
            ti = tb - (s.depart + i * s.tous) * s.pas
            e = sort(ti / 0.30, 2)
            if e <= 0:
                continue
            fl = max(0.0, 1 - ti / 0.22) * 0.35
            k = (mf * e)[..., None]
            o = o * (1 - k) + (pl + (255 - pl) * fl) * k
        o = engine.zoomer(np.clip(o, 0, 255).astype(np.uint8), 1.0 + 0.025 * min(1.0, t / max(d, 0.1)))
        return etq(o, s.tr, s.fr, tb - 0.1, d - t - 0.25, "c", y=0.905 if s.rangs == 1 else 0.935, T=0.050 if s.rangs == 1 else 0.040)


# ---------------------------------------------------------------- the ring of heads
class Ronde:
    """the photo of the circle of heads slowly turns at the bottom of a cave shaft: a ROUND, SHARP iris carved in the real rock (same rock face as the niches, same cast shadow),
    which picks up the match cut of the Derinkuyu shaft. All the heads are inside the circle (radius checked against the index). c = center of the ring, r = radius (fraction of the height of the photo)"""

    forme = "ronde"

    def __init__(s, n, c=(0.5, 0.5), r=0.5, tours=0.30, pas=None, depart=-0.12, paroi="NA_IMG2376"):
        s.n, s.c, s.r, s.tours, s.depart, s.paroi = n, c, r, tours, depart, paroi

    def image(s, t, d, W, H, dessous=None):
        def fab():
            a = ph(s.n, LL(W, H))
            h, w = a.shape[:2]
            R = H * 0.485
            for x0, y0, x1, y1 in boites(s.n):
                for px, py in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
                    if math.hypot(px * w - s.c[0] * w, py * h - s.c[1] * h) > s.r * h:
                        ALERTES.add(f"visage hors de la ronde {s.n} {[round(v, 2) for v in (x0, y0, x1, y1)]}")
            mur = cadk(s.paroi, W, H, 1.3, (0.6, 0.3), "Ronde").astype(np.float32)
            g = mur.mean(2, keepdims=True)
            mur = (g + (mur - g) * 0.8) * 0.62 * np.array((0.90, 0.98, 1.05), np.float32)
            m = np.zeros((H, W), np.uint8)
            cv2.circle(m, (W // 2, H // 2), int(R), 255, -1, cv2.LINE_AA)
            mf = cv2.GaussianBlur(m, (0, 0), 0.8).astype(np.float32) / 255
            dd = H * 0.035
            port = np.clip(mf - cv2.GaussianBlur(_dec(mf, dd, dd * 1.2), (0, 0), dd * 0.6), 0, 1) * mf
            ar_l = cv2.GaussianBlur(np.clip(_dec(mf, -3, -3) - mf, 0, 1), (0, 0), 1.2)[..., None]
            ar_o = cv2.GaussianBlur(np.clip(_dec(mf, 3, 3) - mf, 0, 1), (0, 0), 1.2)[..., None]
            y, x = np.mgrid[0:H, 0:W].astype(np.float32)
            mur *= np.clip(1.25 - np.hypot(x - W / 2, y - H / 2) / (H * 1.1), 0.45, 1.0)[..., None]
            mur = mur * (1 - 0.5 * ar_o) + (255 - mur) * 0.22 * ar_l
            return a, R / (s.r * h), mur, mf[..., None], (1 - 0.55 * port)[..., None]

        a, S, mur, mf, omb = colour_plates.memo(("ronde", s.n, W, H), fab, 3)
        h, w = a.shape[:2]
        u = min(1.0, t / max(d, 0.1))
        ang = 360 * (s.depart + s.tours * (0.3 * u + 0.7 * engine._va(u)))
        ctr = (s.c[0] * w, s.c[1] * h)
        M = cv2.getRotationMatrix2D(ctr, ang, S)
        M[0, 2] += W / 2 - ctr[0]
        M[1, 2] += H / 2 - ctr[1]
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        return vif(np.clip(o * omb * mf + mur * (1 - mf), 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- transitions
def claque(A, B, e):
    """hard cut on the beat (from B): the new image arrives slightly too close and settles"""
    return A if e < 0.35 else engine.zoomer(B, 1 + 0.07 * (1 - sort((e - 0.35) / 0.65, 3)))


engine.EXTRA.update(claque=claque)


# ---------------------------------------------------------------- automated checks
def formes(L):
    """runs of more than three shots of the same form"""
    R, run = [], []
    for p in L:
        f = getattr(p.vue, "forme", engine.class_key(p.vue))
        if f == "plein" and getattr(p.vue, "pan", None):
            f = "pano"
        if run and run[-1][0] == f:
            run.append((f, p))
        else:
            run = [(f, p)]
        if len(run) == 4:
            R.append(f"plus de trois plans « {f} » à la suite à {run[0][1].t0:.0f} s")
    return R


def noms(v):
    return ([v.n] if isinstance(getattr(v, "n", None), str) else []) + list(getattr(v, "ns", [])) + ([v.nr] if hasattr(v, "nr") else [])


def etiquettes(L, W=1280, H=720, marge=40):
    """cartouches less than 40 px from a face of the index, or shown for less than 3 s"""
    R, vus = [], set()
    for p in L:
        e = getattr(p, "etq", None)
        if not e:
            continue
        tu, fr, cote, haut, T, y, plans = e
        if id(plans) not in vus:
            vus.add(id(plans))
            dur = plans[-1].t1 - plans[0].t0
            if dur < 3.0:
                R.append(f"cartouche « {tu} » trop bref : {dur:.1f} s à {plans[0].t0:.0f} s")
        if not isinstance(p.vue, Vue):
            continue
        x0, y0, x1, y1 = rect_etq(tu, fr, W, H, cote, haut, T, y)
        for f in p.vue.fenetres(W, H):
            for a0, b0, a1, b1 in boites(p.vue.n):
                X0, Y0, X1, Y1 = [
                    (a0 - f[0]) / (f[2] - f[0]) * W,
                    (b0 - f[1]) / (f[3] - f[1]) * H,
                    (a1 - f[0]) / (f[2] - f[0]) * W,
                    (b1 - f[1]) / (f[3] - f[1]) * H,
                ]
                if X1 > x0 - marge and X0 < x1 + marge and Y1 > y0 - marge and Y0 < y1 + marge:
                    R.append(f"cartouche « {tu} » à moins de {marge} px d'un visage : {p.vue.n} à {p.t0:.0f} s")
    return sorted(set(R))


class Lueur(Lampe):
    """dark photo discovered by lamplight (roc.Lampe from A)"""

    forme = "lampe"


class Rafale:
    """reprise of the photos of the evening, faster and faster, in hard cuts on the beats (idea from pote.Boucle): plans = [(name, beats, anchor)]; each photo arrives slightly too close and settles"""

    forme = "rafale"

    def __init__(s, plans, pas=0.6):
        s.plans, s.pas = list(plans), pas
        s.ns = [p[0] for p in plans]

    def image(s, t, d, W, H, dessous=None):
        tb = max(0.0, t - 0.25)
        x = 0.0
        for n, T, anc in s.plans:
            if tb < x + T * s.pas:
                break
            x += T * s.pas
        else:
            x -= T * s.pas
        a = colour_plates.memo(("rafale", n, anc, W, H), lambda: vif(cadk(n, W, H, 1.0, anc, "Rafale")), 8)
        return engine.zoomer(a, 1 + 0.04 * (1 - sort((tb - x) / 0.15, 2)))


class Parts(colour_plates.Divise):
    """pote.Divise with panels of unequal widths: poids = shares of the width (so as to slice neither a hand nor an elbow)"""

    forme = "Divise"

    def __init__(s, ns, poids, **k):
        colour_plates.Divise.__init__(s, ns, **k)
        s.poids = poids

    def image(s, t, d, W, H, dessous=None):
        R = s._prep(W, H)
        tb = max(0.0, t - 0.25)
        n = len(R)
        g = max(2, int(H * 0.009))
        e = [s.poids[0]] + [s.poids[j] * sort((tb - j * s.pas * s.tous) / 0.24, 3) for j in range(1, n)]
        tot = sum(e)
        o = np.full((H, W, 3), colour_plates.BLANC, np.uint8)
        x = 0.0
        for j, (b, cx) in enumerate(R):
            w = W * e[j] / tot
            x0, x1 = int(round(x)), int(round(x + w))
            x += w
            if j:
                x0 += g
            pw = x1 - x0
            if pw < 2:
                continue
            bx = int(min(max(0, cx * b.shape[1] - pw / 2), b.shape[1] - pw))
            o[:, x0:x1] = b[:, bx : bx + pw]
        return o


class Fin(Vue):
    """last image: it fades to black during the last `noir` seconds of the shot (at the same time as the music)"""

    def __init__(s, n, noir=5.0, **k):
        Vue.__init__(s, n, **k)
        s.noir = noir

    def image(s, t, d, W, H, dessous=None):
        o = Vue.image(s, t, d, W, H)
        k = lisse((d - 0.5 - t + 0.25) / s.noir)
        return o if k >= 1 else cv2.convertScaleAbs(o, alpha=k)


class Noir:
    """black screen (half a second of true silence at the end)"""

    forme = "noir"

    def image(s, t, d, W, H, dessous=None):
        return np.zeros((H, W, 3), np.uint8)


def arc(A, B, e):
    """the Ottoman-arch vignette of the title cards opens to full frame: the new image is inside the arch, with its gold rule, which grows until it fills the screen"""
    H, W = A.shape[:2]
    k = lisse(e) ** 1.6
    h = int(H * (0.30 + 3.3 * k))
    w = int(h * 0.60)
    m, c = illuminated._arc(w, h)
    cx, cy = W * (0.5), H * (0.52 + 0.9 * k)
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    M = np.zeros((H, W), np.uint8)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xb > xa and yb > ya:
        M[ya:yb, xa:xb] = m[ya - y0 : yb - y0, xa - x0 : xb - x0]
    f = (M.astype(np.float32) / 255 * min(1.0, e * 6))[..., None]
    o = (A * (1 - f) + B * f).astype(np.uint8)
    if e < 0.97:
        lig = np.zeros((H, W), np.float32)
        cv2.polylines(lig, [np.int32(c + (x0, y0))], False, 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        cv2.line(lig, (x0, y0 + h), (x0 + w, y0 + h), 1.0, max(3, int(H * 0.008)), cv2.LINE_AA)
        o = illuminated.dorer(o, lig * min(1.0, e * 6), 3)
    return o


engine.EXTRA.update(arc=arc)


class Portrait:
    """upright portrait shown WHOLE, full screen: the photo takes the full height, its sides are extended by its own background (the rock face) mirrored, heavily blurred and slightly darkened;
    nothing is cut. Very slow zoom; fades to black during the last `noir` seconds (last shot of the film). x = position of the center of the photo (fraction of the width)"""

    forme = "portrait"

    def __init__(s, n, noir=0.0, x=0.5, z=(1.0, 1.05)):
        s.n, s.noir, s.x, s.z = n, noir, x, z

    def image(s, t, d, W, H, dessous=None):
        def fab():
            a = ph(s.n, int(H * 2.0))
            k = H * 1.06 / a.shape[0]
            a = cv2.resize(a, (round(a.shape[1] * k), round(H * 1.06)), interpolation=cv2.INTER_AREA)
            h, w = a.shape[:2]
            Wc = int(W * 1.06)
            x0 = int(Wc * s.x - w / 2)
            b = max(x0, Wc - x0 - w) + 4
            g = cv2.copyMakeBorder(a, 0, 0, b, b, cv2.BORDER_REPLICATE)
            doux = cv2.GaussianBlur(a, (0, 0), H * 0.05)
            cote = np.hstack([np.repeat(doux[:, 4:5], b, 1), doux, np.repeat(doux[:, -5:-4], b, 1)])
            fl = cv2.GaussianBlur(cote, (0, 0), H * 0.05, sigmaY=H * 0.30).astype(np.float32) * 0.62
            al = np.zeros(g.shape[:2], np.float32)
            m = int(w * 0.06)
            al[:, b + m : b + w - m] = 1.0
            al = cv2.GaussianBlur(al, (0, 0), m * 0.6)[..., None]
            o = g * al + fl * (1 - al)
            return vif(np.clip(o[:, b - x0 : b - x0 + Wc], 0, 255).astype(np.uint8))

        a = colour_plates.memo(("portrait", s.n, s.x, W, H), fab, 2)
        u = min(1.0, t / max(d, 0.1))
        z = (s.z[0] + (s.z[1] - s.z[0]) * u) / 1.06
        h, w = a.shape[:2]
        M = np.float32([[z * 1.06, 0, W / 2 - z * 1.06 * w / 2], [0, z * 1.06, H / 2 - z * 1.06 * h / 2]])
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        if s.noir:
            k = lisse((d - 0.5 - t + 0.25) / s.noir)
            o = o if k >= 1 else cv2.convertScaleAbs(o, alpha=k)
        return o


class Trajet:
    """FIXED map with a continuous route: always the same overall view, nothing zooms or glides. The journey advances as a dotted line behind a big red dot; each day starts again from the previous day's arrival;
    past stages stay, pale; the drawings and names of the day appear when the dot passes them. Name of the day always at the top left. etape = 1 to 6, or "tout": the whole journey retraced in one stroke (final map).
    Why: the moving map (Carte) was hard to follow; hence a fixed view, a dotted line that advances and a real route."""

    forme = "carte"
    TITRE = (0.208, 0.137)
    LIENS = {
        2: [(0.835, 0.85), (0.70, 0.905)],
        3: [(0.52, 0.49), (0.83, 0.535), (1.02, 0.62)],
        4: [(1.05, 0.50), (1.24, 0.66)],
        6: [(1.50, 0.33)],
    }  # where the dot passes between the previous day's arrival and the day's start

    def __init__(s, etape, titre=None, quand=(0.12, 0.60), pale=0.42):
        s.etape, s.titre, s.quand, s.pale = etape, titre, quand, pale

    @staticmethod
    def _chemin(k, H):
        """-> (link with the previous day or None, route of the day), points in pixels"""
        xy = lambda p: illuminated.LIEUX[p][0] if isinstance(p, str) else p
        jour = [xy(p) for p in illuminated.TRAJET[k - 1]]
        lien = None
        if k > 1:
            v = xy(illuminated.TRAJET[k - 2][-1])
            if v != jour[0]:
                lien = [v] + Trajet.LIENS.get(k, []) + [jour[0]]
        f = lambda P: [(x * H, y * H) for x, y in P] if P else None
        return f(lien), f(jour)

    def _prep(s, W, H):
        def fab():
            A, Cc, E, _ = _carte(min(2 * H, 4320), 1.25)
            red = lambda m: cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
            a, c = red(A), red(Cc)
            flou = lambda m: red(m.astype(np.float32))[..., None]
            RT = np.array(illuminated.C("#a83a2a"), np.float32)

            def tirets(P, ep=0.0036, pas=0.012):
                m = np.zeros((H * 2, W * 2, 3), np.uint8)
                illuminated.route(m, [(x * 2, y * 2) for x, y in P], (255, 255, 255), H * 2 * ep, H * 2 * pas)
                return red(m[..., 0])[..., None] / 255

            tout = s.etape == "tout"
            K = range(1, len(illuminated.TRAJET) + 1) if tout else [s.etape]
            yy, xx = np.mgrid[0 : E.shape[0], 0 : E.shape[1]].astype(np.float32) / E.shape[0]
            deja = (
                (E == 2) & (xx < 0.245) & (yy > 0.40) & (yy < 0.625) if s.etape == 3 else np.zeros(E.shape, bool)
            )  # Selime, drawn the day before, is the stage of the day: it stays vivid
            passe = flou((E > 0) if tout else ((E > 0) & (E < s.etape) & ~deja))
            base = a * (1 - passe * s.pale) + c * passe * s.pale
            base = base * (1 - flou(deja)) + c * flou(deja)
            for k in range(2, 1 if tout else s.etape):
                l, _ = s._chemin(k, H)
                if l:
                    m = tirets(l) * s.pale
                    base = base * (1 - m) + RT * m
            # the path of the dot: pieces put end to end, at steady speed
            mor = []
            for k in K:
                l, j = s._chemin(k, H)
                mor += [(k, True, l)] if l else []
                mor.append((k, False, j))
            cour = [np.array(illuminated.lisser(P, 24, False), np.float32) for _, _, P in mor]
            lon = [float(np.hypot(*np.diff(q, axis=0).T).sum()) for q in cour]
            Lt = np.r_[0, np.cumsum(lon)] / sum(lon)
            L = np.vstack(cour)
            q = np.r_[0, np.cumsum(np.hypot(*np.diff(L, axis=0).T))]
            n = 420
            R = np.c_[np.interp(np.linspace(0, q[-1], n), q, L[:, 0]), np.interp(np.linspace(0, q[-1], n), q, L[:, 1])]
            y, x = np.mgrid[0 : H // 4, 0 : W // 4].astype(np.float32) * 4

            def instant(u0, u1):
                qd, best = np.zeros(x.shape, np.float32), np.full(x.shape, 1e9, np.float32)
                for i in range(int(u0 * (n - 1)), int(u1 * (n - 1)) + 1, 2):
                    dd = (x - R[i, 0]) ** 2 + (y - R[i, 1]) ** 2
                    m = dd < best
                    best[m], qd[m] = dd[m], i / (n - 1)
                return cv2.resize(qd, (W, H), interpolation=cv2.INTER_LINEAR)

            cible, quand = base.copy(), np.full((H, W), 9.0, np.float32)
            for (k, lien, P), u0, u1 in zip(mor, Lt[:-1], Lt[1:]):
                t_ = instant(u0, u1)
                m = tirets(P) if lien else flou(E == k)
                if lien:
                    cible = cible * (1 - m) + RT * m
                else:
                    cible = cible * (1 - m) + c * m
                    g = flou(E > k) * tirets(P) if not tout else 0.0 * m  # where a future stage covers the route, it would be cut
                    cible = cible * (1 - g) + RT * g
                    m = np.maximum(m, g)
                z = m[..., 0] > 0.01
                quand[z] = np.minimum(quand[z], t_[z])
            return base, cible, quand, R

        return colour_plates.memo(("trajet", s.etape, W, H), fab, 8)

    def image(s, t, d, W, H, dessous=None):
        base, cible, quand, R = s._prep(W, H)
        u = min(1.0, t / max(d, 0.1))
        f = min(1.0, max(0.0, (u - s.quand[0]) / s.quand[1]))
        al = np.clip((f * 1.04 - quand) / 0.03, 0, 1)[..., None]
        o = np.clip(base * (1 - al) + cible * al, 0, 255).astype(np.uint8)
        k = min(1.0, max(0.0, (u - 0.05) / 0.06)) * (1 - min(1.0, max(0.0, (u - sum(s.quand) - 0.04) / 0.06)))
        if k > 0.05:
            px, py = R[int(round(f * (len(R) - 1)))]
            r = H * 0.015 * k
            q = (int(px * 16), int(py * 16))
            cv2.circle(o, q, int(r * 1.45 * 16), (255, 255, 255), -1, cv2.LINE_AA, 4)
            cv2.circle(o, q, int(r * 16), (42, 58, 200), -1, cv2.LINE_AA, 4)
        if not s.titre:
            return o
        tu, fr, date = s.titre
        img, m = illuminated._plaque(tu, fr, H, 0.051)
        x, y = s.TITRE
        o = poser(o, img, m, int(x * W - img.shape[1] / 2), int(y * H - img.shape[0] / 2), 1.0, ombre=0.45)
        i2, m2 = illuminated._plaque(None, date, H, 0.044)
        return poser(o, i2, m2, int(x * W - i2.shape[1] / 2), int(y * H + img.shape[0] / 2 - H * 0.012), 1.0, ombre=0.35)
