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
from atelier.grading import enhance_cache
from atelier.framing import face_guard, window
from atelier.compose import paste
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
_M = {}


def memo(cle, fab, taille=10):
    if cle in _M:
        _M[cle] = _M.pop(cle)
        return _M[cle]
    v = fab()
    _M[cle] = v
    while len(_M) > taille:
        _M.pop(next(iter(_M)))
    return v


# ---------- checked framing
fen = window.visible_window


def garde(n, f, ou=""):
    """records an alert if a face of the index (with its hair) is cut by the window f"""
    for b, _ in face_guard.cut_faces(n, f, GARDE):
        ALERTES.add(f"visage coupé {n} {ou} visage {[round(v, 2) for v in b[:4]]} fenêtre {[round(v, 2) for v in f]}")


def cadp(n, W, H, z=1.0, ancre=None, L=1920, ou=""):
    """photo n framed in W x H (like tuf.cad) from the photo read at size L, with the face check"""
    a = photo(n, L)
    h, w = a.shape[:2]
    cx, cy, zm = cadre(n, w / h)
    if ancre:
        cx, cy = ancre
    garde(n, fen(w, h, W, H, cx, cy, z), ou)
    return vue(teinter(a, n) if n.startswith("V_") else a, W, H, cx, cy, z)


LL = window.read_size


# ---------- lettering: colored plates, white capitals
@functools.lru_cache(400)
def _glyphes(texte, nom, T):
    f = police(nom, T)
    asc, desc = f.getmetrics()
    l, _, r, _ = f.getbbox(texte)
    im = Image.new("L", (r - l + 6, asc + desc + 6), 0)
    ImageDraw.Draw(im).text((3 - l, 3), texte, font=f, fill=255)
    return np.asarray(im)


@functools.lru_cache(400)
def _lignes(nom, T, bas):
    g = _glyphes("İHÇ" + ("pg" if bas else ""), nom, T)
    ys = np.where(g.max(1) > 40)[0]
    return int(ys.min()), int(ys.max()) + 1


def taille_plaque(texte, T, nom, H):
    g = _glyphes(texte, nom, round(T * H))
    y0, y1 = _lignes(nom, round(T * H), texte != texte.upper())
    return g.shape[1] + 2 * int(T * H * 0.30), (y1 - y0) + 2 * int(T * H * 0.17)


def plaque(o, texte, x, y, T, nom="gros", fond=ROUGE, coul=BLANC, e=1.0, a=1.0, centre=False, opa=0.94):
    """a colored plate with the text inside; (x, y) = top-left corner in fractions (or top center if `centre` is set); e = opening from left to right; a = opacity. -> (width, height) in pixels"""
    H, W = o.shape[:2]
    Tp = round(T * H)
    g = _glyphes(texte, nom, Tp)
    y0, y1 = _lignes(nom, Tp, texte != texte.upper())
    px, py = int(Tp * 0.30), int(Tp * 0.17)
    w, h = g.shape[1] + 2 * px, (y1 - y0) + 2 * py
    X = int(x * W - (w / 2 if centre else 0))
    Y = int(y * H)
    if e <= 0 or a <= 0:
        return w, h
    wv = max(1, int(w * min(1.0, e)))
    xa, xb, ya, yb = max(0, X), min(W, X + wv), max(0, Y), min(H, Y + h)
    if xb <= xa or yb <= ya:
        return w, h
    r = o[ya:yb, xa:xb].astype(np.float32)
    r = r * (1 - opa * a) + np.array(fond, np.float32) * (opa * a)
    gy0 = y0 - py
    gx0 = -px  # origin of the plate in the image of the letters
    k = np.zeros((yb - ya, xb - xa), np.float32)
    sy0, sx0 = ya - Y + gy0, xa - X + gx0
    yy0, yy1 = max(0, sy0), min(g.shape[0], sy0 + (yb - ya))
    xx0, xx1 = max(0, sx0), min(g.shape[1], sx0 + (xb - xa))
    if yy1 > yy0 and xx1 > xx0:
        k[yy0 - sy0 : yy1 - sy0, xx0 - sx0 : xx1 - sx0] = g[yy0:yy1, xx0:xx1].astype(np.float32) / 255 * a
    r = r * (1 - k[..., None]) + np.array(coul, np.float32) * k[..., None]
    o[ya:yb, xa:xb] = np.clip(r + 0.5, 0, 255).astype(np.uint8)
    return w, h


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


class Titre:
    """day card: the photo, the day in small letters (turquoise), the place name very large (red), its translation (turquoise), a kilim frieze"""

    def __init__(s, mot, fr, n, jour=None, ancre=None, z=(1.0, 1.07), y=0.36, T=0.17, pas=0.6):
        s.mot, s.fr, s.n, s.jour, s.ancre, s.z, s.y, s.T, s.pas = mot, fr, n, jour, ancre, z, y, T, pas

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        tb = t - 0.25
        re = d - t - 0.25
        a = min(1.0, max(0.0, re / 0.3))
        o = vif(cadp(s.n, W, H, s.z[0] + (s.z[1] - s.z[0]) * u, s.ancre, LL(W, H), "Titre"))
        T = s.T
        while taille_plaque(maj(s.mot), T, "gros", H)[0] > W * 0.86:
            T *= 0.95
        y = s.y
        if s.jour:
            w, h = plaque(o, s.jour, 0.5, y - 0.085, 0.050, "demi", TURQ, BLANC, sort((tb - 0.05) / 0.3, 3), a, True)
        e = sort(tb / 0.22, 3)
        if e > 0:  # the big word snaps in: it arrives slightly too large and settles
            w, h = taille_plaque(maj(s.mot), T, "gros", H)
            cal = np.zeros((h + 8, w + 8, 3), np.uint8)
            m = np.zeros((h + 8, w + 8, 3), np.uint8)
            plaque(cal, maj(s.mot), 4 / (w + 8), 4 / (h + 8), T * H / (h + 8), "gros", ROUGE, BLANC, 1.0, 1.0, False, 1.0)
            cv2.rectangle(m, (4, 4), (4 + w - 1, 4 + h - 1), (255, 255, 255), -1)
            k = 1 + 0.5 * (1 - e)
            M = np.float32([[k, 0, W / 2 - k * (w + 8) / 2], [0, k, y * H + h / 2 - k * (h + 8) / 2]])
            cw = cv2.warpAffine(cal, M, (W, H), flags=cv2.INTER_LINEAR)
            mw = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255 * (0.96 * a * min(1.0, e * 1.5))
            o = (o * (1 - mw) + cw * mw).astype(np.uint8)
            y2 = y + h / H + 0.012
            if s.fr:
                w2, h2 = plaque(o, s.fr, 0.5, y2, T * 0.40 if T < 0.12 else 0.066, "demi", TURQ, BLANC, sort((tb - s.pas) / 0.3, 3), a, True)
                y2 += h2 / H + 0.014
            ek = sort((tb - s.pas * 1.5) / 0.5, 3)
            if ek > 0:
                hk = int(H * 0.030)
                wk = int(W * 0.30 * ek) // 2 * 2
                if wk > hk:
                    kb = kilim(int(W * 0.30), hk)[:, :wk]
                    x0 = W // 2 - wk // 2
                    y0 = int(y2 * H)
                    o[y0 : y0 + hk, x0 : x0 + wk] = (o[y0 : y0 + hk, x0 : x0 + wk] * (1 - a) + kb * a).astype(np.uint8)
        return o


class Bandes:
    """the group arrives in vertical strips: the screen is first striped red / cream / turquoise, each strip lifts to reveal a friend, from left to right, in time with the music. coupes = x positions (fractions of the screen) between two people"""

    def __init__(s, n, coupes, pas=0.6, tous=0.5, tr=None, fr=None, ancre=None, z=1.0, depart=1.0):
        s.n, s.coupes, s.pas, s.tous, s.tr, s.fr, s.ancre, s.z, s.depart = n, list(coupes), pas, tous, tr, fr, ancre, z, depart

    def image(s, t, d, W, H, dessous=None):
        im = memo(("bandes", s.n, W, H), lambda: vif(cadp(s.n, W, H, s.z, s.ancre, LL(W, H), "Bandes")))
        tb = t - 0.25
        X = [0] + [int(c * W) for c in s.coupes] + [W]
        o = im.copy()
        C = (ROUGE, CREME, TURQ)
        g = max(1, int(H * 0.004))
        fin = s.depart * s.pas + (len(X) - 1) * s.pas * s.tous
        for i in range(len(X) - 1):
            e = sort((tb - s.depart * s.pas - i * s.pas * s.tous) / 0.26, 3)
            if e >= 1:
                continue
            hh = int(H * (1 - e))
            x0, x1 = X[i], X[i + 1]
            if hh > 0:
                if i % 2:
                    o[H - hh :, x0:x1] = C[i % 3]
                else:
                    o[:hh, x0:x1] = C[i % 3]
                if i < len(X) - 2:
                    o[:, max(0, x1 - g) : x1] = BLANC
        if tb > fin:
            o = engine.zoomer(o, 1 + 0.035 * min(1.0, (tb - fin) / max(0.5, d - fin)))
        return etiq(o, s.tr, s.fr, tb - fin - 0.1, d - t - 0.25, x=0.5, y=0.74, T=0.085, centre=True)


class Divise:
    """the screen splits on the beats: the first photo is full frame, the second enters from the right and squeezes it, then the third. Never an empty screen. ancres = {name: (cx, cy)}"""

    def __init__(s, ns, pas=0.6, tous=2, ancres=None, zs=None, tr=None, fr=None):
        s.ns, s.pas, s.tous, s.ancres, s.zs, s.tr, s.fr = list(ns), pas, tous, ancres or {}, zs or {}, tr, fr

    def _prep(s, W, H):
        def fab():
            R = []
            for j, n in enumerate(s.ns):
                a = photo(n, LL(W, H))
                h, w = a.shape[:2]
                cx, cy, zm = cadre(n, w / h)
                if n in s.ancres:
                    cx, cy = s.ancres[n]
                wm = W / max(1, j) if j else W  # maximum width of this panel
                S = max(wm / w, H / h) * s.zs.get(n, 1.0)
                b = cv2.resize(a, (max(int(wm), round(w * S)), max(H, round(h * S))), interpolation=cv2.INTER_AREA if S < 1 else cv2.INTER_LINEAR)
                y0 = int(min(max(0, cy * b.shape[0] - H / 2), b.shape[0] - H))
                b = vif(b[y0 : y0 + H])
                wf = W / len(s.ns)
                bx = min(max(0, cx * b.shape[1] - wf / 2), b.shape[1] - wf)
                garde(n, (bx / b.shape[1], y0 / (h * S), (bx + wf) / b.shape[1], (y0 + H) / (h * S)), "Divise")
                R.append((b, cx))
            return R

        return memo(("divise", tuple(s.ns), W, H), fab)

    def image(s, t, d, W, H, dessous=None):
        R = s._prep(W, H)
        tb = max(0.0, t - 0.25)
        n = len(R)
        g = max(2, int(H * 0.009))
        e = [1.0] + [sort((tb - j * s.pas * s.tous) / 0.24, 3) for j in range(1, n)]
        tot = sum(e)
        o = np.full((H, W, 3), BLANC, np.uint8)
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
        return etiq(o, s.tr, s.fr, t - 0.35, d - t - 0.25)


class Refrain:
    """freeze frame: the group photo full frame, a flash, and it becomes a whole print laid askew on its own backdrop. It is the refrain of the film (one per day)."""

    def __init__(s, n, tr=None, fr=None, pas=0.6, clic=2, ancre=None, z=1.0, ang=-2.5):
        s.n, s.tr, s.fr, s.pas, s.clic, s.ancre, s.z, s.ang = n, tr, fr, pas, clic, ancre, z, ang

    def image(s, t, d, W, H, dessous=None):
        tb = t - 0.25
        tc = s.clic * s.pas
        u = min(1.0, t / max(d, 0.1))
        if tb < tc:
            o = vif(cadp(s.n, W, H, s.z * (1.0 + 0.05 * max(0.0, tb) / tc), s.ancre, LL(W, H), "Refrain"))
        else:
            e = sort((tb - tc) / 0.30, 3)
            a = _tirage(s.n, int(H * 0.76))
            h, w = a.shape[:2]
            if w > W * 0.90:
                a = cv2.resize(a, (int(W * 0.90), int(h * W * 0.90 / w)), interpolation=cv2.INTER_AREA)
                h, w = a.shape[:2]
            o = engine.zoomer(_fond(s.n, W, H, 0.50, 7), 1.02 + 0.04 * u)
            k = (1.22 - 0.22 * e) * (1 + 0.02 * u)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), s.ang * e, k)
            M[0, 2] += W / 2 - w / 2
            M[1, 2] += H * 0.445 - h / 2
            paste.paste_print(o, a, M, (H * 0.008, H * 0.016), H * 0.014, 0.55)
            f = max(0.0, 1 - (tb - tc) / 0.22)
            if f > 0:
                o = cv2.addWeighted(o, 1 - 0.9 * f, np.full_like(o, 255), 0.9 * f, 0)
        return etiq(o, s.tr, s.fr, tb - tc - 0.25, d - t - 0.25, x=0.5, y=0.842, T=0.060, centre=True)


class Marche:
    """the line of walkers crosses the screen: one photo per beat, each pushes the previous one to the left (motion blur), and drifts gently in the walking direction"""

    def __init__(s, ns, pas=0.6, tous=1, tr=None, fr=None, ancres=None, sens=1):
        s.ns, s.pas, s.tous, s.tr, s.fr, s.ancres, s.sens = list(ns), pas, tous, tr, fr, ancres or {}, sens

    def _im(s, i, W, H):
        n = s.ns[i]
        return memo(("marche", n, W, H), lambda: vif(cadp(n, int(W * 1.06), H, 1.0, s.ancres.get(n), LL(W, H), "Marche")), 14)

    def image(s, t, d, W, H, dessous=None):
        tb = max(0.0, t - 0.25)
        P_ = s.pas * s.tous
        i = min(len(s.ns) - 1, int(tb / P_))
        v = (tb - i * P_) / P_
        mg = int(W * 0.06)

        def cadre_(j, vv):
            a = s._im(j, W, H)
            dx = int(mg * min(1.0, max(0.0, vv)) * 0.9)
            dx = dx if s.sens > 0 else mg - dx
            return a[:, dx : dx + W]

        o = cadre_(i, v)
        e = sort((tb - i * P_) / 0.20, 2) if i > 0 and i * P_ <= tb else 1.0
        if e < 1:
            A = cadre_(i - 1, 1.0)
            k = int(W * e)
            fl = (1 - abs(2 * e - 1)) * W * 0.05
            A, B = engine.flou_dir(A, fl), engine.flou_dir(o, fl)
            o = np.empty_like(A)
            if s.sens > 0:
                o[:, : W - k], o[:, W - k :] = A[:, k:], B[:, :k]
            else:
                o[:, k:], o[:, :k] = A[:, : W - k], B[:, W - k :]
        return etiq(o.copy(), s.tr, s.fr, t - 0.35, d - t - 0.25)


class Maton:
    """photo-booth strip: four upright frames in a white strip laid askew; each frame is revealed on a beat, in a flash"""

    def __init__(s, ns, pas=0.6, tous=1, fond=None, ancres=None, zs=None, tr=None, fr=None, ang=-3.0):
        s.ns, s.pas, s.tous, s.fond, s.ancres, s.zs, s.tr, s.fr, s.ang = list(ns), pas, tous, fond or ns[0], ancres or {}, zs or {}, tr, fr, ang

    def _prep(s, W, H):
        def fab():
            n = len(s.ns)
            fh = int(H * 0.60)
            fw = int(min(fh * 0.78, W * 0.86 / n))
            b = max(4, int(H * 0.020))
            return [vif(cadp(x, fw, fh, s.zs.get(x, 1.0), s.ancres.get(x), LL(W, H), "Maton")) for x in s.ns], fw, fh, b

        return memo(("maton", tuple(s.ns), W, H), fab)

    def image(s, t, d, W, H, dessous=None):
        F, fw, fh, b = s._prep(W, H)
        tb = t - 0.25
        n = len(F)
        u = min(1.0, t / max(d, 0.1))
        bw, bh = n * fw + (n + 1) * b, fh + 2 * b + int(H * 0.03)
        bande = np.full((bh, bw, 3), BLANC, np.uint8)
        for i, a in enumerate(F):
            ti = tb - i * s.pas * s.tous
            x0 = b + i * (fw + b)
            if ti < 0:
                bande[b : b + fh, x0 : x0 + fw] = (226, 230, 232)
            else:
                f = max(0.0, 1 - ti / 0.25)
                bande[b : b + fh, x0 : x0 + fw] = cv2.addWeighted(a, 1 - f, np.full_like(a, 255), f, 0) if f > 0 else a
        o = engine.zoomer(_fond(s.fond, W, H, 0.50, 7), 1.02 + 0.05 * u)
        e = sort(t / 0.35, 3)
        M = cv2.getRotationMatrix2D((bw / 2, bh / 2), s.ang, 1 + 0.02 * u)
        M[0, 2] += W / 2 - bw / 2
        M[1, 2] += H * 0.43 - bh / 2 + (1 - e) * H
        paste.paste_print(o, bande, M, (H * 0.008, H * 0.016), H * 0.014, 0.55)
        return etiq(o, s.tr, s.fr, tb - n * s.pas * s.tous + 0.2, d - t - 0.25, x=0.5, y=0.815, T=0.062, centre=True)


# ---------- the evening
class Tourne:
    """the circle of heads turns like the potter's wheel: the photo is in an Avanos plate (turquoise rim, white beads, red line) that makes a sixth of a turn per beat. c = center (fractions of the photo), r = radius (fraction of the height)"""

    def __init__(s, n, c=(0.5, 0.5), r=0.48, pas=0.6, tous=1, cran=60.0, tr=None, fr=None, sens=1, taille=0.43):
        s.n, s.c, s.r, s.pas, s.tous, s.cran, s.tr, s.fr, s.sens, s.taille = n, c, r, pas, tous, cran, tr, fr, sens, taille

    def _prep(s, W, H):
        def fab():
            a = photo(s.n, LL(W, H))
            h, w = a.shape[:2]
            R = int(H * s.taille)
            rr = s.r * h
            cx, cy = s.c[0] * w, s.c[1] * h
            M = np.float32([[R / rr, 0, R - cx * R / rr], [0, R / rr, R - cy * R / rr]])
            dq = vif(cv2.warpAffine(a, M, (2 * R, 2 * R), flags=cv2.INTER_AREA if R < rr else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
            for b in IDX.get(s.n, {}).get("visages") or []:
                for px, py in (
                    (b[0] - 0.1 * b[2], b[1] - 0.3 * b[3]),
                    (b[0] + 1.1 * b[2], b[1] - 0.3 * b[3]),
                    (b[0] - 0.1 * b[2], b[1] + 1.1 * b[3]),
                    (b[0] + 1.1 * b[2], b[1] + 1.1 * b[3]),
                ):
                    if math.hypot(px * w - cx, py * h - cy) > rr * 0.995:
                        ALERTES.add(f"visage hors de l'assiette {s.n} {[round(v, 2) for v in b[:4]]}")
            m = np.zeros((2 * R, 2 * R), np.uint8)
            cv2.circle(m, (R, R), R - 2, 255, -1, cv2.LINE_AA)
            fond = cv2.convertScaleAbs(_fond(s.n, W, H, 0.55, 9)).astype(np.float32)
            y, x = np.mgrid[0:H, 0:W].astype(np.float32)
            fond *= np.clip(1.15 - np.hypot((x - W / 2) / W, (y - H / 2) / H) * 1.1, 0.35, 1.0)[..., None]
            fond = np.clip(fond, 0, 255).astype(np.uint8)
            hk = int(H * 0.034)
            kb = kilim(W, hk)
            fond[int(H * 0.012) : int(H * 0.012) + hk] = kb
            fond[H - int(H * 0.012) - hk : H - int(H * 0.012)] = kb[::-1]
            return dq, m, fond, R

        return memo(("tourne", s.n, s.c, s.r, W, H), fab)

    def angle(s, tb):
        P_ = s.pas * s.tous
        i = int(max(0.0, tb) / P_)
        v = max(0.0, tb) - i * P_
        e = min(1.0, v / 0.26)
        e = 1 - (1 - e) ** 3 * (1 + 2.2 * e)  # starts fast, overshoots a little and comes back
        return s.sens * s.cran * (i - 1 + e) if tb > 0 else -s.sens * s.cran

    def image(s, t, d, W, H, dessous=None):
        dq, m, fond, R = s._prep(W, H)
        tb = t - 0.25
        ang = s.angle(tb)
        P_ = s.pas * s.tous
        v = (max(0.0, tb) % P_) / P_
        o = fond.copy()
        k = 1 + 0.035 * max(0.0, 1 - v * 3)
        M = cv2.getRotationMatrix2D((R, R), ang, k)
        M[0, 2] += W / 2 - R
        M[1, 2] += H / 2 - R
        cw = cv2.warpAffine(dq, M, (W, H), flags=cv2.INTER_LINEAR)
        mw = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
        sh = cv2.GaussianBlur(cv2.warpAffine(m, M + np.float32([[0, 0, 0], [0, 0, H * 0.02]]), (W, H)), (0, 0), H * 0.03)
        coller(o, np.zeros_like(o), cv2.convertScaleAbs(sh, alpha=0.7), 0, 0)
        coller(o, cw, mw, 0, 0)
        c = (W // 2, H // 2)
        Rk = R * k
        cv2.circle(o, c, int(Rk + H * 0.020), BLANC, int(H * 0.040), cv2.LINE_AA)
        cv2.circle(o, c, int(Rk + H * 0.020), TURQ, int(H * 0.028), cv2.LINE_AA)
        cv2.circle(o, c, int(Rk + H * 0.041), ROUGE, max(2, int(H * 0.006)), cv2.LINE_AA)
        cv2.circle(o, c, int(Rk - H * 0.001), ROUGE, max(2, int(H * 0.005)), cv2.LINE_AA)
        for j in range(36):
            aa = math.radians(j * 10 - ang)
            cv2.circle(
                o, (int(c[0] + (Rk + H * 0.020) * math.cos(aa)), int(c[1] + (Rk + H * 0.020) * math.sin(aa))), max(2, int(H * 0.0065)), BLANC, -1, cv2.LINE_AA
            )
        if s.tr or s.fr:
            etiq(o, s.tr, s.fr, tb - 0.1, d - t - 0.25, x=0.035, y=0.06, T=0.060)
        return o


class Danse:
    """the photo sways on the beats (once to the left, once to the right) and comes closer in steps; crans = successive zooms"""

    def __init__(s, n, pas=0.6, tous=1, amp=4.0, crans=(1.0, 1.0), ancre=None, tr=None, fr=None, z=1.0):
        s.n, s.pas, s.tous, s.amp, s.crans, s.ancre, s.tr, s.fr, s.z = n, pas, tous, amp, crans, ancre, tr, fr, z

    def image(s, t, d, W, H, dessous=None):
        mg = 1.0
        b = memo(("danse", s.n, s.ancre, s.z, W, H), lambda: vif(cadp(s.n, int(W * mg), int(H * mg), s.z, s.ancre, LL(W, H), "Danse")))
        tb = max(0.0, t - 0.25)
        P_ = s.pas * s.tous
        i = int(tb / P_)
        v = tb - i * P_
        e = sort(v / 0.16, 2)
        a0 = s.amp * (1 if (i - 1) % 2 == 0 else -1) if i > 0 else 0.0
        a1 = s.amp * (1 if i % 2 == 0 else -1)
        ang = a0 + (a1 - a0) * e
        zc = s.crans[min(len(s.crans) - 1, i * len(s.crans) // max(1, int(round((d - 0.5) / P_))))]
        k = zc * (1 + 0.03 * max(0.0, 1 - v / 0.22))
        h, w = b.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k)
        M[0, 2] += W / 2 - w / 2
        M[1, 2] += H / 2 - h / 2
        o = cv2.warpAffine(b, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return etiq(o, s.tr, s.fr, t - 0.35, d - t - 0.25)


_SPIRALE = {9: [0, 2, 6, 8, 1, 3, 5, 7, 4], 6: [0, 2, 4, 5, 3, 1], 4: [0, 3, 1, 2], 8: [0, 3, 4, 7, 1, 2, 5, 6]}


class Grille:
    """the screen fills up: the tiles arrive one per beat (or half beat) on a darkened background photo, the last one in the middle; then they all beat time"""

    def __init__(s, ns, fond, cols=3, pas=0.6, tous=0.5, ancres=None, zs=None, tr=None, fr=None):
        s.ns, s.fond, s.cols, s.pas, s.tous, s.ancres, s.zs, s.tr, s.fr = list(ns), fond, cols, pas, tous, ancres or {}, zs or {}, tr, fr

    def _prep(s, W, H):
        def fab():
            n = len(s.ns) + (1 if s.tr else 0)
            rows = n // s.cols
            g = max(3, int(H * 0.010))
            cw, ch = (W - g * (s.cols + 1)) // s.cols, (H - g * (rows + 1)) // rows
            C = [vif(cadp(x, cw, ch, s.zs.get(x, 1.0), s.ancres.get(x), LL(W, H), "Grille")) for x in s.ns]
            if s.tr:  # the middle tile carries the text: red, the Turkish word; turquoise band, the French
                c = np.zeros((ch, cw, 3), np.uint8)
                c[:] = ROUGE
                T = 0.36
                while taille_plaque(maj(s.tr), T, "gros", ch)[0] > cw * 0.92:
                    T *= 0.95
                plaque(c, maj(s.tr), 0.5, 0.16, T, "gros", ROUGE, BLANC, 1.0, 1.0, True, 1.0)
                c[int(ch * 0.66) :] = TURQ
                plaque(c, s.fr, 0.5, 0.70, 0.19, "demi", TURQ, BLANC, 1.0, 1.0, True, 1.0)
                C.insert(n // 2, c)
            return C, cw, ch, g, rows, cv2.convertScaleAbs(_fond(s.fond, W, H, 0.42, 5))

        return memo(("grille", tuple(s.ns), W, H), fab)

    def image(s, t, d, W, H, dessous=None):
        C, cw, ch, g, rows, fond = s._prep(W, H)
        tb = t - 0.25
        n = len(C)
        ordre = _SPIRALE.get(n, list(range(n)))
        o = fond.copy()
        fin = n * s.pas * s.tous
        for rang, i in enumerate(ordre):
            ti = tb - rang * s.pas * s.tous
            if ti < 0:
                continue
            e = sort(ti / 0.20, 3)
            bat = 0.0
            if tb > fin:
                v = ((tb - fin) % s.pas) / s.pas
                bat = 0.05 * max(0.0, 1 - v * 3.5) * (1 if (int((tb - fin) / s.pas) + i) % 2 == 0 else 0.3)
            k = (0.55 + 0.45 * e) * (1 + bat)
            r, c = divmod(i, s.cols)
            cx = g + c * (cw + g) + cw / 2
            cy = g + r * (ch + g) + ch / 2
            w2, h2 = int(cw * k) // 2 * 2, int(ch * k) // 2 * 2
            a = C[i] if (w2, h2) == (cw, ch) else cv2.resize(C[i], (w2, h2), interpolation=cv2.INTER_LINEAR)
            b = max(2, int(H * 0.005))
            a = cv2.copyMakeBorder(a, b, b, b, b, cv2.BORDER_CONSTANT, value=BLANC)
            f = max(0.0, 1 - ti / 0.18)
            if f > 0:
                a = cv2.addWeighted(a, 1 - 0.7 * f, np.full_like(a, 255), 0.7 * f, 0)
            coller(o, a, np.full(a.shape[:2], 255, np.uint8), int(cx - a.shape[1] / 2), int(cy - a.shape[0] / 2))
        return o


class Album:
    """tender ending: the group photos of the trip are laid down one by one like prints, around the word; slow"""

    def __init__(s, ns, tr=None, fr=None, pas=0.6, tous=1, fond=None, sous=None):
        s.ns, s.tr, s.fr, s.pas, s.tous, s.fond, s.sous = list(ns), tr, fr, pas, tous, fond or ns[-1], sous

    def image(s, t, d, W, H, dessous=None):
        tb = t - 0.25
        u = min(1.0, t / max(d, 0.1))
        n = len(s.ns)
        o = engine.zoomer(_fond(s.fond, W, H, 0.46, 8), 1.02 + 0.05 * u)
        cols = (n + 1) // 2
        hp = int(min(H * 0.34, W * 0.96 / cols * 0.72))
        for i, x in enumerate(s.ns):
            e = sort((tb - i * s.pas * s.tous) / 0.6, 3)
            if e <= 0:
                continue
            r, c = (0, i) if i < cols else (1, i - cols)
            nb = cols if r == 0 else n - cols
            a = memo(("album", x, hp), lambda: _tirage(x, hp), 14)
            h, w = a.shape[:2]
            if w > W * 0.97 / cols:
                a = cv2.resize(a, (int(W * 0.97 / cols), int(h * W * 0.97 / cols / w)), interpolation=cv2.INTER_AREA)
                h, w = a.shape[:2]
            px = W * (0.5 + (c - (nb - 1) / 2) * (0.96 / cols))
            py = H * (0.205 if r == 0 else 0.795)
            ang = ((i * 37) % 9 - 4) * 0.9 + (1 - e) * 8 * (1 if i % 2 else -1)
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, (1 + 0.35 * (1 - e)) * (1 + 0.015 * u))
            M[0, 2] += px - w / 2
            M[1, 2] += py - h / 2
            paste.paste_print(o, a, M, (H * 0.006, H * 0.012), H * 0.010, 0.5 * e, min(1.0, e * 1.5))
        tt = tb - n * s.pas * s.tous - 0.2
        re = d - t - 0.25
        etiq(o, s.tr, s.fr, tt, re, x=0.5, y=0.425, T=0.085, centre=True)
        return o


# ---------- transitions
def tr_kilim(A, B, e):
    """a kilim frieze crosses the screen from left to right and leaves the new image behind it"""
    H, W = A.shape[:2]
    bw = int(H * 0.075)
    p = int(-bw + (W + 2 * bw) * lisse(e))
    o = A.copy()
    c = max(0, min(W, p))
    o[:, :c] = B[:, :c]
    k = np.ascontiguousarray(np.rot90(kilim(H, bw)))
    x0, x1 = max(0, p), min(W, p + bw)
    if x1 > x0:
        o[:, x0:x1] = k[:, x0 - p : x1 - p]
    return o


def tr_tour(A, B, e):
    """spin of the wheel: the image leaves while turning, the next one arrives finishing the turn (to go from the potter's wheel to the evening)"""
    H, W = A.shape[:2]
    x = lisse(e)
    if e < 0.5:
        M = cv2.getRotationMatrix2D((W / 2, H / 2), -150 * (x * 2) ** 2 * 0.5, 1 + 1.6 * x * 2 * x * 2)
        o = cv2.warpAffine(A, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    else:
        y = (1 - x) * 2
        M = cv2.getRotationMatrix2D((W / 2, H / 2), 150 * y**2 * 0.5, 1 + 1.6 * y * y)
        o = cv2.warpAffine(B, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f = 1 - abs(2 * e - 1)
    return cv2.GaussianBlur(o, (0, 0), 1 + f * H / 90) if f > 0.05 else o


def tr_claque(A, B, e):
    """hard cut on the beat: the new image arrives slightly too close and settles (no white flash)"""
    if e < 0.35:
        return A
    return engine.zoomer(B, 1 + 0.09 * (1 - sort((e - 0.35) / 0.65, 3)))


engine.EXTRA.update(kilim=tr_kilim, tour=tr_tour, claque=tr_claque)

# ---------- tint: global white balance per photo (blue flash of the evenings, purple backlight); never a local retouch
TEINTE = {}
from atelier.image import enhance

# names from before the translation, for montages that star-import this module
projet = project
moteur = engine
tuf = rock_windows
ameliorer = enhance


def peau_douce(o, seuil=0.36, reste=0.35):
    """like ameliorer.peau (over-saturated flesh tones are held back) but: only the true skin hue (green halfway between red and blue; a red sweater is not skin),
    and with a smoothed map: no more speckles or washed-out red clothes"""
    f = o.astype(np.float32) / 255
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    sat = (r - b) / np.maximum(r, 1e-3)
    q = (g - b) / np.maximum(r - b, 1e-3)
    chair = (
        np.clip((r - g) / 0.04, 0, 1)
        * np.clip((q - 0.22) / 0.12, 0, 1)
        * np.clip((0.80 - q) / 0.12, 0, 1)
        * np.clip((r - 0.30) / 0.1, 0, 1)
        * np.clip((0.80 - sat) / 0.15, 0, 1)
    )
    k = np.where(sat > seuil, (seuil + (sat - seuil) * reste) / np.maximum(sat, 1e-3), 1.0)
    k = 1 + (k - 1) * chair
    k = cv2.GaussianBlur(k.astype(np.float32), (0, 0), max(o.shape[:2]) / 400)
    f = r[..., None] - (r[..., None] - f) * k[..., None]
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)


enhance.peau = peau_douce


def _mieux_b(a, n):
    """enhancement of the atelier with the soft skin above; cache specific to this version (work/mieux_b)"""
    return enhance_cache.enhanced(a, n, f"{D}/work/mieux_b", BRUT)


_mieux_tuf = _mieux_b


def teinter(a, n):
    g = TEINTE.get(n)
    if not g:
        return a
    f = a.astype(np.float32) * np.array(g[:3], np.float32)
    if len(g) > 3:  # fourth value: saturation
        m = f.mean(2, keepdims=True)
        f = m + (f - m) * g[3]
    return np.clip(f, 0, 255).astype(np.uint8)


def _mieux(a, n):
    return teinter(_mieux_tuf(a, n), n)


photos.MIEUX = _mieux


# ---------- the friends' map: paper, shaded relief, blue river, red line, pinned prints
def _nom(o, texte, x, y, T, cote="d", a=1.0, coul=BRUN, nom="bask", halo=CREME):
    """name written directly on the map: dark letters, light halo. (x, y) in pixels = anchor point; cote: d (to the right), g (to the left), h (above, centered), b (below, centered)"""
    if a <= 0:
        return
    H, W = o.shape[:2]
    g = _glyphes(texte, nom, int(T))
    p = int(T * 0.22) + 2

    def fab():
        gg = cv2.copyMakeBorder(g, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        return gg, cv2.GaussianBlur(cv2.dilate(gg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(T * 0.13) + 3,) * 2)), (0, 0), T * 0.05)

    gg, hl = memo(("nom", texte, int(T), nom), fab, 60)
    h, w = gg.shape
    X = int(x + T * 0.35) if cote == "d" else int(x - T * 0.35 - w) if cote == "g" else int(x - w / 2)
    Y = int(y - h / 2) if cote in "dg" else int(y - T * 0.3 - h) if cote == "h" else int(y + T * 0.3)
    xa, xb, ya, yb = max(0, X), min(W, X + w), max(0, Y), min(H, Y + h)
    if xb <= xa or yb <= ya:
        return
    r = o[ya:yb, xa:xb].astype(np.float32)
    k1 = hl[ya - Y : yb - Y, xa - X : xb - X].astype(np.float32)[..., None] / 255 * 0.92 * a
    k2 = gg[ya - Y : yb - Y, xa - X : xb - X].astype(np.float32)[..., None] / 255 * a
    r = r * (1 - k1) + np.array(halo, np.float32) * k1
    r = r * (1 - k2) + np.array(coul, np.float32) * k2
    o[ya:yb, xa:xb] = np.clip(r, 0, 255).astype(np.uint8)


def _dessin(o, genre, x, y, u):
    """small ink drawings on the map: fairy chimneys (light cone, brown cap), striped hot-air balloon"""
    e = max(1, int(u * 0.06))
    P_ = lambda pts: np.int32([[x + a * u, y + b * u] for a, b in pts])
    if genre == "cheminees":
        for dx, k in ((-0.75, 0.75), (0.7, 0.62), (0.0, 1.0)):
            c = P_([(dx - 0.30 * k, 0), (dx - 0.10 * k, -1.25 * k), (dx + 0.10 * k, -1.25 * k), (dx + 0.30 * k, 0)])
            cv2.fillPoly(o, [c], (206, 226, 240), cv2.LINE_AA)
            cv2.polylines(o, [c], True, BRUN, e, cv2.LINE_AA)
            h = P_([(dx - 0.22 * k, -1.20 * k), (dx, -1.62 * k), (dx + 0.22 * k, -1.20 * k)])
            cv2.fillPoly(o, [h], (96, 120, 150), cv2.LINE_AA)
            cv2.polylines(o, [h], True, BRUN, e, cv2.LINE_AA)
            cv2.rectangle(o, tuple(P_([(dx - 0.05 * k, -0.30 * k)])[0]), tuple(P_([(dx + 0.05 * k, -0.02 * k)])[0]), BRUN, -1)
    elif genre == "ballon":
        c = (int(x), int(y - u * 0.9))
        ax = (int(u * 0.55), int(u * 0.68))
        cv2.ellipse(o, c, ax, 0, 0, 360, ROUGE, -1, cv2.LINE_AA)
        cv2.ellipse(o, c, (int(u * 0.34), ax[1]), 0, 0, 360, CREME, -1, cv2.LINE_AA)
        cv2.ellipse(o, c, (int(u * 0.13), ax[1]), 0, 0, 360, TURQ, -1, cv2.LINE_AA)
        cv2.ellipse(o, c, ax, 0, 0, 360, BRUN, e, cv2.LINE_AA)
        cv2.line(o, (int(x - u * 0.28), int(y - u * 0.32)), (int(x - u * 0.10), int(y)), BRUN, e, cv2.LINE_AA)
        cv2.line(o, (int(x + u * 0.28), int(y - u * 0.32)), (int(x + u * 0.10), int(y)), BRUN, e, cv2.LINE_AA)
        cv2.rectangle(o, (int(x - u * 0.12), int(y)), (int(x + u * 0.12), int(y + u * 0.2)), BRUN, -1)


class CarteAmis:
    """route map on paper. etapes = [(name, (lat, lon), side of the name, zoom, print or None, (dx, dy) of the print in screen heights)]; monts = [(name, (lat, lon), height, width in degrees)];
    fleuves = [(name or None, [(lat, lon), …])]; the camera starts from the overall view, slowly follows the line and moves closer where the stages are close together"""

    def __init__(
        s,
        etapes,
        monts=(),
        fleuves=(),
        mentions=(),
        vues=(),
        decor=(),
        villes=(),
        cadre_=(38.00, 38.86, 33.62, 35.52),
        tr=None,
        fr=None,
        pas=0.6,
        intro=3,
        fin=3,
    ):
        s.vues = vues
        s.decor = decor
        s.villes = villes
        s.e, s.monts, s.fleuves, s.men, s.cad, s.tr, s.fr, s.pas, s.intro, s.fin = etapes, monts, fleuves, mentions, cadre_, tr, fr, pas, intro, fin

    def T(s, la, lo, W, H):
        la0, la1, lo0, lo1 = s.cad
        return np.array([(lo - lo0) / (lo1 - lo0) * 2 * W, (la1 - la) / (la1 - la0) * 2 * H], np.float32)

    def _prep(s, W, H):
        def fab():
            w, h = 2 * W, 2 * H
            la0, la1, lo0, lo1 = s.cad
            deg = h / (la1 - la0)
            rng = np.random.default_rng(4)
            br = sum(
                cv2.resize(rng.random((h // k + 2, w // k + 2), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * a
                for k, a in ((int(deg * 0.20), 0.5), (int(deg * 0.07), 0.3), (int(deg * 0.025) + 2, 0.2))
            )
            y, x = np.mgrid[0:h, 0:w].astype(np.float32)
            z = 0.035 * br
            for _, (la, lo), ht, lg in s.monts:
                c = s.T(la, lo, W, H)
                z = z + ht * np.exp(-(((x - c[0]) / (lg * deg * 0.80)) ** 2 + ((y - c[1]) / (lg * deg)) ** 2)) * (0.75 + 0.5 * br)
            gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=5)
            gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=5)
            gg = gx + gy
            om = np.clip(1 - gg / float(np.percentile(np.abs(gg), 99.5)) * 0.30, 0.74, 1.16)
            N = [
                (0.0, (204, 229, 240)),
                (0.08, (198, 225, 237)),
                (0.35, (176, 208, 226)),
                (0.7, (156, 190, 212)),
                (1.0, (180, 206, 224)),
                (1.3, (240, 246, 250)),
            ]
            o = np.zeros((h, w, 3), np.float32)
            for c in range(3):
                o[..., c] = np.interp(z, [n[0] for n in N], [n[1][c] for n in N])
            o *= om[..., None]
            g = (cv2.resize(rng.random((h // 2, w // 2), dtype=np.float32), (w, h)) - 0.5) * 10
            return np.clip(o + g[..., None], 0, 255).astype(np.uint8)

        return memo(("carte", W, H), fab, 12)

    def _arr(s, j, n, t0, t1):
        """moment when the line reaches stage j"""
        a, b = 0.0, 1.0
        for _ in range(24):
            m = (a + b) / 2
            if engine._va(m) * (n - 1) < j - 0.02:
                a = m
            else:
                b = m
        return t0 + (t1 - t0) * b

    def image(s, t, d, W, H, dessous=None):
        base = s._prep(W, H)
        tb = max(0.0, t - 0.25)
        n = len(s.e)
        t0 = s.intro * s.pas
        t1 = max(t0 + 1.0, d - 0.5 - s.fin * s.pas)
        p = min(1.0, max(0.0, (tb - t0) / (t1 - t0)))
        p = engine._va(p) * (n - 1)  # progress of the line, in stages
        P_ = np.array([s.T(e[1][0], e[1][1], W, H) for e in s.e])
        Z = np.array([e[3] for e in s.e], np.float32)

        def pos(q):
            q = min(n - 1 - 1e-6, max(0.0, q))
            i = int(q)
            return P_[i] + (P_[i + 1] - P_[i]) * (q - i)

        K = [(k[0], s.T(k[1][0], k[1][1], W, H), math.log(k[2])) for k in s.vues]  # fixed views: (stage, center, zoom); the camera glides from one to the next
        j = max(0, min(len(K) - 2, sum(1 for k in K if k[0] <= p) - 1))
        u = lisse((p - K[j][0]) / max(1e-3, K[j + 1][0] - K[j][0])) if p > K[j][0] else 0.0
        c = K[j][1] + (K[j + 1][1] - K[j][1]) * u
        zz = math.exp(K[j][2] + (K[j + 1][2] - K[j][2]) * u)
        ke = lisse((tb - t0 * 0.45) / (t0 * 0.9))
        ens = np.array([W, H], np.float32)
        c = ens + (c - ens) * ke
        z = math.exp(math.log(zz) * ke)
        c[0] = min(max(c[0], W / z), 2 * W - W / z)
        c[1] = min(max(c[1], H / z), 2 * H - H / z)
        M = np.float32([[z / 2, 0, W / 2 - c[0] * z / 2], [0, z / 2, H / 2 - c[1] * z / 2]])
        V = lambda q: np.asarray(q, np.float32) * (z / 2) + (W / 2 - c[0] * z / 2, H / 2 - c[1] * z / 2)
        o = cv2.warpAffine(base, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for nomf, pts in s.fleuves:
            Pf = np.int32([V(s.T(a, b, W, H)) for a, b in pts])
            cv2.polylines(o, [Pf], False, (160, 130, 80), max(3, int(H * 0.0075)), cv2.LINE_AA)
            cv2.polylines(o, [Pf], False, (220, 190, 140), max(2, int(H * 0.0042)), cv2.LINE_AA)
        for texte, (la, lo), T, coul in s.men:
            q = V(s.T(la, lo, W, H))
            _nom(o, texte, q[0], q[1], H * T * (0.75 + 0.25 * z / 3), "h", 0.85, coul, "ital")
        for nomm, (la, lo), ht, lg in s.monts:
            if nomm:
                q = V(s.T(la, lo, W, H))
                cv2.drawMarker(o, (int(q[0]), int(q[1])), BRUN, cv2.MARKER_TRIANGLE_UP, int(H * 0.022), max(2, H // 300), cv2.LINE_AA)
                _nom(o, nomm, q[0], q[1] + H * 0.012, H * 0.036, "b", 1.0, BRUN, "ital")
        for nomf, pts in s.fleuves:
            if nomf:
                q = V(s.T(*pts[len(pts) // 2], W, H))
                _nom(o, nomf, q[0], q[1] - H * 0.008, H * 0.034, "h", 1.0, (140, 96, 30), "ital")
        for nomv, (la, lo), cote in s.villes:
            q = V(s.T(la, lo, W, H))
            cv2.circle(o, (int(q[0]), int(q[1])), max(2, int(H * 0.005)), (120, 140, 160), -1, cv2.LINE_AA)
            _nom(o, nomv, q[0], q[1], H * 0.034, cote, 0.9, (96, 116, 140), "ital")
        for genre, (la, lo), ta, et in s.decor:
            ee = sort((tb - (s._arr(et, n, t0, t1) if et > 0 else 0.0) + 0.5) / 0.4, 3)
            if ee > 0:
                q = V(s.T(la, lo, W, H))
                _dessin(o, genre, q[0], q[1], H * 0.055 * ta * (z / 3.0) ** 0.5 * (0.4 + 0.6 * ee))
        i = int(min(n - 1 - 1e-6, p))
        L = [V(x) for x in P_[: i + 1]] + [V(pos(p))]
        for a, b in zip(L[:-1], L[1:]):  # dotted red line
            lg = float(np.hypot(*(b - a)))
            k = max(1, int(lg / (H * 0.022)))
            for j in range(k):
                u0, u1 = j / k, (j + 0.62) / k
                cv2.line(o, tuple(np.int32(a + (b - a) * u0)), tuple(np.int32(a + (b - a) * u1)), ROUGE, max(3, int(H * 0.0075)), cv2.LINE_AA)
        for j, e in enumerate(s.e):  # pinned prints (under the names)
            if len(e) > 4 and e[4] and p >= j - 0.02:
                ee = sort((tb - s._arr(j, n, t0, t1)) / 0.45, 3)
                a = memo(("album", e[4], int(H * 0.21)), lambda: _tirage(e[4], int(H * 0.21)), 14)
                h, w = a.shape[:2]
                q = V(P_[j]) + np.array(e[5], np.float32) * H
                Mt = cv2.getRotationMatrix2D((w / 2, h / 2), (3, -4, 2, -2, 4)[j % 5] + (1 - ee) * 10, 0.5 + 0.5 * ee)
                Mt[0, 2] += q[0] - w / 2
                Mt[1, 2] += q[1] - h / 2
                pt = V(P_[j])
                cv2.line(o, (int(pt[0]), int(pt[1])), (int(q[0]), int(q[1])), BRUN, max(1, H // 400), cv2.LINE_AA)
                paste.paste_print(o, a, Mt, (H * 0.005, H * 0.009), H * 0.008, 0.45 * ee, min(1.0, ee * 1.5))
        for j, e in enumerate(s.e):
            q = V(P_[j])
            at = p >= j - 0.02
            r = int(H * (0.011 if at else 0.007))
            cv2.circle(o, (int(q[0]), int(q[1])), r, BLANC, -1, cv2.LINE_AA)
            cv2.circle(o, (int(q[0]), int(q[1])), r, ROUGE if at else BRUN, max(2, int(H * 0.004)), cv2.LINE_AA)
            if at:
                _nom(o, e[0], q[0], q[1], H * 0.046, e[2], min(1.0, max(0.0, tb - s._arr(j, n, t0, t1) + 0.1) / 0.3))
        return etiq(o, s.tr, s.fr, tb - 0.2, t0 * 1.6 - tb, x=0.045, y=0.07, T=0.070)


class Boucle:
    """montage looping on the beats: the same photos come back, faster and faster; each arrives slightly too close and settles. plans = [(name, beats), …]"""

    def __init__(s, plans, pas=0.6, ancres=None):
        s.plans, s.pas, s.ancres = list(plans), pas, ancres or {}

    def image(s, t, d, W, H, dessous=None):
        tb = max(0.0, t - 0.25)
        x = 0.0
        for n, T in s.plans:
            if tb < x + T * s.pas or (n, T) is s.plans[-1]:
                break
            x += T * s.pas
        a = memo(("boucle", n, W, H), lambda: vif(cadp(n, W, H, 1.0, s.ancres.get(n), LL(W, H), "Boucle")), 14)
        garde(n, fen(a.shape[1], a.shape[0], W, H, 0.5, 0.5, 1.05), "Boucle (à-coup)")
        return engine.zoomer(a, 1 + 0.05 * (1 - sort((tb - x) / 0.16, 2)))


class Portrait:
    """fine upright portrait shown whole: the print on one side, on its own blurred backdrop, the word on the other side (for the guide, for the girls)"""

    def __init__(s, n, tr=None, fr=None, cote="d", haut=0.90):
        s.n, s.tr, s.fr, s.cote, s.haut = n, tr, fr, cote, haut

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, t / max(d, 0.1))
        o = engine.zoomer(_fond(s.n, W, H, 0.62, 6), 1.03 + 0.06 * u)
        a = _tirage(s.n, int(H * s.haut))
        h, w = a.shape[:2]
        sg = 1 if s.cote == "d" else -1
        cx = W * (0.5 + sg * (0.17 if (s.tr or s.fr) else 0.0))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), sg * 1.5, 0.94 + 0.05 * u)
        M[0, 2] += cx - w / 2
        M[1, 2] += H / 2 - h / 2
        paste.paste_print(o, a, M, (H * 0.008, H * 0.016), H * 0.014, 0.55)
        return etiq(o, s.tr, s.fr, t - 0.9, d - t - 0.25, x=0.5 - sg * 0.26, y=0.40, T=0.085, centre=True)
