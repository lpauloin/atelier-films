"""brousse.py: the views of the Madagascar film — full-frame reportage (photos, videos) + animated chapter cards and collages in the manner of printed cloth.
Each view has image(t, d, W, H, dessous) as in moteur.py.
Views: Vid (prepared video clip), Carton (animated chapter card), Collage (cutout subjects popping up as stickers on the beats), Tirages (whole photos laid on the cloth like paper prints), Vedette (animal kept sharp while the background softens and darkens), Souvenir (video, then freeze frame that becomes a print), Route (map of the journey: paper-cut island, today's leg is drawn and the vehicle moves along it), mur (full-screen wall of images revealed one after the other), Mosaique (wall of faces, one tile per beat).
Framing helpers: taille, visages, sujet, cadrage, coupe. The style registers itself in the engine at the end of the module (font, look, cloth transitions)."""

import cv2, numpy as np, os, math, functools, subprocess, json
from PIL import Image, ImageDraw
from atelier.core.engine import *
from atelier.core.engine import _couches, _va
from atelier.themes import cloth_motifs
from atelier.compose import paste
from atelier.themes.cloth_motifs import LAT, MAN, LAG, IND, FEU, CRE, NOI

# names from before the translation, for montages that star-import this module
lamba = cloth_motifs

NOMS = {os.path.splitext(f)[0]: f for f in os.listdir(D + "/originaux")}


def F(n):
    return NOMS[n] if n in NOMS else n


@functools.lru_cache(256)
def texte_st(txt, T, coul, ombre, nom="phosphate"):
    """painted lettering -> sticker (premultiplied rgb, alpha), hard offset shadow"""
    f = cloth_motifs.police(T, nom)
    tw = int(f.getlength(txt))
    pad = int(T * 0.5)
    im = Image.new("RGBA", (tw + 2 * pad, int(T * 1.5) + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dx = max(2, int(T * 0.07))
    rgb = lambda c: (c[2], c[1], c[0], 255)
    if ombre is not None:
        d.text((pad + dx, pad + dx), txt, rgb(ombre), font=f)
    d.text((pad, pad), txt, rgb(coul), font=f)
    a = np.array(im)
    return a[..., 2::-1].astype(np.float32) * (a[..., 3:4] / 255.0), a[..., 3].astype(np.float32) / 255


def pop(u):
    """a sticker appearing: grows fast, overshoots a little, settles"""
    u = min(1.0, max(0.0, u))
    return sort(u, 3) * (1 + 0.16 * math.sin(math.pi * u) * (1 - u))


def bandeau(o, txt, t, re, coul=IND, x=0.045, y=0.90, taille=0.064):
    """place name: solid label plate, cream letters, slides in from the left; always inside the frame"""
    e = min(sort((t - 0.3) / 0.35, 3), max(0.0, re / 0.25))
    if e <= 0 or not txt:
        return o
    H, W = o.shape[:2]
    T = int(H * taille)
    f = cloth_motifs.police(T, "din")
    tw = int(f.getlength(txt))
    bw, bh = tw + int(T * 1.5), int(T * 1.5)
    x0 = int(W * x - (1 - e) * (bw + W * x))
    y0 = int(H * y - bh)
    cv2.rectangle(o, (x0 + int(T * 0.12), y0 + int(T * 0.12)), (x0 + bw + int(T * 0.12), y0 + bh + int(T * 0.12)), NOI, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), coul, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), CRE, max(2, int(T * 0.07)))
    if x0 + bw > 0:
        im = Image.fromarray(np.ascontiguousarray(o[y0 : y0 + bh, max(0, x0) : x0 + bw, ::-1]))
        ImageDraw.Draw(im).text((bw // 2 - max(0, -x0), bh // 2 + int(T * 0.06)), txt, (246, 240, 228), font=f, anchor="mm")
        o[y0 : y0 + bh, max(0, x0) : x0 + bw] = np.array(im)[..., ::-1]
    return o


class Vid(Video):
    """prepared video clip (work/clips/<nom>.mp4): start (s), speed; the frames are extracted once as JPEG"""

    def __init__(s, nom, debut=0.0, vitesse=1.0, zoom=1.03):
        s.nom, s.debut, s.vitesse, s.zoom = nom, debut, vitesse, zoom

    def dossier(s):
        return f"{D}/work/clips/img/{s.nom}"

    def prep(s):
        d = s.dossier()
        if os.path.exists(d + "/ok"):
            return
        os.makedirs(d, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"{D}/work/clips/{s.nom}.mp4", "-q:v", "2", d + "/%05d.jpg"], check=True)
        open(d + "/ok", "w").close()

    def image(s, t, d, W, H, dessous=None):
        i = int((s.debut + t * s.vitesse) * 30) + 1
        p = f"{s.dossier()}/{i:05d}.jpg"
        while not os.path.exists(p) and i > 1:
            i -= 1
            p = f"{s.dossier()}/{i:05d}.jpg"
        a = cv2.imread(p)
        z = s.zoom + 0.02 * min(1.0, t / max(d, 0.1))
        h, w = a.shape[:2]
        S = W / w * z
        M = np.float32([[S, 0, (W - w * S) / 2], [0, S, (H - h * S) / 2]])
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_CUBIC if S > 1 else cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        if S > 1.5:
            o = cv2.addWeighted(o, 1.3, cv2.GaussianBlur(o, (0, 0), 2.2), -0.3, 0)
        return dessous(o, None) if dessous else o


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
        tq = math.floor(t * 12) / 12  # jerky motion, like cut-out paper
        for i, (n, cx, cy, hh, an) in enumerate(s.els):
            u = (tq - 0.35 - 0.16 * i) / 0.30
            if u > 0:
                o = cloth_motifs.poser(
                    o, cloth_motifs.element(n), cx, cy, hh * pop(u), an + 3.0 * math.sin(tq * 9 + i * 2) * max(0.0, 1 - (t - 0.35 - 0.16 * i) / 1.1), 0.35
                )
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


class Collage:
    """collage: flat colour + one frieze + cutout subjects as stickers that pop up one after the other (on the beats); sujets = [(photo, cx, cy, height, angle)]"""

    def __init__(s, coul, sujets, titre=None, k=1, pas=0.4, tpos=(0.5, 0.13, 0.10)):
        s.coul, s.sujets, s.titre, s.k, s.pas, s.tpos = coul, sujets, titre, k, pas, tpos

    def image(s, t, d, W, H, dessous=None):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.coul
        b = int(H * 0.09)
        o[H - b :] = cloth_motifs.bande(W, b, s.k)
        o[H - b - max(3, int(H * 0.008)) : H - b] = CRE
        tq = math.floor(t * 12) / 12
        for i, (n, cx, cy, hh, an) in enumerate(s.sujets):
            u = (tq - 0.1 - s.pas * i) / 0.28
            if u > 0:
                o = cloth_motifs.poser(o, _sujet(n), cx, cy, hh * pop(u), an + 2.5 * math.sin(tq * 9 + i * 2) * max(0.0, 1 - (t - 0.1 - s.pas * i) / 0.9), 0.4)
        if s.titre and t > 0.15:
            st = texte_st(s.titre, int(H * s.tpos[2]), MAN if s.coul != MAN else IND, NOI)
            o = cloth_motifs.poser(o, st, s.tpos[0], s.tpos[1], st[0].shape[0] / H * pop((t - 0.15) / 0.28), 0, 0)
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
    mg = int(0.028 * hp)
    c = paste.with_border(a, mg, CRE)
    return c.astype(np.float32), np.ones(c.shape[:2], np.float32)


class Tirages:
    """photos shown WHOLE, like prints laid on the cloth (1 to 3 side by side, vertical or horizontal); they drop one after the other, slightly askew"""

    def __init__(s, ns, coul=LAG, k=1, pas=0.4):
        s.ns, s.coul, s.k, s.pas = ns, coul, k, pas

    def image(s, t, d, W, H, dessous=None):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.coul
        b = int(H * 0.07)
        o[:b] = cloth_motifs.bande(W, b, s.k)
        o[b : b + max(3, int(H * 0.007))] = CRE
        n = len(s.ns)
        tq = math.floor(t * 12) / 12
        ar = [taille(x)[0] / taille(x)[1] for x in s.ns]
        hp = 0.80 if n == 1 else 0.74 if n == 2 else 0.60
        esp = 0.035
        hp = min(hp, (0.95 - esp * (n - 1)) * W / H / (sum(ar) * 1.06))
        lw = [a * hp * 1.06 * H / W for a in ar]
        x = 0.5 - (sum(lw) + esp * (n - 1)) / 2
        for i, nm in enumerate(s.ns):
            cx = x + lw[i] / 2
            x += lw[i] + esp
            u = (tq - 0.05 - s.pas * i) / 0.30
            if u <= 0:
                continue
            st = _tirage(nm, int(H * hp))
            an = [-2.5, 2.0, -1.5][i % 3] + 3 * math.sin(tq * 8 + i) * max(0.0, 1 - (t - 0.05 - s.pas * i) / 0.8)
            o = cloth_motifs.poser(o, st, cx, 0.545, st[0].shape[0] / H * pop(u) * (1 + 0.025 * min(1.0, t / max(d, 0.1))), an, 0.45)
        return cloth_motifs.finir(o)


class Vedette(Glisse):
    """animal featured WITHOUT moving it: it stays sharp, the background softens and darkens a little (depth of field), clean tracking move.
    No layers sliding over one another -> no halo and no hole around the animal."""

    def fenetres(s, ar, R):
        """the WHOLE animal stays in the frame from start to finish: it starts from the widest view and moves towards the animal without ever cutting it"""
        m = cv2.imread(f"{D}/work/masques/{os.path.splitext(os.path.basename(str(s.n)))[0]}.png", 0)
        lm = min(1.0, R / ar)
        hf = lambda l: l * ar / R
        if m is None:
            return Glisse.fenetres(s, ar, R)
        ys, xs = np.where(m > 128)
        H0, W0 = m.shape
        x0, x1, y0, y1 = xs.min() / W0, xs.max() / W0, ys.min() / H0, ys.max() / H0
        mg = 0.05
        bw, bh = x1 - x0 + 2 * mg, y1 - y0 + 2 * mg

        def fen(l):
            x = min(max((x0 + x1) / 2 - l / 2, 0.0), 1 - l)
            y = min(max((y0 + y1) / 2 - hf(l) / 2, 0.0), 1 - hf(l))
            return (x, y, l)

        l1 = min(lm, max(lm * 0.80, bw, bh * R / ar))
        l0 = min(lm, l1 * 1.14)
        A, B = fen(l0), fen(l1)
        if l0 - l1 < 0.02 * lm:
            A, B = fen(lm), fen(lm * 0.97)  # the animal already fills the image: just a slight breath
        return (A, B) if s.sens != "arriere" else (B, A)

    def image(s, t, d, W, H, dessous=None):
        a = _couches(s.base(W, H))[0]
        h, w = a.shape[:2]
        A, B = s.fenetres(w / h, W / H)
        u = min(1.0, t / max(d, 0.1))
        q = _va(u) if d > 3.2 else 0.72 * sort(u, 2.6) + 0.28 * u
        x, y, l = (A[i] + (B[i] - A[i]) * q for i in range(3))
        S = W / (l * w)
        M = np.float32([[S, 0, -x * w * S], [0, S, -y * h * S]])
        fl = cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR
        o = cv2.warpAffine(a, M, (W, H), flags=fl, borderMode=cv2.BORDER_REPLICATE)
        m = _masque_doux(os.path.splitext(os.path.basename(str(s.n)))[0], w, h)
        if m is None:
            return o
        k = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)[..., None].astype(np.float32) / 255
        e = min(1.0, t / 0.8)  # the effect sets in gently
        f = cv2.GaussianBlur(o, (0, 0), W * 0.0045)
        f = cv2.convertScaleAbs(f, alpha=0.86, beta=0)
        return (o * (k + (1 - k) * (1 - e)) + f * ((1 - k) * e)).astype(np.uint8)


@functools.lru_cache(8)
def _masque_doux(n, w, h):
    m = cv2.imread(f"{D}/work/masques/{n}.png", 0)
    if m is None:
        return None
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.dilate(m, np.ones((int(w * 0.004) | 1,) * 2, np.uint8))
    return cv2.GaussianBlur(m, (0, 0), w * 0.006)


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
    m = int(mg * a.shape[0])
    c = np.full((a.shape[0] + 2 * m, a.shape[1] + 2 * m, 3), CRE, np.uint8)
    c[m:-m, m:-m] = a
    return c.astype(np.float32), np.ones(c.shape[:2], np.float32)


class Souvenir(Vid):
    """the video plays, then FREEZE FRAME: burst of flash, the frame becomes a print that lands askew on the cloth (optional painted caption)"""

    def __init__(s, nom, debut, gel, coul=LAG, k=1, legende=None, vitesse=1.0, angle=-3.0):
        super().__init__(nom, debut, vitesse)
        s.gel, s.coul, s.k, s.leg, s.an = gel, coul, k, legende, angle

    def image(s, t, d, W, H, dessous=None):
        if t < s.gel:
            return Vid.image(s, t, d, W, H)
        a = Vid.image(s, s.gel, d, W, H)
        u = t - s.gel
        e = sort(u / 0.4, 3)
        tq = math.floor(u * 12) / 12
        o = _fond(W, H, s.coul, s.k)
        st = _cadre(a)
        o = cloth_motifs.poser(
            o, st, 0.5, 0.5 - 0.06 * e, (1 - 0.36 * e) * st[0].shape[0] / H, s.an * e + 1.5 * math.sin(tq * 9) * max(0.0, 1 - u / 0.8) * e, 0.45 * e
        )
        if s.leg and u > 0.3:
            tx = texte_st(s.leg, int(H * 0.075), MAN if s.coul != MAN else IND, NOI)
            o = cloth_motifs.poser(o, tx, 0.5, 0.845, tx[0].shape[0] / H * pop((u - 0.3) / 0.28), 0, 0)
        o = cloth_motifs.finir(o)
        f = max(0.0, 1 - u / 0.22)
        return cv2.addWeighted(o, 1 - 0.85 * f, np.full_like(o, 255), 0.85 * f, 0) if f > 0 else o


ETAPES = {
    "TANA": (840, 1087),
    "ITASY": (747, 1109),
    "TERRE ROUGE": (648, 1128),
    "MANAMBOLO": (549, 1099),
    "TSINGY": (493, 1040),
    "KIRINDY": (482, 1215),
    "MORONDAVA": (434, 1275),
    "ANTSIRABE": (778, 1214),
}
TRAJET = ["TANA", "ITASY", "TERRE ROUGE", "MANAMBOLO", "TSINGY", "KIRINDY", "MORONDAVA", "ANTSIRABE", "TANA"]


@functools.lru_cache(4)
def _ile(W, H, S, cx, cy, coul):
    a = cv2.imread(D + "/visuels/faits/madagascar.png", -1)
    M = np.float32([[S, 0, W * 0.5 - cx * S], [0, S, H * 0.5 - cy * S]])
    r = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA if S < 1 else cv2.INTER_CUBIC)
    al = r[..., 3:].astype(np.float32) / 255
    o = np.zeros((H, W, 3), np.float32)
    o[:] = coul
    d = int(H * 0.012)
    om = np.roll(al, (d, d), (0, 1))
    o *= 1 - 0.35 * om
    return (o * (1 - al) + r[..., :3] * al).astype(np.uint8)


def _etiq(o, txt, x, y, T, coul=IND, e=1.0):
    """label plate centred above the point (x, y) px; stays inside the frame"""
    H, W = o.shape[:2]
    f = cloth_motifs.police(T, "din")
    tw = int(f.getlength(txt))
    bw, bh = int((tw + T * 1.2) * e), int(T * 1.45 * e)
    if bw < 8:
        return o
    x0 = int(min(max(x - bw / 2, W * 0.03), W * 0.97 - bw))
    y0 = int(max(H * 0.04, y - bh - T * 0.9))
    g = max(2, int(T * 0.07))
    cv2.rectangle(o, (x0 + g * 2, y0 + g * 2), (x0 + bw + g * 2, y0 + bh + g * 2), NOI, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), coul, -1)
    cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), CRE, g)
    if e > 0.9:
        im = Image.fromarray(np.ascontiguousarray(o[y0 : y0 + bh, x0 : x0 + bw, ::-1]))
        ImageDraw.Draw(im).text((bw // 2, bh // 2 + int(T * 0.06)), txt, (246, 240, 228), font=f, anchor="mm")
        o[y0 : y0 + bh, x0 : x0 + bw] = np.array(im)[..., ::-1]
    return o


class Route:
    """map of the journey: the island in cut-out paper, the route already travelled as a dotted line, today's leg is drawn and the vehicle moves to the stop, whose name pops up"""

    def __init__(s, vers, coul=LAG, vehicule="paire_zebu_taxi_1", k=2, zoom=2.5):
        s.i = max(i for i, n in enumerate(TRAJET) if n == vers) if vers != "ITASY" else 1
        s.coul, s.veh, s.k, s.z = coul, vehicule, k, zoom

    def image(s, t, d, W, H, dessous=None):
        S = s.z * H / 2160
        cx, cy = 640, 1150
        o = _ile(W, H, S, cx, cy, tuple(s.coul)).copy()
        b = int(H * 0.075)
        o[H - b :] = cloth_motifs.bande(W, b, s.k)
        o[H - b - max(3, int(H * 0.007)) : H - b] = CRE
        P = [(W * 0.5 + (ETAPES[n][0] - cx) * S, H * 0.5 + (ETAPES[n][1] - cy) * S) for n in TRAJET[: s.i + 1]]
        e = lisse((t - 0.35) / max(0.6, d - 1.5))
        g = max(3, int(H * 0.008))

        def trace(a, bb, f):
            L = math.hypot(bb[0] - a[0], bb[1] - a[1])
            n = max(1, int(L / (g * 3.2)))
            for j in range(n):
                u0, u1 = j / n, (j + 0.55) / n
                if u0 >= f:
                    break
                u1 = min(u1, f)
                cv2.line(
                    o,
                    (int(a[0] + (bb[0] - a[0]) * u0), int(a[1] + (bb[1] - a[1]) * u0)),
                    (int(a[0] + (bb[0] - a[0]) * u1), int(a[1] + (bb[1] - a[1]) * u1)),
                    CRE,
                    g,
                    cv2.LINE_AA,
                )

        for j in range(len(P) - 2):
            trace(P[j], P[j + 1], 1.0)
        trace(P[-2], P[-1], e)
        for j, p in enumerate(P[:-1]):
            cv2.circle(o, (int(p[0]), int(p[1])), int(g * 1.7), NOI, -1, cv2.LINE_AA)
            cv2.circle(o, (int(p[0]), int(p[1])), int(g * 1.1), CRE, -1, cv2.LINE_AA)
        if e > 0.97:
            cv2.circle(o, (int(P[-1][0]), int(P[-1][1])), int(g * 2.4), NOI, -1, cv2.LINE_AA)
            cv2.circle(o, (int(P[-1][0]), int(P[-1][1])), int(g * 1.7), MAN, -1, cv2.LINE_AA)
        x = P[-2][0] + (P[-1][0] - P[-2][0]) * e
        y = P[-2][1] + (P[-1][1] - P[-2][1]) * e
        tq = math.floor(t * 12) / 12
        if e < 0.97:
            o = cloth_motifs.poser(o, cloth_motifs.element(s.veh), x / W, y / H - 0.045, 0.15, 4 * math.sin(tq * 14), 0.35)
        o = _etiq(o, TRAJET[s.i - 1], P[-2][0], P[-2][1], int(H * 0.042), IND, 1.0 if e < 0.5 else max(0.0, 1 - (e - 0.5) / 0.2))
        if e > 0.9:
            o = _etiq(o, TRAJET[s.i], P[-1][0], P[-1][1], int(H * 0.062), LAT, pop((e - 0.9) / 0.1))
        return cloth_motifs.finir(o)


_IDX = {}


@functools.lru_cache(4000)
def taille(n):
    """(width, height) of the photo as it is seen (EXIF orientation included)"""
    from PIL import ImageOps

    im = Image.open(f"{D}/originaux/{F(n)}")
    o = (im.getexif() or {}).get(274, 1)
    w, h = im.size
    return (h, w) if o in (5, 6, 7, 8) else (w, h)


def _boites(n, cle):
    if not _IDX:
        for l in open(D + "/work/index.jsonl"):
            d = json.loads(l)
            _IDX[os.path.splitext(d["f"])[0]] = (d.get("visages") or [], d.get("W", 1) >= d.get("H", 1), d.get("att") or [])
    v, large, att = _IDX.get(n, ([], True, []))
    w, h = taille(n)
    return [] if (w >= h) != large else (v if cle == "v" else att)


def visages(n):
    """face boxes (x, y, width, height as fractions, origin at top left); none if the photo was rotated after the analysis (boxes unusable)"""
    return _boites(n, "v")


def sujet(n):
    """(x0, y0, x1, y1) of what must not be cut: the faces with some air around them, otherwise the attention area (the animal); None if unknown"""
    v = visages(n)
    if v:
        return min(b[0] - 0.25 * b[2] for b in v), min(b[1] - 0.55 * b[3] for b in v), max(b[0] + b[2] * 1.25 for b in v), max(b[1] + b[3] * 1.25 for b in v)
    a = _boites(n, "a")
    if a:
        b = max(a, key=lambda b: b[2] * b[3])
        m = 0.04
        return b[0] + m * b[2], b[1] + m * b[3], b[0] + b[2] * (1 - m), b[1] + b[3] * (1 - m)
    return None


def cadrage(n, R):
    """(cx, cy) for Glisse: the window of aspect ratio R stays centred on the subject (whole faces, whole animal)"""
    s = sujet(n)
    w, h = taille(n)
    ar = w / h
    if not s:
        return 0.5, (0.5 if ar > R else 0.33)
    fx, fy = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
    an = lambda f: min(1.0, max(0.0, (f - 0.2) / 0.6))  # with no cropping margin: point the zoom moves towards
    if ar > R:
        vw = R / ar
        return min(1.0, max(0.0, (fx - vw / 2) / max(1e-3, 1 - vw))), an(fy)
    vh = ar / R
    return an(fx), min(1.0, max(0.0, (fy - vh / 2) / max(1e-3, 1 - vh)))


def coupe(n, R, zoom=1.12):
    """true if the subject (face, animal) may be cut when the photo fills a window of aspect ratio R (with the slight zoom of the tracking move)"""
    s = sujet(n)
    w, h = taille(n)
    ar = w / h
    if not s:
        return False
    vw, vh = (R / ar, 1.0) if ar > R else (1.0, ar / R)
    return (s[2] - s[0]) > vw / zoom or (s[3] - s[1]) > vh / zoom


def mur(specs, pas=0.4, fond=CRE, j=0.007):
    """full-screen wall of images: specs = [(photo, x, y, w, h, direction of the tracking move, side it arrives from)]; the tiles are revealed one after the other; each tile stays framed on the faces"""
    c = []
    for i, (n, x, y, w, h, se, co) in enumerate(specs):
        cx, cy = cadrage(n, w * 16 / (h * 9))
        c.append((Glisse(F(n), "avant" if sujet(n) else se, 0.4, cy=cy, cx=cx), x, y, w, h, i * pas, co))
    return Ecran(c, fond, j)


FORMES = {
    "3v": [(0, 0, 1 / 3, 1, "haut", "h"), (1 / 3, 0, 1 / 3, 1, "bas", "b"), (2 / 3, 0, 1 / 3, 1, "haut", "h")],
    "2v": [(0, 0, 0.5, 1, "avant", "g"), (0.5, 0, 0.5, 1, "avant", "d")],
    "h+v": [(0, 0, 0.64, 1, "avant", "g"), (0.64, 0, 0.36, 1, "haut", "b")],
    "v+h": [(0, 0, 0.36, 1, "haut", "h"), (0.36, 0, 0.64, 1, "avant", "d")],
    "4": [(0, 0, 0.5, 0.5, "avant", "g"), (0.5, 0, 0.5, 0.5, "avant", "h"), (0, 0.5, 0.5, 0.5, "avant", "b"), (0.5, 0.5, 0.5, 0.5, "avant", "d")],
    "1+2": [(0, 0, 0.6, 1, "avant", "g"), (0.6, 0, 0.4, 0.5, "avant", "h"), (0.6, 0.5, 0.4, 0.5, "avant", "b")],
    "v+2": [(0, 0, 0.38, 1, "haut", "h"), (0.38, 0, 0.62, 0.5, "avant", "d"), (0.38, 0.5, 0.62, 0.5, "avant", "d")],
    "4v": [(i / 4, 0, 1 / 4, 1, "haut" if i % 2 else "bas", "hb"[i % 2]) for i in range(4)],
}


@functools.lru_cache(64)
def _tuile(n, tw, th, part):
    if n is None:
        o = np.zeros((th, tw, 3), np.uint8)
        o[:] = MAN
        return cloth_motifs.poser(o, cloth_motifs.element("planche1_0"), 0.5, 0.52, 0.78, 0, 0.3)
    box = None
    if isinstance(n, tuple):
        n, box = n  # (photo, (cx, cy, face height) in pixels): one particular face in a group photo
    a = cv2.imread(f"{D}/originaux/{F(n)}")
    h, w = a.shape[:2]
    v = visages(n)
    v = max(v, key=lambda b: b[2] * b[3]) if v else None
    if box:
        fx, fy, fh = box[:3]
        part = box[3] if len(box) > 3 else part
    elif v:
        fx, fy, fh = (v[0] + v[2] / 2) * w, (v[1] + v[3] / 2) * h, v[3] * h
    else:
        fx, fy, fh = w / 2, h * 0.4, h * 0.3
    ch = min(h, fh / part, w * th / tw)
    cw = ch * tw / th
    x0 = int(min(max(0, fx - cw / 2), w - cw))
    y0 = int(min(max(0, fy - ch * (0.54 if box else 0.47)), h - ch))
    return couches.etalonner(cv2.resize(a[y0 : y0 + int(ch), x0 : x0 + int(cw)], (tw, th), interpolation=cv2.INTER_AREA))


class Mosaique:
    """wall of faces: each tile pops up on a beat (pas = beat duration in s); optional painted title in the centre"""

    def __init__(s, ns, cols, rows, pas=0.25, coul=IND, titre=None, part=0.34, ordre=None):
        s.ns, s.c, s.r, s.pas, s.coul, s.titre, s.part = ns, cols, rows, pas, coul, titre, part
        s.ordre = ordre or list(range(len(ns)))

    def image(s, t, d, W, H, dessous=None):
        o = np.zeros((H, W, 3), np.uint8)
        o[:] = s.coul
        g = max(4, int(H * 0.008))
        tw, th = (W - g * (s.c + 1)) // s.c, (H - g * (s.r + 1)) // s.r
        for rang, i in enumerate(s.ordre):
            u = (t - 0.05 - s.pas * rang) / 0.22
            if u <= 0 or i >= len(s.ns):
                continue
            a = _tuile(s.ns[i], tw, th, s.part)
            x0 = g + (i % s.c) * (tw + g)
            y0 = g + (i // s.c) * (th + g)
            k = min(1.0, pop(u))
            if k < 0.995:
                w2, h2 = max(2, int(tw * k)), max(2, int(th * k))
                a = cv2.resize(a, (w2, h2))
                x0 += (tw - w2) // 2
                y0 += (th - h2) // 2
            o[y0 : y0 + a.shape[0], x0 : x0 + a.shape[1]] = a
        if s.titre:
            u = (t - 0.05 - s.pas * len(s.ordre) - 0.1) / 0.3
            if u > 0:
                st = texte_st(s.titre, int(H * 0.19), MAN, NOI)
                o = cloth_motifs.poser(o, st, 0.5, 0.5, st[0].shape[0] / H * pop(u), -3, 0)
        return o


# ---------- this style registers itself in the engine: round font, soft look, cloth transitions
moteur_ = __import__("moteur")
moteur_.POLICES["gros"] = moteur_.POLICES["rond"]


@functools.lru_cache(1)
def _look():
    x = np.arange(256, dtype=np.float32) / 255
    c = x + 0.03 * x * (1 - x) * (2 * x - 1) * 2
    r_, g_, b_ = c + 0.012 * x**2 - 0.008 * (1 - x) ** 2, c + 0.003 * (1 - x) ** 2, c - 0.012 * x**2 + 0.012 * (1 - x) ** 2
    return np.stack([np.clip(k * 255 + 0.5, 0, 255).astype(np.uint8) for k in (b_, g_, r_)], 1).reshape(256, 1, 3)


@functools.lru_cache(4)
def _vig15(W, H):
    gx = np.linspace(-1, 1, 160)[None]
    gy = np.linspace(-1, 1, 90)[:, None]
    g = 1 - 0.15 * np.clip((gx**2 + gy**2) / 2, 0, 1) ** 1.5
    g = cv2.resize((g * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.merge([g] * 3)


def _finir(o, t=0.0):
    """the same look for every shot: gentle curve, slightly cool shadows, slightly warm highlights, light vignette"""
    H, W = o.shape[:2]
    return cv2.multiply(cv2.LUT(o, _look()), _vig15(W, H), scale=1 / 255)


moteur_.FINIR = _finir


def _pagne(A, B, e, genre):
    H, W = A.shape[:2]
    if genre in ("frise", "frise-"):  # a panel of cloth crosses the screen and uncovers the next shot
        from atelier.themes import cloth_motifs

        x = lisse(e)
        bw = int(W * 0.07)
        k = int(x * (W + bw)) - bw
        f = cv2.rotate(cloth_motifs.bande(H, bw, 0), cv2.ROTATE_90_CLOCKWISE)
        o = A.copy()
        if genre == "frise":
            if k > 0:
                o[:, :k] = B[:, :k]
            a0, a1 = max(0, k), min(W, k + bw)
            if a1 > a0:
                o[:, a0:a1] = f[:, a0 - k : a1 - k]
        else:
            k2 = W - k - bw
            if k2 + bw < W:
                o[:, max(0, k2 + bw) :] = B[:, max(0, k2 + bw) :]
            a0, a1 = max(0, k2), min(W, k2 + bw)
            if a1 > a0:
                o[:, a0:a1] = f[:, a0 - k2 : a1 - k2]
        return o
    if genre in ("eclair", "eclair2"):  # burst of bold colour on the accent, then the next shot
        from atelier.themes import cloth_motifs

        c = np.array(cloth_motifs.MAN if genre == "eclair" else cloth_motifs.LAG, np.float32)
        src = A if e < 0.5 else B
        a = math.sin(math.pi * e) ** 2 * 0.92
        return (src * (1 - a) + c * a).astype(np.uint8)
    if genre == "tombe":  # the next shot drops from above like a sheet being laid down, with a small bounce
        y = int(H * (1 - sort(e, 3) * (1 + 0.05 * math.sin(math.pi * e))))
        y = max(0, min(H, y))
        o = A.copy()
        if y < H:
            o[: H - y] = B[y:]
            o[max(0, H - y - 6) : H - y] = (o[max(0, H - y - 6) : H - y] * 0.5).astype(np.uint8)
        return o
    if genre == "fondu":
        return cv2.addWeighted(A, 1 - lisse(e), B, lisse(e), 0)
    if genre in ("glisse", "glisse-", "monte", "monte-"):  # whip of the camera with motion blur
        x = 0.5 - 0.5 * math.cos(math.pi * e)
        x = x**1.15
        v = math.sin(math.pi * e)
        ve = genre.startswith("monte")
        s = -1 if genre.endswith("-") else 1
        n = H if ve else W
        k = int(round(x * n))
        A, B = flou_dir(A, v * n * 0.05, ve), flou_dir(B, v * n * 0.05, ve)
        o = np.empty_like(A)
        if ve:
            if s > 0:
                o[: H - k], o[H - k :] = A[k:], B[:k]
            else:
                o[k:], o[:k] = A[: H - k], B[H - k :]
        else:
            if s > 0:
                o[:, : W - k], o[:, W - k :] = A[:, k:], B[:, :k]
            else:
                o[:, k:], o[:, :k] = A[:, : W - k], B[:, W - k :]
        return o
    if genre == "zoom":  # we go through the image
        x = lisse(e)
        return cv2.addWeighted(zoomer(A, 1 + 0.55 * x**1.6), 1 - lisse((e - 0.25) / 0.5), zoomer(B, 1.18 - 0.18 * sort(e, 3)), lisse((e - 0.25) / 0.5), 0)
    if genre == "soleil":  # warm, soft glare
        o = cv2.addWeighted(A, 1 - lisse(e), B, lisse(e), 0)
        return lumiere(o, 0.15 + 0.7 * e, 0.25, 0.75 * math.sin(math.pi * e), (90, 175, 255), 1.0)
    return B if e >= 0.5 else A
    return B if e >= 0.5 else A


for _g in ("frise", "frise-", "eclair", "eclair2", "tombe"):
    moteur_.EXTRA[_g] = (lambda g: lambda A, B, e: _pagne(A, B, e, g))(_g)
