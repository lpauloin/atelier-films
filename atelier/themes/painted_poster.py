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
Preparations (not run as python viet_b.py: called by histoire.preparer()): aligner(), peindre_plateau(), trajet_oie(), partie()."""

import cv2, numpy as np, math, functools, os, json, hashlib
from atelier import project
from atelier.core import engine
from atelier.core import photos
from atelier.maps import light_map
from atelier.core.engine import lisse, sort, D
from atelier.core.photos import coller, IDX
from atelier.compose import paste
from atelier.framing import face_guard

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
def cle(*a):
    return hashlib.md5(repr(a).encode()).hexdigest()[:12]


def doux(a, b, x):
    return lisse((x - a) / (b - a))


def elast(x, f=2.6, a=5.5):
    """0 -> 1 with a small damped bounce"""
    return 0.0 if x <= 0 else 1 - math.exp(-a * x) * math.cos(2 * math.pi * f * x)


def amorti(x, f=9.0, a=5.0):
    return 0.0 if x <= 0 else math.exp(-a * x) * math.sin(2 * math.pi * f * x)


def bezier(P, n=400):
    """smooth curve (simplified centripetal Catmull-Rom) through the points P"""
    P = np.array(P, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    o = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1 : i + 3]
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        o.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3))
    return np.vstack(o + [P[-1:]])


def visuel(nom):
    """image from visuels/; its originals are never modified"""
    return cv2.imread(f"{D}/visuels/{nom}.png")


TROUS = {
    "dessins": [
        (488, 195),
        (507, 187),
        (519, 182),
        (912, 174),
        (758, 511),
        (928, 549),
        (932, 556),
        (935, 563),
        (261, 809),
        (875, 864),
        (867, 875),
        (776, 864),
        (784, 876),
        (871, 876),
        (882, 877),
    ]
}  # {sheet: [(x, y)]}: one point in each real hole (handle, porthole, blades); any other inner white is kept (foam, smoke, tusks, bowl)
PLEINS = {
    "dessins": [
        [
            (725.0, 430.8),
            (745.0, 426.7),
            (758.3, 420.0),
            (766.7, 418.0),
            (774.2, 421.3),
            (786.7, 425.8),
            (789.2, 415.0),
            (801.7, 405.0),
            (813.3, 402.0),
            (825.0, 405.8),
            (834.2, 416.7),
            (848.3, 416.7),
            (853.3, 412.5),
            (863.3, 409.7),
            (873.3, 412.5),
            (880.0, 421.7),
            (881.7, 430.0),
            (891.7, 429.2),
            (899.2, 436.7),
            (899.2, 450.0),
            (895.0, 456.7),
            (895.8, 460.8),
            (883.7, 460.8),
            (881.7, 456.7),
            (871.7, 450.0),
            (860.0, 453.3),
            (848.3, 446.7),
            (842.5, 451.7),
            (833.3, 458.3),
            (821.7, 459.2),
            (811.7, 454.2),
            (807.5, 445.8),
            (795.0, 450.0),
            (781.7, 454.7),
            (770.0, 450.0),
            (765.0, 439.2),
            (757.5, 443.3),
            (745.0, 445.0),
            (736.7, 439.2),
            (725.0, 433.3),
        ]
    ]
}  # outlines to fill: a white area that is not closed by a line (the smoke of the locomotive)
MIROIR = {"dessins": [(892, 904, 17, 1655.4)]}  # (x, y, radius, sum of the symmetric x coordinates): the Gemini star, replaced by the opposite leg


def detourer_dessin(a, trous=(), pleins=()):
    """drawing on a white background -> (decontaminated colours, alpha). The background is the white CONNECTED TO THE BORDER, plus the designated holes; over the 3 edge pixels, opacity is measured between white and the nearest solid colour, then the mixed-in white is removed: no fringe"""
    a = a.astype(np.float32)
    mi, ma = a.min(2), a.max(2)
    w = ((mi >= 226) & (ma - mi < 24)).astype(np.uint8)
    n, l = cv2.connectedComponents(w, connectivity=4)
    ids = set(np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]])) | {l[y, x] for x, y in trous}
    ids.discard(0)
    fond = np.isin(l, list(ids))
    d = cv2.distanceTransform((~fond).astype(np.uint8), cv2.DIST_L2, 5)
    fr = d >= 3.2
    _, pr = cv2.distanceTransformWithLabels((~fr).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(fr)
    tab = np.zeros((pr.max() + 1, 3), np.float32)
    tab[pr[ys, xs]] = a[ys, xs]
    F = tab[pr]
    loc = cv2.erode(a.sum(2), np.ones((5, 5), np.uint8))
    so = np.minimum(F.sum(2), loc)  # darkest colour in the neighbourhood: the ink line
    al = np.where(fr, 1.0, np.clip((765 - a.sum(2)) / np.maximum(40, 765 - so), 0, 1))
    al = np.where(fond, np.where(al < 0.06, 0, al) * (d > -1), al).astype(np.float32)
    al[fond & (cv2.dilate((~fond).astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)] = 0
    for po in pleins:
        m = cv2.fillPoly(np.zeros(al.shape, np.uint8), [np.int32(np.array(po))], 1)
        m = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.0)
        al2 = np.maximum(al, m)
        F = np.where(m[..., None] > 0.3, a, F)
        al = al2
    C = np.where(al[..., None] > 0.02, (a - 255 * (1 - al[..., None])) / np.maximum(al[..., None], 0.02), F)
    C = np.where((al[..., None] < 0.35), F, C)
    return np.clip(C, 0, 255).astype(np.uint8), (al * 255).astype(np.uint8)


@functools.lru_cache(16)
def planche_dessins(nom, cols=3, rangs=3):
    """sheet of drawings on a white background -> [(bgr, alpha)] cropped, cleanly cut out; the grey Gemini star (AI watermark) is erased"""
    a = visuel(nom)
    H, W = a.shape[:2]
    a = a.copy()
    for x, y, r, sx in MIROIR.get(nom, ()):
        f = cv2.warpAffine(a, np.float32([[-1, 0, sx], [0, 1, 0]]), (W, H), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        m = cv2.GaussianBlur(cv2.circle(np.zeros((H, W), np.uint8), (x, y), r, 255, -1), (0, 0), 1.5).astype(np.float32)[..., None] / 255
        a = np.clip(a * (1 - m) + f * m, 0, 255).astype(np.uint8)
    C, A = detourer_dessin(a, TROUS.get(nom, ()), PLEINS.get(nom, ()))
    R = []
    for j in range(rangs):
        for i in range(cols):
            c, m = [z[j * H // rangs : (j + 1) * H // rangs, i * W // cols : (i + 1) * W // cols] for z in (C, A)]
            x, y, w, h = cv2.boundingRect((m > 24).astype(np.uint8))
            x, y = max(0, x - 2), max(0, y - 2)
            R.append((c[y : y + h + 4, x : x + w + 4].copy(), m[y : y + h + 4, x : x + w + 4].copy()))
    return R


def controle_detourage(sortie, L, decor, k=2):
    """check sheet: each (bgr, alpha) on black, on magenta and on its setting, enlarged k times"""
    h = max(a.shape[0] for a, _ in L)
    R = []
    for f in ((0, 0, 0), (255, 0, 255), None):
        l = []
        for a, m in L:
            o = np.full((h + 8, a.shape[1] + 8, 3), f or 0, np.uint8)
            o = cv2.resize(decor, (o.shape[1], o.shape[0])) if f is None else o
            l.append(coller(o, a, m, 4, 4))
        R.append(np.hstack(l))
    cv2.imwrite(sortie, cv2.resize(np.vstack(R), None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC))


def poser(o, img, al, cx, cy, h, ang=0.0, alpha=1.0):
    """pastes a drawing (bgr, alpha) centred, at height h, rotated"""
    k = h / img.shape[0]
    w = img.shape[1] * k
    d = int(math.hypot(w, h)) + 4
    M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), ang, k)
    M[0, 2] += d / 2 - img.shape[1] / 2
    M[1, 2] += d / 2 - img.shape[0] / 2
    b = cv2.warpAffine(img, M, (d, d), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(al, M, (d, d), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR)
    return coller(o, b, cv2.convertScaleAbs(m, alpha=alpha) if alpha < 1 else m, int(round(cx - d / 2)), int(round(cy - d / 2)))


@functools.lru_cache(256)
def lettrage(txt, nom, T, coul, contour=None, ep=0):
    """text -> tightly cropped (bgr, alpha); T = height in pixels; contour = colour of the outline"""
    from PIL import Image, ImageDraw

    F = engine.police(nom, T)
    b = F.getbbox(txt, stroke_width=ep)
    w, h = b[2] - b[0] + 4, b[3] - b[1] + 4
    m = Image.new("L", (w, h))
    ImageDraw.Draw(m).text((2 - b[0], 2 - b[1]), txt, font=F, fill=255, stroke_width=ep, stroke_fill=255)
    al = np.array(m)
    if ep:
        m2 = Image.new("L", (w, h))
        ImageDraw.Draw(m2).text((2 - b[0], 2 - b[1]), txt, font=F, fill=255)
        k = (np.array(m2).astype(np.float32) / 255)[..., None]
        im = np.array(contour, np.float32) * (1 - k) + np.array(coul, np.float32) * k
    else:
        im = np.full((h, w, 3), coul, np.float32)
    return im.astype(np.uint8), al


# ------------------------------------------------------------------ gouache painting (brushstrokes)
def gouache(coul, champ=None, taille=60, seed=1, var=0.09, dens=1.6):
    """flat colours (H, W, 3) -> painting: thousands of brushstrokes oriented by `champ` (angle in radians, H x W), slightly varied colours"""
    H, W = coul.shape[:2]
    r = np.random.default_rng(seed)
    o = coul.astype(np.float32).copy()
    for k, op in ((1.0, 0.85), (0.45, 0.7)):
        L = taille * k
        n = int(dens * H * W / (L * L * 0.55))
        X = r.uniform(0, W, n)
        Y = r.uniform(0, H, n)
        for x, y in zip(X, Y):
            xi, yi = int(x), int(y)
            a = (champ[yi, xi] if champ is not None else 0) + r.normal(0, 0.22)
            c = coul[yi, xi].astype(np.float32)
            c = c * (1 + r.normal(0, var)) + r.normal(0, 5, 3)
            l = L * r.uniform(0.6, 1.5)
            e = max(2, int(L * r.uniform(0.12, 0.30)))
            dx, dy = math.cos(a) * l / 2, math.sin(a) * l / 2
            p = tuple(float(v) for v in np.clip(c, 0, 255))
            q = (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy))
            x0, x1, y0, y1 = (
                max(0, min(q[0][0], q[1][0]) - e),
                min(W, max(q[0][0], q[1][0]) + e + 1),
                max(0, min(q[0][1], q[1][1]) - e),
                min(H, max(q[0][1], q[1][1]) + e + 1),
            )
            if x1 <= x0 or y1 <= y0:
                continue
            z = o[y0:y1, x0:x1]
            t = z.copy()
            off = np.array([x0, y0])
            cv2.line(t, tuple(int(v) for v in np.array(q[0]) - off), tuple(int(v) for v in np.array(q[1]) - off), p, e, cv2.LINE_AA)
            f = op * (0.55 + 0.45 * r.random())
            o[y0:y1, x0:x1] = z * (1 - f) + t * f
    g = r.normal(0, 1, (H, W)).astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.1) * 7
    return np.clip(o + g[..., None], 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ game of the goose on the real map
def trajet_oie(etapes, cases=63, proj=None):
    """etapes = [(name, (lat, lon), [(lat, lon) waypoints before reaching it…], station offset in pixels or None), …]; proj(lat, lon) -> pixels
    -> dict(centres [squares x 2], angles, stations {stop rank: square}, courbe (curve)): `cases` squares at equal spacing along the real route, each stop falling on a square"""
    L = []
    for (n0, a, _), (n1, b, via) in zip(etapes[:-1], etapes[1:]):
        L.append(bezier([proj(*p) for p in [a, *via, b]], 160))
    lon = np.array([np.hypot(*np.diff(c, axis=0).T).sum() for c in L])
    N = np.maximum(1, np.floor(lon / lon.sum() * (cases - 1))).astype(int)
    while N.sum() < cases - 1:
        N[int(np.argmax(lon / N))] += 1
    while N.sum() > cases - 1:
        N[int(np.argmin(np.where(N > 1, lon / N, 9e9)))] -= 1
    C, A, S = [L[0][0]], [0.0], {0: 0}
    for i, (c, n) in enumerate(zip(L, N)):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        for k in range(1, n + 1):
            u = s[-1] * k / n
            p = np.array([np.interp(u, s, c[:, j]) for j in (0, 1)])
            q = np.array([np.interp(max(0, u - 6), s, c[:, j]) for j in (0, 1)])
            C.append(p)
            A.append(math.atan2(*(p - q)[::-1]))
        S[i + 1] = len(C) - 1
    return dict(centres=np.array(C), angles=np.array(A), stations=S, courbe=L, longueurs=lon / N)


def projection(lat, lon, ppd, W, H):
    """simple projection centred on (lat, lon), ppd pixels per degree of latitude"""
    k = math.cos(math.radians(lat))
    return lambda a, b: ((b - lon) * k * ppd + W / 2, H / 2 - (a - lat) * ppd)


def peindre_plateau(sortie, etapes, stations, centre, ppd, W=3200, H=2000, cases=63, large=74, noms=(), decor=(), bord=None, dessins="dessins", seed=4):
    """paints the board and writes <sortie>_vif.png (squares in colour), _pale.png (squares still to come, pale), _rang.png (rank of each square, 16 bits) and <sortie>.json (centres of the squares).
    stations = {stop rank: (Vietnamese name, French name or "", drawing (rank in the sheet) or None, (dx, dy) of the name, radius)}; decor = [(drawing, (lat, lon), height, angle)]; bord = visual the rays of the border come from"""
    P = projection(*centre, ppd, W, H)
    T = trajet_oie(etapes, cases, P)
    m = np.zeros((H, W), np.uint8)
    dl = H / ppd / 2 + 0.3
    dn = W / ppd / 2 + 0.3
    for r in light_map._anneaux(centre[0] - dl, centre[0] + dl, centre[1] - dn, centre[1] + dn):
        q = np.array([P(a, b) for b, a in r])
        cv2.fillPoly(m, [np.int32(np.clip(q, -4 * W, 5 * W) * 8)], 255, cv2.LINE_AA, 3)
    M = cv2.GaussianBlur(m, (0, 0), 1.2).astype(np.float32) / 255
    dm = cv2.distanceTransform(255 - cv2.threshold(m, 127, 255, 0)[1], cv2.DIST_L2, 5)
    dt = cv2.distanceTransform(cv2.threshold(m, 127, 255, 0)[1], cv2.DIST_L2, 5)
    sd = cv2.GaussianBlur(dt - dm, (0, 0), 26)
    gx, gy = cv2.Sobel(sd, cv2.CV_32F, 1, 0, ksize=5), cv2.Sobel(sd, cv2.CV_32F, 0, 1, ksize=5)
    ch = np.arctan2(gx, -gy)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mer = np.stack([np.interp(dm, [0, 70, 260, 900], z) for z in ((196, 178, 160, 142), (206, 180, 156, 136), (140, 108, 82, 66))], -1)
    lat = centre[0] - (yy - H / 2) / ppd
    k = np.clip((lat - 10.6) / 1.4, 0, 1)[..., None]
    bas = np.array((150, 214, 214), np.float32)
    haut = np.array((128, 190, 236), np.float32)
    ter = bas * (1 - k) + haut * k
    ter *= (1 - 0.10 * np.exp(-((dt / 30) ** 2)))[..., None]
    o = np.where(M[..., None] > 0.5, ter, mer).astype(np.uint8)
    o = gouache(o, ch, 88, seed, 0.06)
    o = np.clip(o.astype(np.float32), 0, 255)
    k = M[..., None]
    e = np.clip(1 - np.abs(dt - dm) / 4.5, 0, 1)[..., None]
    o = o * (1 - e * 0.85) + np.array(BRUN, np.float32) * e * 0.85
    e = (np.clip(1 - np.abs(dm - 26) / 5, 0, 1) * 0.55 + np.clip(1 - np.abs(dm - 58) / 4, 0, 1) * 0.3)[..., None]
    o = o * (1 - e) + np.array(CREME, np.float32) * e
    o = o.astype(np.uint8)
    G = planche_dessins(dessins)
    for i, (la, lo), h, ang in decor:
        x, y = P(la, lo)
        poser(o, *G[i], x, y, h, ang)
    if bord is not None:  # border: the painted rays of the poster, then a thin rule
        b = 92
        R = cv2.resize(visuel(bord), (W, H), interpolation=cv2.INTER_CUBIC)
        z = visuel(bord)
        c = z[20:200, 60:1284]
        hb = cv2.resize(c, (W, int(W * 180 / 1224)), interpolation=cv2.INTER_CUBIC)
        F = o.copy()
        F[:b] = hb[60 : 60 + b]
        F[-b:] = hb[60 : 60 + b][::-1, ::-1]
        v = cv2.resize(cv2.rotate(hb, cv2.ROTATE_90_CLOCKWISE), (hb.shape[0], H))
        yy = np.arange(H)[:, None]
        xx = np.arange(b)[None]
        g = ((xx < yy) & (xx < H - yy))[..., None]
        F[:, :b] = np.where(g, v[:, 60 : 60 + b], F[:, :b])
        F[:, -b:] = np.where(g[:, ::-1], v[:, 60 : 60 + b][:, ::-1], F[:, -b:])  # mitred corners
        g = np.zeros((H, W), np.uint8)
        cv2.rectangle(g, (b, b), (W - b, H - b), 255, -1)
        o = np.where(g[..., None] > 0, o, F)
        cv2.rectangle(o, (b, b), (W - b, H - b), CREME, 12, cv2.LINE_AA)
        cv2.rectangle(o, (b + 10, b + 10), (W - b - 10, H - b - 10), BRUN, 4, cv2.LINE_AA)
        cv2.rectangle(o, (b - 10, b - 10), (W - b + 10, H - b + 10), BRUN, 4, cv2.LINE_AA)
    C, A, S = T["centres"], T["angles"], T["stations"]
    st = {S[i]: v for i, v in stations.items()}
    rang = np.zeros((H, W), np.uint16)
    vif, pale = o.copy(), o.copy()
    T5 = [ROUGE, JAUNE, TURQ, CREME, ORANGE]
    ruban = np.zeros((H, W), np.uint8)
    for c in T["courbe"]:
        cv2.polylines(ruban, [np.int32(c * 8)], False, 255, large + 16, cv2.LINE_AA, 3)
    sh = cv2.GaussianBlur(np.roll(ruban, (10, 7), (0, 1)), (0, 0), 9).astype(np.float32)[..., None] / 255 * 0.45
    vif = (vif * (1 - sh)).astype(np.uint8)
    pale = vif.copy()
    for z in (vif, pale):
        coller(z, np.full_like(z, BRUN), ruban, 0, 0)
    k0 = 0
    full = np.concatenate(T["courbe"])
    for i, c in enumerate(T["courbe"]):  # the squares: the ribbon cut perpendicularly
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
        n = S[i + 1] - S[i]
        sp = s[-1] / n
        tg = np.gradient(c, axis=0)
        tg /= np.hypot(*tg.T)[:, None] + 1e-9
        no = np.c_[-tg[:, 1], tg[:, 0]]
        for k in range(1, n):
            q = S[i] + k
            j = np.where((s >= sp * (k - 0.5) + 3) & (s <= sp * (k + 0.5) - 3))[0]
            if len(j) < 2:
                continue
            po = np.int32(np.vstack([c[j] + no[j] * large / 2, (c[j] - no[j] * large / 2)[::-1]]) * 8)
            co = T5[q % 5]
            cv2.fillPoly(vif, [po], co, cv2.LINE_AA, 3)
            cv2.fillPoly(pale, [po], tuple(int(0.30 * a + 0.70 * b) for a, b in zip(co, (205, 222, 230))), cv2.LINE_AA, 3)
            cv2.fillPoly(rang, [np.int32(po / 8)], q + 1)
            t, al = lettrage(str(q + 1), "titre", 46, CREME if co in (ROUGE, TURQ) else BRUN)
            poser(vif, t, al, *C[q], t.shape[0] - 4)
            t, al = lettrage(str(q + 1), "titre", 46, (110, 120, 140))
            poser(pale, t, al, *C[q], t.shape[0] - 4)
    r = np.random.default_rng(seed)  # a little texture on the squares
    gr = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.2) * 16
    vif = np.clip(vif + (gr * (ruban > 0))[..., None], 0, 255).astype(np.uint8)
    pale = np.clip(pale + (gr * (ruban > 0))[..., None], 0, 255).astype(np.uint8)
    for i, (vn, fr, de, (dx, dy), ray) in stations.items():
        q = S[i]
        x, y = [int(v) for v in C[q]]
        first = [j for j in stations if np.hypot(*(C[S[j]] - C[q])) < 5][0] == i
        for z, viv in ((vif, True), (pale, False)):
            if first:
                cv2.circle(z, (x, y), ray + 9, BRUN, -1, cv2.LINE_AA)
                cv2.circle(z, (x, y), ray + 4, ROUGE if viv else (170, 190, 214), -1, cv2.LINE_AA)
                cv2.circle(z, (x, y), ray - 7, CREME, -1, cv2.LINE_AA)
            if first and de is not None:
                poser(z, *G[de], x, y, ray * 1.55 * min(1, G[de][0].shape[0] / G[de][0].shape[1])) if isinstance(de, int) else de(z, x, y, ray)
            if vn:
                t, al = lettrage(vn, "titre", 82, NUIT, CREME, 9)
                poser(z, t, al, x + dx, y + dy, t.shape[0])
        cv2.circle(rang, (x, y), ray + 9, 0, -1)
    for txt, (la, lo), h, co, ang in noms:
        x, y = P(la, lo)
        t, al = lettrage(txt, "titre", h, co)
        [poser(z, t, al, x, y, t.shape[0], ang, 0.8) for z in (vif, pale)]
    # rank of the medallions: the square of the first visit
    for i in stations:
        q = S[i]
        first = [j for j in stations if np.hypot(*(C[S[j]] - C[q])) < 5][0] == i
        first and cv2.circle(rang, tuple(int(v) for v in C[q]), stations[i][4] + 9, q + 1, -1)
    cv2.imwrite(sortie + "_vif.png", vif)
    cv2.imwrite(sortie + "_pale.png", pale)
    cv2.imwrite(sortie + "_rang.png", (rang.astype(np.uint32) * 900).astype(np.uint16))
    json.dump(dict(W=W, H=H, centres=C.tolist(), stations={str(k): int(v) for k, v in S.items()}), open(sortie + ".json", "w"))
    return T


def _q(ax, an):
    ax = np.array(ax, float)
    ax /= np.linalg.norm(ax)
    return np.r_[math.cos(an / 2), ax * math.sin(an / 2)]


def _qm(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y, w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


AXE = {1: (0, 0, 1), 6: (0, 0, -1), 2: (0, 1, 0), 5: (0, -1, 0), 3: (1, 0, 0), 4: (-1, 0, 0)}


def partie(sortie, plateau, coups, duree, pas, de=None, depart=0, pions=3, joie=0.0, fps=30):
    """one game, frame by frame -> <sortie>.json for board_game.py. coups = [(starting beat, arrival square, squares per jump, beats per jump)]; de (the die) = (beat of the throw, value, (x, y) where it lands); depart = starting square; joie = beat at which the pawns jump on the spot.
    The pawns follow one another one jump apart and bunch up at the stops. The beats fall exactly on the music (montage starts the view .25 s earlier)."""
    J = json.load(open(plateau + ".json"))
    C = np.array(J["centres"])
    n = int(math.ceil((duree * pas + 0.9) * fps))
    stat = set(J["stations"].values())
    serre = [(-34, 22), (34, 22), (0, -30), (40, -30), (-40, -30)]

    def ou(j, c):
        p = C[c] + (np.array(serre[j]) if c in stat and any(np.hypot(*(C[c] - C[s])) < 5 for s in stat) else 0)
        return p

    H = [[] for _ in range(pions)]
    c = depart  # jumps of each pawn: (t0, t1, square a, square b)
    for t0, arr, enj, ts in coups:
        k = 0
        while c < arr:
            d = min(arr, c + enj)
            for j in range(pions):
                H[j].append((t0 + (k + j) * ts, t0 + (k + j + 1) * ts, c, d))
            c = d
            k += 1
    PI, DE, RG = [], [], []
    for f in range(n):
        t = (f / fps - AVANT) / pas
        L = []
        rg = depart
        for j in range(pions):
            pos, z, pe, cap, ec = ou(j, depart), 0.0, 0.0, 0.0, 1.0
            for a, b, x, y in H[j]:
                if t >= b:
                    pos = ou(j, y)
                    at = t - b
                    ec = 1 - 0.22 * math.exp(-9 * at) * math.cos(14 * at) if at < 0.8 else 1.0
                elif t > a:
                    u = (t - a) / (b - a)
                    v = lisse(u)
                    p, q = ou(j, x), ou(j, y)
                    pos = p + (q - p) * v
                    h = 0.32 + 0.0022 * np.hypot(*(q - p))
                    z = 4 * h * u * (1 - u)
                    ec = 1 + 0.16 * math.sin(math.pi * u)
                    pe = 0.0
                    cap = 0
                if j == 0 and t >= b - 0.12:
                    rg = max(rg, y)
                if t < b:
                    break
            if joie and t > joie:
                u = (t - joie + j / 3) % 1
                z = 0.75 * 4 * u * (1 - u)
                ec = 1 + 0.1 * math.sin(math.pi * u)
            L.append([float(pos[0]), float(pos[1]), z, pe, cap, ec])
        PI.append(L)
        RG.append(int(rg) + 1)
        if de is None:
            DE.append(None)
            continue
        t0, val, (dx, dy) = de
        u = (t - t0) / 3.4
        if u <= 0:
            DE.append(None)
            continue
        s = 1 - (1 - min(1, u)) ** 2.6
        Q = 9
        an = Q * math.pi / 2 * s
        cote = 0.62
        x = dx + (Q * cote * 200) * (1 - s) * 0.97
        y = dy - (Q * cote * 200) * (1 - s) * 0.24
        z = cote / 2 * (abs(math.cos(an)) + abs(math.sin(an))) + max(0, 0.9 * (1 - u * 2.2)) * abs(math.sin(u * 14))
        nz = np.array(AXE[val], float)
        ax = np.cross(nz, (0, 0, 1))  # the wanted value ends up on top
        q0 = _q(ax, math.pi / 2) if np.linalg.norm(ax) > 0.5 else (np.array([1.0, 0, 0, 0]) if nz[2] > 0 else _q((1, 0, 0), math.pi))
        q = _qm(_q((0, 0, 1), 0.30 * s + 0.1), _qm(_q((0, 1, 0), -(an - Q * math.pi / 2)), q0))
        DE.append([float(x), float(y), float(z), *map(float, q)])
    json.dump(dict(plateau=plateau, W=J["W"], H=J["H"], n=n, pions=PI, de=DE, rang=RG), open(sortie + ".json", "w"))
    return n


# ------------------------------------------------------------------ photos: light and framing
ANCRES = {}  # {name: (cx, cy)}: forced framing, when the detection missed some faces
REGL = {}  # {name: (gamma, saturation, (blue, green, red))}: gentle adjustment photo by photo, light only
ALERTES = face_guard.registry("viet_b")  # faces too close to an edge, filled in during trial renders
# every face whole, with its hair; nothing asked above a window that already starts at the top of the photo, no tolerance at the chin
VISAGES = face_guard.Profile(top=0.22, min_area=0.0008, strict_area=True, tol=(0.004, 0.01, 0.004, 0), outside=None, top_free=0.004)


def regler(a, n):
    if n not in REGL:
        return a
    g, s, c = REGL[n]
    f = np.clip(a.astype(np.float32) / 255 * np.array(c, np.float32), 0, 1) ** g
    m = f.mean(2, keepdims=True)
    return (np.clip(m + (f - m) * s, 0, 1) * 255).astype(np.uint8)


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
    v = IDX.get(n, {}).get("visages") or []
    fw, fh = min(1, W / H / (w / h)), min(1, (w / h) / (W / H))
    if not v:
        x, y, bw, bh = photos.sujet(n)
        return x + bw / 2, y + bh / 2, 1.12
    hm, wm = max(b[3] for b in v), max(b[2] for b in v)
    x0, y0, x1, y1 = (
        min(b[0] for b in v) - 0.4 * wm,
        max(0, min(b[1] for b in v) - 0.7 * hm),
        max(b[0] + b[2] for b in v) + 0.4 * wm,
        max(b[1] + b[3] for b in v) + 0.35 * hm,
    )
    z = max(1.0, min(fh / max(0.05, y1 - y0), fw / max(0.05, x1 - x0)))
    return (x0 + x1) / 2, max((y0 + y1) / 2, min(y0 + fh / 2 - 0.04, (y0 + y1) / 2 + fh * 0.16)), z


def plein(a, W, H, cx=0.5, cy=0.5, z=1.0, n=None):
    if n:
        h, w = a.shape[:2]
        S = max(W / w, H / h) * z
        fw, fh = W / S / w, H / S / h
        x0, y0 = min(max(cx - fw / 2, 0), 1 - fw), min(max(cy - fh / 2, 0), 1 - fh)
        for b, _ in face_guard.cut_faces(n, (x0, y0, x0 + fw, y0 + fh), VISAGES):
            ALERTES.add((n, tuple(round(v, 2) for v in b)))
    return photos.vue(a, W, H, cx, cy, z)


# ------------------------------------------------------------------ painted settings
@functools.lru_cache(8)
def _soleil(C, tons, nb, seed):
    f = f"{CACHE}/soleil_{cle(C, tons, nb, seed)}.png"
    if os.path.exists(f):
        return cv2.imread(f)
    y, x = np.mgrid[0:C, 0:C].astype(np.float32) - C / 2
    a = np.arctan2(y, x)
    k = np.floor((a / (2 * np.pi) + 0.5) * nb).astype(int) % nb
    T = np.array([tons[i % len(tons)] for i in range(nb)], np.uint8)[k]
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


def carte(o, a, cx, cy, ang=0.0, k=1.0, ombre=0.45):
    """lays down a rotated rectangular image, with its shadow"""
    h, w = a.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k)
    M[0, 2] += cx - w / 2
    M[1, 2] += cy - h / 2
    if ombre:
        ombre_portee(o, M, w, h, ombre)
    return paste.paste_print(o, a, M, border=cv2.BORDER_REPLICATE)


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
    s = cv2.GaussianBlur(cv2.copyMakeBorder(m, 12, 12, 12, 12, cv2.BORDER_CONSTANT), (0, 0), 0.010 * H)
    coller(o, np.zeros((*s.shape, 3), np.uint8), cv2.convertScaleAbs(s, alpha=0.5), int(x) - 8, int(y) - 5)
    return coller(o, a, m, int(x), int(y))


def suite(plans, vn, fr, jour, mois="mai", coin="bg", debut=0.35, coins=None):
    """the same ticket laid over several consecutive shots; returns the shots"""
    for p in plans:

        def f(o, t, re, p=p, av=p.dessus):
            o = av(o, t, re) if av else o
            T = p.t0 + t
            return billet(o, vn, fr, jour, mois, T - plans[0].t0 - debut, plans[-1].t1 - T - 0.12, coin)

        p.dessus = f
    return plans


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
class Plein:
    """full-frame photo that moves forward slowly; z = (start, end), ancre = (cx, cy), pan = ((x0, y0), (x1, y1))"""

    def __init__(s, n, z=(1.0, 1.05), ancre=None, pan=None):
        s.n, s.ns, s.z, s.ancre, s.pan = n, [n], z, ancre, pan

    def image(s, t, d, W, H, dessous=None):
        a = ph(s.n, LL(W))
        u = min(1.0, t / max(d, 0.1))
        cx, cy, zm = cadrage(s.n, a.shape[1], a.shape[0], W, H, s.ancre)
        if s.pan:
            cx, cy = (s.pan[0][i] + (s.pan[1][i] - s.pan[0][i]) * lisse(u) for i in (0, 1))
            zm = 9
        return plein(a, W, H, cx, cy, max(1.0, min(s.z[0] + (s.z[1] - s.z[0]) * u, zm)), s.n)


class Debout:
    """vertical photos shown whole on the painted rays; they arrive one by one, on the beats (tous = beats between two of them)"""

    def __init__(s, ns, pas, tous=1, hauteur=0.88, seed=2, angs=(-2.4, 1.8, -1.4, 2.2), tons=(ROUGE, JAUNE, TURQ, CREME, ORANGE)):
        s.ns, s.pas, s.tous, s.hh, s.seed, s.angs, s.tons = list(ns), pas, tous, hauteur, seed, angs, tons

    def image(s, t, d, W, H, dessous=None):
        o = soleil(W, H, t, s.tons, seed=s.seed)
        T = [tirage(n, int(s.hh * H)) for n in s.ns]
        tot = sum(a.shape[1] for a in T)
        g = max(0.012 * W, min(0.035 * W, (W * 0.97 - tot) / max(1, len(T))))
        k = min(1, W * 0.96 / (tot + g * (len(T) - 1)))
        x = W / 2 - (tot + g * (len(T) - 1)) * k / 2
        b = (t - AVANT) / s.pas
        for i, a in enumerate(T):
            e = 1.0 if i == 0 else sort((b - i * s.tous) * s.pas / 0.32 + 0.35, 3)
            if e > 0:
                carte(o, a, x + a.shape[1] * k / 2, H * (0.5 + (1 - e) * (1.1 if i % 2 else -1.1)), s.angs[i % 4] * (1 if len(T) > 1 else 0.5) + (1 - e) * 9, k)
            x += (a.shape[1] + g) * k
        return o


# ------------------------------------------------------------------ living photos
def aligner(ns, L=1920, forts=None, seuil=20, tout=False, garde=0.0012):
    """registers the poses of one scene onto the first, to the pixel (SIFT points + MAGSAC homography), evens out the light, then keeps from each pose ONLY what moved: the background is that of the first pose, it cannot jitter.
    forts = polygons (fractions) always taken from the pose; tout = whole pose (background included) -> list of files; mean error printed"""
    F = [f"{CACHE}/viv_{cle(3, tuple(ns), L, forts, seuil, tout, garde, REGL.get(ns[0]))}_{i}.png" for i in range(len(ns))]
    if all(os.path.exists(f) for f in F):
        return F
    A = [ph(n, L) for n in ns]
    h, w = A[0].shape[:2]
    sf = cv2.SIFT_create(9000)
    gr = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)
    k0, d0 = sf.detectAndCompute(gr(A[0]), None)
    cv2.imwrite(F[0], A[0])
    f0 = A[0].astype(np.float32)
    infos = []
    for f, n, a in zip(F[1:], ns[1:], A[1:]):
        k1, d1 = sf.detectAndCompute(gr(a), None)
        m = [x for x, y in cv2.BFMatcher().knnMatch(d1, d0, k=2) if x.distance < 0.72 * y.distance]
        p = np.float32([k1[x.queryIdx].pt for x in m])
        q = np.float32([k0[x.trainIdx].pt for x in m])
        M, ok = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 2.0)
        ok = ok.ravel() > 0
        infos.append((n, int(ok.sum()), round(float(np.hypot(*(cv2.perspectiveTransform(p[ok][:, None], M)[:, 0] - q[ok]).T).mean()), 2)))
        b = cv2.warpPerspective(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        va = cv2.erode(cv2.warpPerspective(np.full(a.shape[:2], 255, np.uint8), M, (w, h)), np.ones((9, 9), np.uint8))
        df = np.abs(cv2.GaussianBlur(b, (0, 0), 3) - cv2.GaussianBlur(f0, (0, 0), 3)).mean(2)
        c = (df < np.percentile(df[va > 0], 60)) & (va > 0)
        g = np.median(f0[c], 0) / np.maximum(1, np.median(b[c], 0))
        b = np.clip(b * np.clip(g, 0.7, 1.4), 0, 255)
        if tout:
            ma = va.astype(np.float32) / 255
        else:
            e = max(3, w // 400)
            df = np.abs(cv2.GaussianBlur(b, (0, 0), e * 0.7) - cv2.GaussianBlur(f0, (0, 0), e * 0.7)).max(2)
            x = ((df > seuil) & (va > 0)).astype(np.uint8)
            x = cv2.morphologyEx(x, cv2.MORPH_OPEN, np.ones((e, e), np.uint8))
            x = cv2.morphologyEx(x, cv2.MORPH_CLOSE, cv2.getStructuringElement(2, (e * 9, e * 9)))
            nb, lab, st, _ = cv2.connectedComponentsWithStats(x, 8)
            bon = st[:, 4] > garde * w * h
            bon[0] = False
            x = bon[lab].astype(np.uint8)
            cn, _ = cv2.findContours(x, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            x = cv2.drawContours(np.zeros_like(x), cn, -1, 1, -1)
            for po in forts or ():
                cv2.fillPoly(x, [np.int32(np.array(po) * [w, h])], 1)
            x = cv2.dilate(x, cv2.getStructuringElement(2, (e * 5, e * 5)))
            q = max(1, w // 480)
            lib = cv2.resize(((x == 0) & (va > 0)).astype(np.float32), (w // q, h // q), interpolation=cv2.INTER_AREA)[..., None]
            fl = lambda z: cv2.GaussianBlur(cv2.resize(z, (w // q, h // q), interpolation=cv2.INTER_AREA) * lib, (0, 0), 22).reshape(h // q, w // q, 3) + 1e-3
            g = cv2.resize(np.clip(fl(f0).sum(2) / fl(b).sum(2), 0.8, 1.25).astype(np.float32), (w, h))
            r = np.exp(-((cv2.distanceTransform(x, cv2.DIST_L2, 5) / (w * 0.022)) ** 2))
            b = np.clip(
                b * (1 + (g - 1) * r)[..., None], 0, 255
            )  # mist, a cloud: the light of the pose follows that of the background all around, otherwise the seam shows; near the edge only, the people keep their real light
            ma = cv2.GaussianBlur(x.astype(np.float32), (0, 0), e * 1.1) * (va / 255.0)
        cv2.imwrite(f, np.clip(f0 * (1 - ma[..., None]) + b * ma[..., None], 0, 255).astype(np.uint8))
    print("poses recalées", ns[0], infos, "(points gardés, écart moyen en pixels)", flush=True)
    return F


@functools.lru_cache(12)
def _lire(f):
    return cv2.imread(f)


class Vivante:
    """living photo: `ns` registered poses, `gamme` = pose to show at each step of `par` beats (back and forth by default). The background stays still."""

    def __init__(s, ns, pas, gamme=None, par=1, z=(1.0, 1.05), ancre=None, entier=False, **k):
        s.ns, s.pas, s.par, s.z, s.ancre, s.entier, s.k = list(ns), pas, par, z, ancre, entier, k
        n = len(s.ns)
        s.gamme = list(gamme) if gamme else list(range(n)) + list(range(n - 2, 0, -1))

    def pose(s, t):
        return s.gamme[int(max(0, math.floor((t - AVANT + 0.02) / s.pas / s.par))) % len(s.gamme)]

    def image(s, t, d, W, H, dessous=None):
        F = aligner(s.ns, max(1920, LL(W)), **s.k)
        a = _lire(F[s.pose(t)])
        u = min(1.0, t / max(d, 0.1))
        z = s.z[0] + (s.z[1] - s.z[0]) * u
        if s.entier:
            o = soleil(W, H, t)
            hp = int(0.92 * H)
            q = cv2.resize(a, (round(a.shape[1] * hp / a.shape[0]), hp), interpolation=cv2.INTER_AREA)
            b = int(0.016 * H)
            return carte(o, cv2.copyMakeBorder(q, b, b, b, b, cv2.BORDER_CONSTANT, value=CREME), W / 2, H / 2, 0)
        cx, cy, zm = cadrage(s.ns[0], a.shape[1], a.shape[0], W, H, s.ancre)
        return plein(a, W, H, cx, cy, max(1.0, min(z, zm)), s.ns[0])


# ------------------------------------------------------------------ transitions
def saute(A, B, e):
    """reel change: the film slips out of the gate, runs upwards with the black bar between two frames, then locks back in with a small bounce"""
    H, W = A.shape[:2]
    g = int(0.05 * H)
    x = 1 - math.exp(-6 * e) * math.cos(9 * e) if e < 1 else 1.0
    y = int(np.clip(x, 0, 1.06) * (H + g))
    T = np.vstack([A, np.zeros((g, W, 3), np.uint8), B, np.zeros((g, W, 3), np.uint8), B[: H // 8]])
    o = T[y : y + H]
    v = int(0.10 * H * max(0, 1 - e * 1.6))
    return cv2.blur(o, (1, v | 1)) if v > 2 else o.copy()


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
    H, W = A.shape[:2]
    f = 0.42
    h = int(0.15 * H)
    b = _latte(W, h)
    u = min(1, e / f) ** 2.2
    v = lisse((e - f) / (1 - f)) if e > f else 0
    o = (A if e < f else B).copy()
    if e >= f:
        q = int(0.02 * H * amorti((e - f) * 1.2, 5, 6))
        o = np.roll(o, q, 0) if q else o
    for si in (-1, 1):  # top then bottom: hinge on the left
        an = -si * ((1 - u) * 34 if e < f else v * 46)
        M = cv2.getRotationMatrix2D((0, h / 2), -an, 1)
        M[0, 2] -= 0.1 * W
        M[1, 2] += H / 2 + si * h / 2 - h / 2
        paste.paste_print(o, b, M)
    return o


def _bave(H, seed=3):
    r = np.random.default_rng(seed)
    x = np.interp(np.arange(H), np.linspace(0, H, 26), r.uniform(0, 1, 26))
    return (
        cv2.GaussianBlur(x.astype(np.float32)[:, None], (1, 61), 14)[:, 0]
        + cv2.GaussianBlur(r.uniform(0, 0.22, H).astype(np.float32)[:, None], (1, 7), 0)[:, 0]
    )


def brosse(A, B, e):
    """the poster painter: a big brushstroke (three colours) crosses the screen and leaves the new image"""
    H, W = A.shape[:2]
    X = np.arange(W)[None].astype(np.float32)
    o = A.copy()
    f = (lisse(e) * 1.62 - 0.1) * W
    for i, c in enumerate((JAUNE, ROUGE, TURQ, None)):
        l = (f - i * 0.15 * W + _bave(H, 3 + i) * 0.10 * W)[:, None]
        m = (np.clip((l - X) / 3, 0, 1) * 255).astype(np.uint8)
        coller(o, B if c is None else _aplat(W, H, c, 11 + i), m, 0, 0)
    return o


engine.EXTRA.update(saute=saute, clap=clap, brosse=brosse)


# ------------------------------------------------------------------ the cinema hall
def battement(t, pas):
    return (t - AVANT) / pas


class Salle:
    """the real red hall. ecran (screen), rideau (curtain) = (x0, y0, x1, y1) as fractions of the photo; contenu = projected view. Timings (in beats): noir = the lights go down (a, b), ouvre = the curtain parts, avance = tracking move up to the screen at full frame.
    sens = -1: everything in reverse (we pull back from the screen, the curtain closes, the lights come back); sur(o, b): drawing on top"""

    def __init__(s, n, contenu, pas, ecran, rideau, noir=(1, 4), ouvre=(4, 7), avance=(6, 12), sens=1, sur=None, decal=0.0):
        s.n, s.ns, s.c, s.pas, s.e, s.r, s.noir, s.ouvre, s.avance, s.sens, s.sur, s.decal = (
            n,
            [n],
            contenu,
            pas,
            ecran,
            rideau,
            noir,
            ouvre,
            avance,
            sens,
            sur,
            decal,
        )

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        f = lambda z: doux(z[0], z[1], b) if s.sens > 0 else 1 - doux(z[0], z[1], b)
        nuit, ouv, av = f(s.noir), f(s.ouvre), f(s.avance)
        L = int(W * 3.1)
        a = ph(s.n, L)
        h, w = a.shape[:2]
        x0, y0, x1, y1 = s.e
        ew = x1 - x0
        fw0 = 1.0
        fw = math.exp(math.log(fw0) * (1 - av) + math.log(ew * 0.999) * av)
        fh = fw * w * H / W / h
        k = (fw0 - fw) / (fw0 - ew)
        cx = 0.5 * (1 - k) + (x0 + x1) / 2 * k
        cy = 0.47 * (1 - k) + (y0 + y1) / 2 * k
        X0, Y0 = cx - fw / 2, cy - fh / 2
        Y0 = max(0, min(1 - fh, Y0))
        M = np.float32([[W / fw / w, 0, -X0 * W / fw], [0, H / fh / h, -Y0 * H / fh]])
        S = lambda x, y: (x * w * M[0, 0] + M[0, 2], y * h * M[1, 1] + M[1, 2])
        im = s.c.image(t - s.decal, d, W, H) if ouv > 0 else None
        if av > 0.999 and im is not None:
            return s.sur(im, b) if s.sur else im
        o = cv2.warpAffine(a, M, (W, H), flags=cv2.INTER_AREA if M[0, 0] < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        dim = 1 - 0.80 * nuit
        o *= np.array([dim * (1 + 0.10 * nuit), dim, dim * (1 - 0.06 * nuit)], np.float32)
        p, q = S(x0, y0), S(x1, y1)
        lum = 0.0
        if im is not None:
            moy = im.reshape(-1, 3).mean(0) / 255
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            d2 = ((xx - (p[0] + q[0]) / 2) / (q[0] - p[0])) ** 2 + ((yy - (p[1] + q[1]) / 2) / (q[1] - p[1])) ** 2
            lum = nuit * ouv
            o *= 1 + (lum * 1.5 * moy)[None, None] * np.exp(-d2 / 3.2)[..., None]  # the screen lights up the hall
        o = np.clip(o, 0, 255).astype(np.uint8)
        if ouv > 0:
            xa, ya, xb, yb = [int(round(v)) for v in (*p, *q)]
            rx0, ry0 = S(s.r[0], s.r[1])
            rx1, ry1 = S(s.r[2], s.r[3])
            rx0, ry0, rx1, ry1 = [int(round(v)) for v in (rx0, ry0, rx1, ry1)]
            e = np.full((max(1, yb - ya), max(1, xb - xa), 3), 0, np.uint8)
            e[:] = cv2.resize(im, (e.shape[1], e.shape[0]), interpolation=cv2.INTER_AREA)
            Z = cv2.copyMakeBorder(o, 0, 0, 0, 0, cv2.BORDER_CONSTANT)
            ri = photos.photo(s.n, L)[int(s.r[1] * h) : int(s.r[3] * h), int(s.r[0] * w) : int(s.r[2] * w)]
            fond = np.zeros((ry1 - ry0, rx1 - rx0, 3), np.uint8)
            coller(o, fond, np.full(fond.shape[:2], 255, np.uint8), rx0, ry0)
            coller(o, e, np.full(e.shape[:2], 255, np.uint8), xa, ya)
            mi = (rx0 + rx1) // 2
            lg = max(1, int((rx1 - rx0) / 2 * (1 - 0.93 * ouv)))
            if ouv < 0.999 or av < 0.98:
                for g in (0, 1):
                    m = ri[:, : ri.shape[1] // 2] if g == 0 else ri[:, ri.shape[1] // 2 :]
                    m = np.clip(cv2.resize(m, (lg, ry1 - ry0), interpolation=cv2.INTER_AREA) * (dim + lum * 0.35), 0, 255).astype(np.uint8)
                    coller(o, m, np.full(m.shape[:2], 255, np.uint8), rx0 if g == 0 else rx1 - lg, ry0)
        if im is not None and av < 0.9 and nuit > 0.1:  # the beam of the projector, with its dust
            y_, x_ = H // 2, W // 2
            m = np.zeros((y_, x_), np.float32)
            cxp, cyp = W * 0.5, -H * 0.25
            cv2.fillPoly(m, [np.int32(np.array([(cxp - 4, cyp), (cxp + 4, cyp), (q[0], p[1]), (q[0], q[1]), (p[0], q[1]), (p[0], p[1])]) / 2)], 1.0)
            m = cv2.GaussianBlur(m, (0, 0), 9)
            m[:, :] *= np.clip(1.15 - np.arange(y_)[:, None] / y_ * 1.4, 0, 1)
            r = np.random.default_rng(5)
            po = np.zeros_like(m)
            N = 160
            px, py = (r.uniform(0, 1, N) + 0.012 * t * r.normal(0, 1, N)) % 1 * x_, (r.uniform(0, 1, N) + 0.02 * t * r.uniform(-1, 0.5, N)) % 1 * y_
            for i in range(N):
                cv2.circle(po, (int(px[i] * 8), int(py[i] * 8)), int(8 * r.uniform(0.4, 1.1)), float(0.35 + 0.5 * abs(math.sin(t * 2 + i))), -1, cv2.LINE_AA, 3)
            g = cv2.resize(m * (0.13 + 0.5 * po), (W, H)) * nuit * ouv * (1 - av)
            o = np.clip(o + g[..., None] * np.array([200, 235, 250], np.float32), 0, 255).astype(np.uint8)
        return s.sur(o, b) if s.sur else o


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


@functools.lru_cache(6)
def _fond(nom, W, H):
    a = visuel(nom)
    h, w = a.shape[:2]
    if nom == "neons":
        m = np.zeros((h, w), np.uint8)
        cv2.circle(m, (1224, 637), 30, 255, -1)
        a = cv2.inpaint(a, m, 7, cv2.INPAINT_TELEA)  # the Gemini star (AI watermark)
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)


class Generique:
    """the cast in order of appearance: portraits taken from the registered poses of a group photo, one painted panel per person, one per beat, and each person moves from one pose to the next. tetes (heads) = [(cx, cy, frame height)] as fractions of the photo"""

    def __init__(s, ns, tetes, pas, L=4800, tons=(ROUGE, TURQ, JAUNE, ORANGE, VERT), decal=0, haut=0.70, par=1, tous=1.0):
        s.ns, s.te, s.pas, s.L, s.tons, s.dec, s.ha, s.par, s.tous = list(ns), tetes, pas, L, tons, decal, haut, par, tous

    def image(s, t, d, W, H, dessous=None):
        F = aligner(s.ns, s.L, seuil=16)
        b = battement(t, s.pas)
        n = len(s.te)
        o = np.zeros((H, W, 3), np.uint8)
        w = W / n
        for i, (cx, cy, hh) in enumerate(s.te):
            x0, x1 = int(round(i * w)), int(round((i + 1) * w))
            fo = _aplat(x1 - x0, H, s.tons[(i + s.dec) % len(s.tons)], 20 + i)
            e = 1 if i == 0 and b < 0 else elast((b - i * s.tous) * s.pas * 1.5 + 0.12, 1.5, 6)
            y = 0 if i % 2 else 1
            o[:, x0:x1] = fo if b >= i * s.tous - 0.25 else _aplat(W, H, NUIT, 30)[:, x0:x1]
            if b < i * s.tous - 0.25:
                continue
            f = F[[0, 1, 2, 3, 2, 1][int(max(0, b + i * 2)) // s.par % 6] % len(F)]
            k = _tete(f, cx, cy, hh, int((x1 - x0) * 0.90), int(H * s.ha))
            mb = max(3, int(0.008 * H))
            k = cv2.copyMakeBorder(k, mb, mb, mb, mb, cv2.BORDER_CONSTANT, value=CREME)
            Y = int(H * 0.5 - k.shape[0] / 2 + (1 - e) * H * (1 if y else -1))
            X = (x0 + x1 - k.shape[1]) // 2
            coller(o, np.zeros_like(k), np.full(k.shape[:2], 90, np.uint8), X + 6, Y + 9)
            coller(o, k, np.full(k.shape[:2], 255, np.uint8), X, Y)
        return o


@functools.lru_cache(140)
def _tete(f, cx, cy, hh, w, h):
    a = _lire(f)
    H, W = a.shape[:2]
    ch = hh * H
    cw = ch * w / h
    x, y = int(np.clip(cx * W - cw / 2, 0, W - cw)), int(np.clip(cy * H - ch * 0.38, 0, H - ch))
    return cv2.resize(a[y : y + int(ch), x : x + int(cw)], (w, h), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------ the board rendered by Blender
class Plateau:
    """frames from blender/maps/board_game.py played as they are (fixed view)"""

    def __init__(s, dossier):
        s.d = dossier

    def image(s, t, d, W, H, dessous=None):
        n = len([f for f in os.listdir(s.d) if f.endswith(".jpg")])
        a = cv2.imread(f"{s.d}/{min(n - 1, int(t * 30 + 0.01)):04d}.jpg")
        return a if a.shape[1] == W else cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)


# ------------------------------------------------------------------ gags: the photo acts on the film
class Convoi:
    """the friends push: the photo moves back one notch at each push, it turns out to be a wagon on rails, and the whole train follows. ns[0] = the photo that pushes; essais = beats of the trial pushes; then one wagon every `tous` beats"""

    def __init__(s, ns, pas, essais=4, tous=2, taille=0.80):
        s.ns, s.pas, s.es, s.tous, s.ta = list(ns), pas, essais, tous, taille

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        g = 0.055 * W
        z = 1 - (1 - s.ta) * lisse((b - 1) / max(1, s.es - 1))
        x = 0.0
        for k in range(s.es):
            u = b - k
            x += 0 if u <= 0 else (0.012 + 0.010 * k) * W * (sort(u / 0.35, 3) - 0.55 * lisse((u - 0.35) / 0.5))
        x0 = x
        pasw = W * s.ta + g
        u = (b - s.es) / s.tous
        if u > 0:
            k = int(u)
            f = u - k
            m = k + lisse(min(1, f / 0.62)) + 0.012 * amorti((f - 0.62) * 2, 3, 6) * (f > 0.62)
            m = min(m, len(s.ns) - 1)
            x = x0 + m * pasw
        o = _fond_rail(W, H).copy()
        hw, hh = int(W * z), int(H * z)
        yh = int((H - hh) * 0.28)
        ry = yh + hh + int(0.052 * H * (1 - z) / (1 - s.ta))
        for i, n in enumerate(s.ns):
            X = (W - hw) / 2 + x - i * (hw + g)
            v = 0.006 * H * math.sin(X / (0.0469 * W)) * (1 if abs(x - x0) > 1 else 0)
            if X > W or X + hw < -g:
                continue
            a = ph(n, LL(W))
            cx, cy, _ = cadrage(n, a.shape[1], a.shape[0], W, H)
            q = plein(a, W, H, cx, cy, 1.0, n)
            q = cv2.resize(q, (hw, hh), interpolation=cv2.INTER_AREA) if z < 0.999 else q
            if z < 0.999:
                bo = max(1, int(0.05 * H * (1 - z)))
                cv2.rectangle(o, (int(X) - bo, int(yh + v) - bo), (int(X) + hw + bo, int(yh + v) + hh + bo), BRUN, -1)
                cv2.rectangle(o, (int(X) - bo // 2, int(yh + v) - bo // 2), (int(X) + hw + bo // 2, int(yh + v) + hh + bo // 2), JAUNE, max(1, bo // 3))
                cv2.rectangle(o, (int(X) - int(g), ry - int(0.02 * H)), (int(X), ry - int(0.008 * H)), BRUN, -1)
            coller(o, q, np.full(q.shape[:2], 255, np.uint8), int(X), int(yh + v))
            if z < 0.999:
                r = 0.055 * H
                for fx in (0.14, 0.30, 0.70, 0.86):
                    c = (X + hw * fx, ry + r * 0.35)
                    cv2.circle(o, (int(c[0] * 8), int(c[1] * 8)), int(r * 8), BRUN, -1, cv2.LINE_AA, 3)
                    cv2.circle(o, (int(c[0] * 8), int(c[1] * 8)), int(r * 0.74 * 8), ROUGE, -1, cv2.LINE_AA, 3)
                    for j in range(4):
                        an = X / r + j * math.pi / 4
                        cv2.line(
                            o,
                            *[(int((c[0] + e * r * 0.74 * math.cos(an)) * 8), int((c[1] + e * r * 0.74 * math.sin(an)) * 8)) for e in (-1, 1)],
                            BRUN,
                            max(2, int(0.007 * H)),
                            cv2.LINE_AA,
                            3,
                        )
                    cv2.circle(o, (int(c[0] * 8), int(c[1] * 8)), int(r * 0.2 * 8), CREME, -1, cv2.LINE_AA, 3)
        return o


@functools.lru_cache(2)
def _fond_rail(W, H):
    o = _aplat(W, H, TURQ, 41).copy()
    y = int(H * 0.955)
    cv2.rectangle(o, (0, int(H * 0.93)), (W, H), (70, 110, 150), -1)
    for x in range(0, W, int(0.062 * W)):
        cv2.rectangle(o, (x, int(H * 0.955)), (x + int(0.028 * W), int(H * 0.985)), BRUN, -1)
    cv2.rectangle(o, (0, y - int(0.012 * H)), (W, y), (120, 120, 128), -1)
    return o


def secousse(o, t, force=0.022):
    """the whole frame shakes as one block then calms down (no distortion)"""
    H, W = o.shape[:2]
    if t <= 0 or t > 1.1:
        return o
    dx, dy, an = force * W * amorti(t, 9, 4.2), force * 0.8 * H * amorti(t + 0.02, 11.5, 4.6), 1.1 * amorti(t, 7.5, 4.4)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), an, 1 + force * 2.4 * math.exp(-4 * t))
    M[0, 2] += dx
    M[1, 2] += dy
    return cv2.warpAffine(o, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Secoue:
    """any view, whose frame shakes on the given beats (stroke of a bell)"""

    def __init__(s, vue, pas, coups, force=0.022):
        s.v, s.pas, s.co, s.f = vue, pas, coups, force
        s.ns = getattr(vue, "ns", [getattr(vue, "n", "")])

    def image(s, t, d, W, H, dessous=None):
        o = s.v.image(t, d, W, H)
        b = battement(t, s.pas)
        c = [x for x in s.co if x <= b]
        return secousse(o, (b - c[-1]) * s.pas + 0.01, s.f) if c else o


class Calage:
    """photos taken from slightly different spots, locked on two common points (head and feet, the two ends of a beam…): the subject no longer moves, the rest changes on each beat. pts = [((xa, ya), (xb, yb))] as fractions; cadre = (cx, cy, width) in the first photo; ratio = width / height of the image shown"""

    def __init__(s, ns, pts, pas, par=1, ratio=0.75, cadre=(0.5, 0.5, 0.9), gamme=None, coups=False, tons=(ROUGE, JAUNE, TURQ, CREME, ORANGE), seed=2):
        s.ns, s.p, s.pas, s.par, s.ra, s.ca, s.ga, s.co, s.tons, s.seed = (
            list(ns),
            pts,
            pas,
            par,
            ratio,
            cadre,
            gamme or list(range(len(ns))),
            coups,
            tons,
            seed,
        )

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        i = s.ga[int(max(0, (b + 0.02) // s.par)) % len(s.ga)]
        h = int(0.92 * H)
        w = int(h * s.ra)
        a = ph(s.ns[i], 1700)
        A0 = ph(s.ns[0], 1700).shape
        R = lambda p, q: np.array([p[0] * q[1], p[1] * q[0]])
        p, q = R(s.p[i][0], a.shape), R(s.p[i][1], a.shape)
        P, Q = R(s.p[0][0], A0), R(s.p[0][1], A0)
        z = complex(*(Q - P)) / complex(*(q - p))
        f = w / (s.ca[2] * A0[1])
        z *= f
        o0 = R(s.ca[:2], A0)
        c = np.array([w / 2, h / 2]) + (P - o0) * f
        M = np.float32([[z.real, -z.imag, 0], [z.imag, z.real, 0]])
        M[:, 2] = c - M[:, :2] @ p
        im = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_AREA if abs(z) < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        e = int(0.016 * H)
        im = cv2.copyMakeBorder(im, e, e, e, e, cv2.BORDER_CONSTANT, value=CREME)
        o = soleil(W, H, t, s.tons, seed=s.seed)
        carte(o, im, W / 2, H / 2, 0)
        return secousse(o, (b % s.par) * s.pas + 0.01, 0.02) if s.co and b >= 0 else o


class Scope:
    """the cinema format closes on the photo (black bands), slow push in; ouvre = beat at which the image opens up again in full (None: never)"""

    def __init__(s, n, pas, ancre, z=(1.0, 1.08), ferme=(0, 1.5), ratio=2.35):
        s.n, s.ns, s.pas, s.a, s.z, s.f, s.r = n, [n], pas, ancre, z, ferme, ratio

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        o = Plein(s.n, s.z, s.a).image(t, d, W, H).copy()
        h = int((H - W / s.r) / 2 * doux(*s.f, b))
        o[:h] = 0
        o[H - h :] = 0
        return o


class Duel:
    """shot/reverse shot inside a single photo: on each beat one gains ground and pushes the partition towards the other; at the end, the whole photo. g, d (left, right) = (x0, x1, cy) of each half; coups = positions of the partition on each beat; fin = beat at which the photo is revealed"""

    def __init__(s, n, pas, g, d, coups=(0.5, 0.5, 0.5, 0.43, 0.47, 0.39, 0.37), fin=7, tour=1.0):
        s.n, s.ns, s.pas, s.g, s.d, s.c, s.fin, s.tour = n, [n], pas, g, d, coups, fin, tour

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        if b >= s.fin:
            a = Plein(s.n, (1.0, 1.04)).image(t, d, W, H)
            return secousse(a, (b - s.fin) * s.pas + 0.01, 0.016)
        a = ph(s.n, LL(W))
        k = int(max(0, b))
        f = sort((max(0, b) - k) * s.pas / 0.22, 4)
        c0, c1 = s.c[max(0, min(k, len(s.c)) - 1)], s.c[min(k, len(s.c) - 1)]
        x = int(W * (c0 + (c1 - c0) * f))
        o = np.zeros((H, W, 3), np.uint8)
        h, w = a.shape[:2]

        def moitie(x0, x1, cy, l, ref, bord):
            q = (x1 - x0) * w
            z = ref / q
            M = np.float32(
                [
                    [z, 0, (l / 2 if bord is None else bord) - (x0 * w + (q / 2 if bord is None else 0)) * z],
                    [0, z, H / 2 - np.clip(cy * h, H / 2 / z, h - H / 2 / z) * z],
                ]
            )
            return cv2.warpAffine(a, M, (max(1, l), H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        o[:, :x] = moitie(*s.g, x, W * 0.5, x - W * 0.5)  # the first one moves back with the partition: his head stays whole
        fd = _aplat(W, H, ORANGE, 44)
        e = int(0.012 * W)
        u = sort((b - s.tour) * s.pas / 0.25, 4) if b > s.tour else 0
        X = int(W - (W - x) * u)
        o[:, x:] = fd[:, x:]
        if X < W:
            o[:, X:] = moitie(*s.d, W - X, W * (1 - min(s.c)), 0)  # the other one pushes the partition: his image moves forward with it
        cv2.rectangle(o, (x - e, 0), (x + e, H), CREME, -1)
        cv2.rectangle(o, (x - e // 3, 0), (x + e // 3, H), ROUGE, -1)
        return o


class Piano:
    """the screen is a keyboard: each white key carries a photo, it goes down on its note and changes photo. touches = [[names…] per key]; notes = [(beat, key)]"""

    NOIRES = {1, 2, 4, 5, 6}

    def __init__(s, touches, pas, notes, noir=0.34, tete=0.60):
        s.to, s.pas, s.no, s.nr, s.te = touches, pas, notes, noir, tete
        s.ns = [n for x in touches for n in x]

    @staticmethod
    @functools.lru_cache(90)
    def _touche(n, w, h, tete):
        a = ph(n, 1500)
        H, W = a.shape[:2]
        v = IDX.get(n, {}).get("visages") or []
        b = max(v, key=lambda q: q[2] * q[3]) if v else (0.4, 0.3, 0.2, 0.15)
        k = max(h / H, w / W, 0.27 * w / (b[2] * W))
        k = min(k, 0.74 * w / (b[2] * W)) if v else k
        k = max(k, h / H, w / W)
        cx, cy = (b[0] + b[2] / 2) * W * k, (b[1] + b[3] / 2) * H * k
        x, y = np.clip(cx - w / 2, 0, W * k - w), np.clip(cy - h * tete, 0, H * k - h)
        return cv2.warpAffine(
            a, np.float32([[k, 0, -x], [0, k, -y]]), (w, h), flags=cv2.INTER_AREA if k < 0.7 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        n = len(s.to)
        w = W / n
        o = np.full((H, W, 3), (18, 14, 14), np.uint8)
        on = []
        for i, L in enumerate(s.to):
            js = [q for q, k in s.no if k == i and q <= b + 0.02]
            u = (b - js[-1]) * s.pas if js else 9
            p = math.exp(-5 * max(0, u - 0.10)) if u < 1.2 else 0
            on.append(p)
            g = int(0.004 * W)
            x0, x1 = int(i * w) + g, int((i + 1) * w) - g
            dy = int(0.020 * H * p)
            im = s._touche(L[max(0, len(js) - 1) % len(L) if js else 0], x1 - x0, H - int(0.055 * H), s.te).copy()
            if not js:
                im = cv2.addWeighted(im, 0.0, _aplat(im.shape[1], im.shape[0], CREME, 50 + i), 1.0, 0)
            o[dy : dy + im.shape[0], x0:x1] = im
            y1 = dy + im.shape[0]
            cv2.rectangle(o, (x0, y1), (x1, min(H, y1 + int(0.055 * H) - dy - g)), tuple(int(v * (0.92 - 0.25 * p)) for v in CREME), -1)
            if p > 0.05:
                sh = (np.linspace(1, 0, int(0.03 * W)) * 0.55 * p)[None, :, None]
                z = o[dy:y1, x0 : x0 + sh.shape[1]]
                z[:] = z * (1 - sh)
                z = o[dy:y1, x1 - sh.shape[1] : x1]
                z[:] = z * (1 - sh[:, ::-1])
        for i in range(1, n):
            if (i % 7) in s.NOIRES:
                x = int(i * w)
                l = int(w * 0.27)
                hn = int(s.nr * H)
                cv2.rectangle(o, (x - l, 0), (x + l, hn + int(0.02 * H)), (10, 8, 8), -1)
                cv2.rectangle(o, (x - l + int(0.12 * l), 0), (x + l - int(0.12 * l), hn - int(0.02 * H)), (44, 38, 38), -1)
                cv2.rectangle(o, (x - l + int(0.22 * l), 0), (x - l + int(0.32 * l), hn - int(0.04 * H)), (96, 88, 86), -1)
        return o


class CadreFixe:
    """a cardboard frame through which everyone puts their head, from one photo to the next: the frame is pinned to the pixel, straightened until it fills a rectangle, and it is the friends who change inside it, on the beats. No cutout: the photo is shown, framed right on the edge of the cardboard.
    zones = polygons of the cardboard in each photo [(points, 255 or 0)] (registration uses it alone); coins = its four corners (top-left, top-right, bottom-right, bottom-left) in the ref photo; trou = the opening; secours = order of the photos that complete the cardboard where one photo stops; sauf = {rank: polygons not to borrow (hands)}, filled by extending the cardboard"""

    def __init__(s, ns, pas, zones, coins, trou, ref=0, par=2, gamme=None, haut=0.94, seed=2, ratio=0.76, secours=None, sauf=None):
        s.sauf = sauf or {}
        s.ns, s.pas, s.z, s.c, s.t, s.ref, s.par, s.ga, s.ha, s.seed, s.ra, s.se = (
            list(ns),
            pas,
            zones,
            coins,
            trou,
            ref,
            par,
            gamme or list(range(len(ns))),
            haut,
            seed,
            ratio,
            secours or list(range(len(ns))),
        )

    def prepare(s, h=1300):
        F = [f"{CACHE}/cad_{cle(tuple(s.ns), s.z, s.c, s.t, s.ref, h, s.ra, s.se, s.sauf, 8)}_{i}.png" for i in range(len(s.ns))]
        if all(os.path.exists(f) for f in F):
            return F
        A = [ph(n, 1800) for n in s.ns]
        w = int(h * s.ra)
        sf = cv2.SIFT_create(14000)
        Z = []
        R = A[s.ref]
        Q = cv2.getPerspectiveTransform(np.float32(np.array(s.c) * [R.shape[1], R.shape[0]]), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        for a, z in zip(A, s.z):
            m = np.zeros(a.shape[:2], np.uint8)
            [cv2.fillPoly(m, [np.int32(np.array(p) * [a.shape[1], a.shape[0]])], v) for p, v in z]
            Z.append(sf.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), m))
        X = []
        for i, a in enumerate(A):
            M = np.eye(3)
            if i != s.ref:
                m = [x for x, y in cv2.BFMatcher().knnMatch(Z[i][1], Z[s.ref][1], k=2) if x.distance < 0.78 * y.distance]
                p = np.float32([Z[i][0][x.queryIdx].pt for x in m])
                q = np.float32([Z[s.ref][0][x.trainIdx].pt for x in m])
                M, ok = cv2.findHomography(p, q, cv2.USAC_MAGSAC, 4.0)
                ok = ok.ravel() > 0
                print(
                    "cadre épinglé",
                    s.ns[i],
                    int(ok.sum()),
                    "points",
                    round(float(np.hypot(*(cv2.perspectiveTransform(p[ok][:, None], M)[:, 0] - q[ok]).T).mean()), 2),
                    "px",
                    flush=True,
                )
            M = Q @ M
            X.append(
                (
                    cv2.warpPerspective(a, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT),
                    cv2.warpPerspective(np.full(a.shape[:2], 255, np.uint8), M, (w, h)),
                    cv2.warpPerspective(
                        cv2.fillPoly(np.full(a.shape[:2], 255, np.uint8), [np.int32(np.array(z) * [a.shape[1], a.shape[0]]) for z in s.sauf.get(i, ())], 0)
                        if i in s.sauf
                        else np.full(a.shape[:2], 255, np.uint8),
                        M,
                        (w, h),
                    ),
                )
            )
        t = np.float32(np.array(s.t) * [R.shape[1], R.shape[0]])[:, None]
        tr = cv2.fillPoly(np.zeros((h, w), np.uint8), [np.int32(cv2.perspectiveTransform(t, Q)[:, 0])], 255)
        tr = cv2.dilate(tr, np.ones((5, 5), np.uint8)) > 0
        for i, f in enumerate(F):
            o = X[i][0].astype(np.float32)
            fait = X[i][1] > 0
            for j in s.se:
                if j == i or fait.all():
                    continue
                k = (~fait) & (X[j][2] > 0) & ~tr
                g = cv2.GaussianBlur(cv2.dilate(k.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 2.0)[..., None] * (~tr)[..., None]
                o = o * (1 - g) + X[j][0] * g
                fait |= k
            reste = (~fait) & ~tr
            o = np.clip(o, 0, 255).astype(np.uint8)
            o = cv2.inpaint(o, cv2.dilate(reste.astype(np.uint8), np.ones((7, 7), np.uint8)), 6, cv2.INPAINT_TELEA) if reste.any() else o
            cv2.imwrite(f, o)
        return F

    def image(s, t, d, W, H, dessous=None):
        F = s.prepare()
        b = battement(t, s.pas)
        q = max(0, b) / s.par
        a = _lire(F[s.ga[int(q) % len(s.ga)]])
        h = int(s.ha * H)
        a = cv2.resize(a, (int(h * s.ra), h), interpolation=cv2.INTER_AREA)
        f = (q % 1) * s.par * s.pas
        return carte(soleil(W, H, t, seed=s.seed), a, W / 2, H / 2, 2.0 * amorti(f, 2.2, 4) if b > 0 else 0)


class Bascule:
    """the photos walk in balance on a leaning trunk: the beam tips to one side then the other on the beats, the photos slide, catch themselves, and the last one falls. chute = beat of the fall (None: nobody falls)"""

    def __init__(s, ns, pas, chute=None, haut=0.72, amp=7.0, qui=-1):
        s.ns, s.pas, s.ch, s.ha, s.amp, s.qui = list(ns), pas, chute, haut, amp, qui

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        o = soleil(W, H, t, (TURQ, JAUNE, CREME), nb=18, seed=7)
        an = s.amp * math.sin(math.pi * b / 2) * min(1, 0.35 + b / 8 if b > 0 else 0.35)
        an += 9 * lisse((b - s.ch) / 1.2) if s.ch and b > s.ch else 0
        th = math.radians(an)
        T = [tirage(n, int(s.ha * H)) for n in s.ns]
        tot = sum(a.shape[1] for a in T)
        g = (W * 0.90 - tot) / (len(T) - 1) if len(T) > 1 else 0
        g = min(g, 0.05 * W)
        x = -(tot + g * (len(T) - 1)) / 2
        P = np.array([W / 2, H * 0.885])
        R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        gl = 0.035 * W * math.sin(math.pi * (b - 0.5) / 2)
        l = 0.62 * W
        e = 0.028 * H
        q = np.array([[-l, 0], [l, 0], [l, 2 * e], [-l, 2 * e]]) @ R.T + P
        cv2.fillPoly(o, [np.int32((q + [6, 9]) * 8)], tuple(int(v * 0.55) for v in TURQ), cv2.LINE_AA, 3)
        cv2.fillPoly(o, [np.int32(q * 8)], (62, 104, 150), cv2.LINE_AA, 3)
        for i in range(-30, 31):
            c = np.array([[i * l / 30, 0], [i * l / 30 + e * 0.5, 2 * e]]) @ R.T + P
            cv2.line(o, *[tuple(int(v * 8) for v in z) for z in c], (38, 66, 102), max(2, int(0.004 * H)), cv2.LINE_AA, 3)
        for i, a in enumerate(T):
            u = np.array([x + a.shape[1] / 2 + gl, -a.shape[0] / 2 - abs(math.sin(math.pi * (b + i * 0.33))) * 0.014 * H]) @ R.T + P
            r = -an
            if s.ch and b > s.ch and i == s.qui % len(T):
                v = (b - s.ch) * s.pas
                u = u + np.array([0.25 * W * v, 2.2 * H * v * v])
                r -= 150 * v
            e_ = sort((b + 1 - i * 0.6) / 0.8, 3)
            carte(o, a, u[0], u[1] - (1 - e_) * H, r)
            x += a.shape[1] + g
        return o


class Cinemur:
    """open-air cinema: a night photo projected on the wall of a street, the neon signs light up on the beats, we move towards the wall. mur = (x0, y0, x1, y1) as fractions"""

    def __init__(s, contenu, pas, fond="neons", mur=(0.32, 0.10, 0.682, 0.64), avance=(4, 9)):
        s.c, s.pas, s.f, s.m, s.av = contenu, pas, fond, mur, avance
        s.ns = getattr(contenu, "ns", [])

    def image(s, t, d, W, H, dessous=None):
        b = battement(t, s.pas)
        A = _fond(s.f, W, H).astype(np.float32)
        hsv = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_BGR2HSV)
        ne = ((hsv[..., 2] > 200) & (hsv[..., 1] > 60)).astype(np.float32)
        ha = cv2.GaussianBlur(ne, (0, 0), 0.03 * H)
        X = np.arange(W) // (W // 9)
        al = np.array([0.45 + 0.75 * ((int(max(0, b)) + i) % 2 == 0) for i in range(10)], np.float32)[X][None]
        al = cv2.GaussianBlur(np.repeat(al, H, 0), (0, 0), 6)
        o = A * (1 + (al - 1) * np.clip(ne + 1.6 * ha, 0, 1))[..., None]
        x0, y0, x1, y1 = s.m
        w = int((x1 - x0) * W)
        h = int(w * H / W)
        y = int((y0 + y1) / 2 * H - h / 2)
        x = int(x0 * W)
        im = s.c.image(t, d, W, H)
        e = lisse(b / 1.5)
        av = lisse((b - s.av[0]) / (s.av[1] - s.av[0]))
        p = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        mu = A[y : y + h, x : x + w]
        g = mu.mean(2, keepdims=True)
        tx = np.clip(0.78 + (g - g.mean()) / 110, 0.5, 1.15)
        lu = cv2.GaussianBlur(cv2.copyMakeBorder(p, 80, 80, 80, 80, cv2.BORDER_CONSTANT), (0, 0), 40)
        z = o[max(0, y - 80) : y + h + 80, x - 80 : x + w + 80]
        z += lu[max(0, 80 - y) : max(0, 80 - y) + z.shape[0]] * 0.22 * e
        o[y : y + h, x : x + w] = mu * (1 - e) + p * tx * e
        o = np.clip(o, 0, 255).astype(np.uint8)
        if av > 0:
            k = math.exp(math.log(W / w) * av)
            q = (k - 1) / (W / w - 1)
            cx, cy = W / 2 * (1 - q) + (x + w / 2) * q, H / 2 * (1 - q) + (y + h / 2) * q
            M = np.float32([[k, 0, W / 2 - cx * k], [0, k, H / 2 - cy * k]])
            o = cv2.warpAffine(o, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            c = np.float32([[k * w / W, 0, x * k + M[0, 2]], [0, k * h / H, y * k + M[1, 2]]])
            o = coller(
                o,
                cv2.warpAffine(im, c, (W, H), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE),
                cv2.convertScaleAbs(cv2.warpAffine(np.full((H, W), 255, np.uint8), c, (W, H)), alpha=lisse(av * 1.5 - 0.4)),
                0,
                0,
            )
        return o
