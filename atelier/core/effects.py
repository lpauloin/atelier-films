"""Ready-made effects, shared by all films.

Each function returns a frame (or draws on `o`); nothing here belongs to one film: photos, texts and colors are
parameters. The cut-out subjects are read from work/masques/<name>.png of the film (`atelier matte`).

Titles: window_letters. Portraits: out_of_frame, wanted_poster, flat_color. Groups: spotlight. Scenery: foliage, sunset.
Documentary: binoculars. Comic strip: caption_box, speech_bubble, onomatopoeia, panel_border, halftone.

Colors (BGR): BLACK, YELLOW, ORANGE, RED, BLUE, SKY, PAPER, WHITE. Fonts: "titre" (title), "bd" and "bdl" (comic strip,
regular and light), "craie" (chalk), "slab".

Former French names, still valid: NOIR, JAUNE, ROUGE, BLEU, CIEL, PAPIER, BLANC; F (font), ajuste (fit_font), ecrire
(draw_text), texte_masque (text_mask), masque_de (mask_of), sujet (subject), pose (place), cartouche (caption_box), case
(panel_border), bulle (speech_bubble), onomatopee (onomatopoeia), trame (halftone), lettres_fenetres (window_letters),
hors_cadre (out_of_frame), poursuite (spotlight), feuillage (foliage), jumelles (binoculars), aplat (flat_color), avis
(wanted_poster), couchant (sunset). Parameter names are unchanged: n (photo), txt and mot (text, word), fond
(background), coul (color), larg (width), haut and bas (height, bottom), sous (subtitle), sauf (except), titre (title).
"""

import cv2, numpy as np, math
from atelier import project
from PIL import Image, ImageDraw, ImageFont
from atelier.core import photos
from atelier.core.photos import photo, view, paste, vue, coller, IDX  # noqa: F401  (vue, coller: former names, still importable from here)

BLACK = (30, 24, 22)
YELLOW = (40, 200, 250)
ORANGE = (30, 130, 240)
RED = (45, 40, 205)
BLUE = (147, 56, 0)
SKY = (215, 175, 90)
PAPER = (175, 215, 235)
WHITE = (246, 248, 250)
NOIR, JAUNE, ROUGE, BLEU, CIEL, PAPIER, BLANC = BLACK, YELLOW, RED, BLUE, SKY, PAPER, WHITE  # the former French names
_FONTS = {
    "titre": ("/System/Library/Fonts/Supplemental/Impact.ttf", 0),
    "bd": ("/System/Library/Fonts/MarkerFelt.ttc", 0),
    "bdl": ("/System/Library/Fonts/MarkerFelt.ttc", 1),
    "craie": ("/System/Library/Fonts/Supplemental/Chalkduster.ttf", 0),
    "slab": ("/System/Library/Fonts/Supplemental/Rockwell.ttc", 2),
}


_P = _FONTS


def font(n, t):
    """Font n of this module ("titre", "bd", "bdl", "craie", "slab") at size t pixels."""
    return ImageFont.truetype(_FONTS[n][0], int(t), index=_FONTS[n][1])


F = font


def fit_font(n, txt, T, larg):
    """Font n at size T, made smaller if needed so that txt fits in larg pixels."""
    f = font(n, T)
    return f if f.getlength(txt) <= larg else font(n, T * larg / f.getlength(txt))


ajuste = fit_font


def draw_text(o, txt, cx, y, f, coul=BLACK):
    """Write txt on o in font f and color coul (BGR), centered on cx, its top at y."""
    im = Image.fromarray(o)
    ImageDraw.Draw(im).text((cx, y), txt, coul[::-1], font=f, anchor="ma")
    o[:] = np.array(im)


ecrire = draw_text


def text_mask(txt, f, esp=0, contour=0):
    """Mask (0-255) of a text in font f; esp: extra spacing between letters; contour: thickness of an outline."""
    l = [f.getlength(c) + esp for c in txt]
    w = int(sum(l)) + 2 * contour + 20
    b = f.getbbox(txt)
    h = b[3] + 2 * contour + 20
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    x = 10 + contour
    for c, a in zip(txt, l):
        d.text((x, 10 + contour), c, 255, font=f, stroke_width=contour, stroke_fill=255)
        x += a
    return np.array(im)


texte_masque = text_mask


def mask_of(n, a):
    """The cut-out mask of photo n (work/masques/n.png), at the size of image a."""
    m = cv2.imread(f"{project.D}/work/masques/{n}.png", 0)
    return cv2.resize(m, (a.shape[1], a.shape[0]))


masque_de = mask_of


def subject(n, larg=1800, ouvre=0):
    """The cut-out subject of photo n, cropped to its box: (image, mask). larg: working width; ouvre: size of an opening that removes the thin parts of the mask."""
    a = photo(n, larg)
    m = cv2.imread(f"{project.D}/work/masques/{n}.png", 0)
    m = np.rot90(m, photos.ROT[n]) if photos.ROT.get(n) else m
    m = cv2.resize(np.ascontiguousarray(m), (a.shape[1], a.shape[0]))
    m = cv2.erode(m, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ouvre, ouvre))) if ouvre else m
    x, y, w, h = cv2.boundingRect((m > 100).astype(np.uint8))
    return a[y : y + h, x : x + w], m[y : y + h, x : x + w]


sujet = subject


def place(o, a, m, cx, bas, haut, contour=0, plat=None):
    """Lay the subject (a, m) on o: centered on cx, its feet at `bas`, `haut` pixels high; contour: black outline; plat: a plain color instead of the image."""
    k = haut / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (a.shape[1], a.shape[0]))
    x, y = int(cx - a.shape[1] / 2), int(bas - a.shape[0])
    if contour:
        p = contour * 2
        g = cv2.dilate(cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=0), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * contour + 1,) * 2))
        paste(o, np.full(g.shape + (3,), BLACK, np.uint8), g, x - p, y - p)
    paste(o, a if plat is None else np.full_like(a, plat), m, x, y)


pose = place


def caption_box(o, txt, x, y, T, fond=(150, 235, 255)):
    """Comic-strip caption: txt in a bordered box, top-left corner at (x, y), text size T, background fond."""
    f = font("bdl", T)
    w = int(f.getlength(txt) + T * 1.2)
    h = int(T * 1.7)
    cv2.rectangle(o, (x, y), (x + w, y + h), BLACK, -1)
    cv2.rectangle(o, (x + 4, y + 4), (x + w - 4, y + h - 4), fond, -1)
    draw_text(o, txt, x + w // 2, y + int(T * 0.22), f)


cartouche = caption_box


def panel_border(o, W, H):
    """Black border of a comic-strip panel, all around the frame."""
    cv2.rectangle(o, (0, 0), (W - 1, H - 1), BLACK, 14)


case = panel_border


def speech_bubble(o, txt, cx, cy, T, vers):
    """Speech bubble centered on (cx, cy), its tail pointing at the point `vers`."""
    f = font("bd", T)
    w = int(f.getlength(txt)) + int(T * 1.6)
    h = int(T * 2.2)
    cv2.fillPoly(o, [np.int32([(cx - T * 0.5, cy + h * 0.3), (cx + T * 0.5, cy + h * 0.3), vers])], BLACK)
    cv2.ellipse(o, (cx, cy), (w // 2 + 4, h // 2 + 4), 0, 0, 360, BLACK, -1, cv2.LINE_AA)
    cv2.fillPoly(
        o,
        [np.int32([(cx - T * 0.36, cy + h * 0.28), (cx + T * 0.36, cy + h * 0.28), (vers[0] + (cx - vers[0]) * 0.1, vers[1] + (cy - vers[1]) * 0.1)])],
        (255, 255, 255),
    )
    cv2.ellipse(o, (cx, cy), (w // 2, h // 2), 0, 0, 360, (255, 255, 255), -1, cv2.LINE_AA)
    im = Image.fromarray(o)
    ImageDraw.Draw(im).text((cx, cy), txt, BLACK[::-1], font=f, anchor="mm")
    o[:] = np.array(im)
    return o


bulle = speech_bubble


def onomatopoeia(o, txt, cx, cy, T, ang=-12, coul=RED, t=1.0):
    """Comic-strip sound word: big outlined letters centered on (cx, cy), tilted by ang degrees, throbbing with t."""
    f = font("titre", T)
    k = 1 + 0.08 * math.sin(t * 14)
    m = text_mask(txt, f, T * 0.04, int(T * 0.09))
    mi = text_mask(txt, f, T * 0.04, 0)
    pad = int(T * 0.09)
    mi = cv2.copyMakeBorder(mi, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    mi = cv2.resize(mi, (m.shape[1], m.shape[0]))
    M = cv2.getRotationMatrix2D((m.shape[1] / 2, m.shape[0] / 2), ang, k)
    S = int(max(m.shape) * 1.5)
    M[0, 2] += S / 2 - m.shape[1] / 2
    M[1, 2] += S / 2 - m.shape[0] / 2
    m = cv2.warpAffine(m, M, (S, S))
    mi = cv2.warpAffine(mi, M, (S, S))
    paste(o, np.full((S, S, 3), BLACK, np.uint8), m, cx - S // 2, cy - S // 2)
    paste(o, np.full((S, S, 3), coul, np.uint8), mi, cx - S // 2, cy - S // 2)
    return o


onomatopee = onomatopoeia


def halftone(a, pas=7):
    """Comic-strip look: flat colors, halftone dots in the shadows, edging shifted in red and in blue."""
    b = cv2.bilateralFilter(a, 9, 60, 9)
    b = cv2.bilateralFilter(b, 9, 60, 9)
    q = (b // 40) * 40 + 20
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    r = (np.sin((xx + yy) * math.pi / pas) * np.sin((xx - yy) * math.pi / pas) + 1) / 2
    pts = r < np.clip(0.75 - g * 1.3, 0, 1) * 0.8
    q = q.astype(np.float32)
    q[pts] *= 0.62
    e = cv2.Canny(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), 60, 140)
    e = cv2.dilate(e, np.ones((2, 2), np.uint8))
    q[e > 0] *= 0.25
    q = np.clip(q, 0, 255).astype(np.uint8)
    q[..., 2] = np.roll(q[..., 2], 3, 1)
    q[..., 0] = np.roll(q[..., 0], -3, 1)
    return q


trame = halftone


def window_letters(t, W, H, mot, n, sous="", fond=YELLOW, bandes=(BLUE, RED)):
    """The landscape is seen through the letters; at the end we move towards the word and the picture opens up until it
    fills the screen, without a jolt (t from 0 to 5).
    The photo ends framed at (cx .54, cy .5, zoom 1.03): the next shot can take up this framing with a straight cut."""
    u = min(1.0, t / 5.0)
    a = max(0.0, (u - 0.62) / 0.38)
    a = a * a * (3 - 2 * a)
    z = 1 + 1.6 * a * a
    o = np.full((H, W, 3), fond, np.uint8)
    o[int(H * 0.80) :] = bandes[0]
    o[int(H * 0.90) :] = bandes[1]
    f = fit_font("titre", mot, H * 0.46, W * 0.80 - len(mot) * H * 0.012)
    m = text_mask(mot, f, H * 0.012)
    mh, mw = m.shape
    p = view(photo(n, int(W * 1.4)), W, H, 0.5 + 0.04 * u, 0.5, 1.08 - 0.05 * u)
    M = np.float32([[z, 0, W / 2 - z * mw / 2], [0, z, H * 0.42 - z * mh / 2]])
    mm = cv2.warpAffine(m, M, (W, H), flags=cv2.INTER_LINEAR)
    om = cv2.warpAffine(m, M + np.float32([[0, 0, H * 0.012], [0, 0, H * 0.012]]), (W, H))
    paste(o, np.full_like(o, bandes[0]), om, 0, 0)
    paste(o, p, mm, 0, 0)
    if sous:
        d = text_mask(sous, font("bd", H * 0.075))
        paste(
            o,
            np.full(d.shape + (3,), BLACK, np.uint8),
            cv2.convertScaleAbs(d, alpha=max(0.0, 1 - a * 4)),
            W // 2 - d.shape[1] // 2,
            int(H * 0.42 + mh * 0.5 + H * 0.035),
        )
    k = max(0.0, (a - 0.35) / 0.65)
    k = k * k * (3 - 2 * k)  # the picture comes out of the letters and takes over the whole screen
    return o if k <= 0 else cv2.addWeighted(o, 1 - k, p, k, 0)


lettres_fenetres = window_letters


def out_of_frame(t, W, H, n, fen=(0.30, 0.30, 0.98, 0.98), fond=BLUE):
    """A print laid askew: the head and the shoulders stick out past its edge. fen: the window (x0, y0, x1, y1 as fractions of the photo) kept inside the print."""
    a = photo(n, 1800)
    m = mask_of(n, a)
    h, w = a.shape[:2]
    x0, y0, x1, y1 = int(fen[0] * w), int(fen[1] * h), int(fen[2] * w), int(fen[3] * h)
    b = int(w * 0.022)
    al = np.zeros((h, w), np.uint8)
    al[y0:y1, x0:x1] = 255
    white = np.zeros((h, w), np.uint8)
    white[max(0, y0 - b) : min(h, y1 + 4 * b), max(0, x0 - b) : min(w, x1 + b)] = 255
    img = a.copy()
    img[(white > 0) & (al == 0)] = (250, 250, 250)
    both = np.maximum(white, m)
    img[(m > 128)] = a[m > 128]
    o = np.full((H, W, 3), fond, np.uint8)
    k = H * 0.86 / h
    e = min(1.0, t / 0.6)
    e = 1 - (1 - e) ** 3
    ang = -6 + 3 * (1 - e)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, k * (0.9 + 0.1 * e))
    M[0, 2] += W * 0.5 - w / 2
    M[1, 2] += H * 0.52 - h / 2 + (1 - e) * H * 0.3
    im2 = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA)
    a2 = cv2.warpAffine(both, M, (W, H), flags=cv2.INTER_AREA)
    sh = cv2.GaussianBlur(cv2.warpAffine(white, M + np.float32([[0, 0, H * 0.014], [0, 0, H * 0.02]]), (W, H)), (0, 0), H * 0.012)
    paste(o, np.zeros_like(o), cv2.convertScaleAbs(sh, alpha=0.45), 0, 0)
    paste(o, im2, a2, 0, 0)
    return o


hors_cadre = out_of_frame


def spotlight(t, W, H, n, sauf=(), rythme=1.4, ouvre=None):
    """The spotlight goes and finds each friend, one after the other.

    `sauf`: ranks (from left to right) of the faces not to light; rythme: seconds spent on each face; ouvre: time at which the whole picture lights up.
    """
    a = photo(n, int(W * 1.3))
    h, w = a.shape[:2]
    cx, cy, _ = photos.framing(n, w / h)
    S = max(W / w, H / h)
    tx = min(0, max(W - S * w, W / 2 - S * cx * w))
    ty = min(0, max(H - S * h, H / 2 - S * cy * h))
    o = cv2.warpAffine(a, np.float32([[S, 0, tx], [0, S, ty]]), (W, H))
    V = [b for i, b in enumerate(sorted(IDX[n]["visages"], key=lambda b: b[0])) if i not in sauf]
    P = [((b[0] + b[2] / 2) * w * S + tx, (b[1] + b[3] / 2) * h * S + ty, max(b[2] * w, b[3] * h) * S * 1.15) for b in V]
    i = min(len(P) - 1, int(t / rythme))
    j = min(len(P) - 1, i + 1)
    e = min(1.0, max(0.0, (t - i * rythme - rythme * 0.62) / (rythme * 0.38)))
    e = e * e * (3 - 2 * e)
    x, y, r = (P[i][k] + (P[j][k] - P[i][k]) * e for k in range(3))
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(xx - x, yy - y)
    k = np.clip((r * 2.3 - d) / (r * 0.5), 0, 1)
    lum = min(1.0, max(0.0, (t - ouvre) / 0.9)) if ouvre else 0.0
    return (o * (0.45 + 0.55 * np.maximum(k, lum)[..., None])).astype(np.uint8)


poursuite = spotlight


def foliage(t, W, H, n, f):
    """A landscape (photo n) behind real leaves of the jungle, cut out from its photos (photo f): they part like a curtain."""
    u = min(1.0, t / 3.0)
    o = view(photo(n, int(W * 1.4)), W, H, 0.5, 0.5, 1.02 + 0.05 * u)
    a = photo(f, 1600)
    m = mask_of(f, a)
    x, y, w, h = cv2.boundingRect((m > 60).astype(np.uint8))
    a, m = a[y : y + h, x : x + w], m[y : y + h, x : x + w]
    k = H * 1.25 / h
    a = cv2.resize(a, None, fx=k, fy=k)
    m = cv2.resize(m, (a.shape[1], a.shape[0]))
    a = cv2.GaussianBlur(a, (0, 0), H * 0.004)
    m = cv2.GaussianBlur(m, (0, 0), H * 0.004)
    e = u**1.5
    paste(o, a, m, int(-a.shape[1] * (0.25 + 0.9 * e)), int(-H * 0.12))
    paste(o, a[:, ::-1], m[:, ::-1], int(W - a.shape[1] * (0.75 - 0.9 * e)), int(-H * 0.05))
    return o


feuillage = foliage


def binoculars(t, W, H, n, titre="", lignes=()):
    """Mock wildlife documentary: observation sheet, view through binoculars."""
    cx, cy, _ = photos.framing(n, 1.33)
    o = view(photo(n, int(W * 1.4)), W, H, cx, cy, 1.05)
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.minimum(np.hypot(xx - W * 0.36, yy - H * 0.5), np.hypot(xx - W * 0.64, yy - H * 0.5))
    k = np.clip((H * 0.47 - d) / (H * 0.02), 0, 1)
    o = (o * k[..., None]).astype(np.uint8)

    if titre:
        caption_box(o, titre, int(W * 0.04), int(H * 0.05), H * 0.056, (255, 255, 255))
    for i, l in enumerate(lignes[:2]):
        caption_box(o, l, int(W * 0.04), int(H * (0.80 + 0.09 * i)), H * 0.042)
    return o


jumelles = binoculars


def flat_color(W, H, n, fond=YELLOW, txt="", eau=False):
    """The scenery disappears into a plain color, the subject keeps its true colors, outlined in black."""
    o = np.full((H, W, 3), fond, np.uint8)
    cv2.ellipse(o, (W // 2, int(H * 0.86)), (int(W * 0.34), int(H * 0.05)), 0, 0, 360, tuple(int(c * 0.8) for c in fond), -1, cv2.LINE_AA)
    a, m = subject(n)
    place(o, a, m, W / 2, H * 0.88, H * 0.66, 5)
    if eau:
        cv2.ellipse(o, (W // 2, int(H * 0.90)), (int(W * 0.36), int(H * 0.07)), 0, 0, 360, BLACK, -1, cv2.LINE_AA)
        cv2.ellipse(o, (W // 2, int(H * 0.90)), (int(W * 0.36) - 5, int(H * 0.07) - 5), 0, 0, 360, (225, 185, 110), -1, cv2.LINE_AA)
    if txt:
        caption_box(o, txt, 34, 30, H * 0.05)
    panel_border(o, W, H)
    return o


aplat = flat_color


def wanted_poster(W, H, n, titre="RECHERCHÉ", motif="", mot="RÉCOMPENSE", prime=""):
    """Wanted poster: cut-out portrait on yellowed paper (the default words are French: they are drawn into the frame)."""
    o = np.full((H, W, 3), (60, 90, 130), np.uint8)
    r = np.random.default_rng(3)
    for y in range(0, H, 60):
        cv2.line(o, (0, y), (W, y), (45, 70, 105), 3)
    pw, ph = int(H * 0.66), int(H * 0.90)
    x0, y0 = W // 2 - pw // 2, int(H * 0.035)
    p = np.full((ph, pw, 3), PAPER, np.float32)
    p += (cv2.GaussianBlur(r.normal(0, 22, (ph, pw)).astype(np.float32), (0, 0), 9) + r.normal(0, 4, (ph, pw)))[..., None]
    p = np.clip(p, 0, 255).astype(np.uint8)
    cv2.rectangle(p, (16, 16), (pw - 17, ph - 17), BLACK, 4)
    cv2.circle(p, (pw // 2, int(ph * 0.036)), 7, (40, 40, 45), -1, cv2.LINE_AA)
    draw_text(p, titre, pw // 2, int(ph * 0.075), fit_font("slab", titre, ph * 0.125, pw * 0.80))
    c0, c1 = int(ph * 0.22), int(ph * 0.68)
    portrait = p[c0:c1, int(pw * 0.12) : int(pw * 0.88)]
    portrait[:] = (150, 190, 212)
    a, m = subject(n)
    k = portrait.shape[0] * 1.55 / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (a.shape[1], a.shape[0]))
    g = np.clip((cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32) - 120) * 1.35 + 95, 0, 255)
    s = cv2.merge([np.clip(g * 0.78, 0, 255), np.clip(g * 0.92, 0, 255), np.clip(g * 1.02, 0, 255)]).astype(np.uint8)
    paste(portrait, s, m, int(portrait.shape[1] / 2 - a.shape[1] * 0.5), int(portrait.shape[0] * 0.05))
    cv2.rectangle(p, (int(pw * 0.12), c0), (int(pw * 0.88), c1), BLACK, 4)
    draw_text(p, motif, pw // 2, int(ph * 0.705), fit_font("bdl", motif, ph * 0.055, pw * 0.78))
    draw_text(p, mot, pw // 2, int(ph * 0.79), font("slab", ph * 0.07))
    draw_text(p, prime, pw // 2, int(ph * 0.88), font("bdl", ph * 0.055))
    M = cv2.getRotationMatrix2D((pw / 2, ph / 2), -2.5, 1)
    M[0, 2] += x0
    M[1, 2] += y0
    al = cv2.warpAffine(np.full((ph, pw), 255, np.uint8), M, (W, H))
    sh = cv2.GaussianBlur(cv2.warpAffine(np.full((ph, pw), 255, np.uint8), M + np.float32([[0, 0, 12], [0, 0, 14]]), (W, H)), (0, 0), 10)
    paste(o, np.zeros_like(o), cv2.convertScaleAbs(sh, alpha=0.5), 0, 0)
    paste(o, cv2.warpAffine(p, M, (W, H)), al, 0, 0)
    return o


avis = wanted_poster


def sunset(W, H, n, mot="FIN"):
    """The end: a true silhouette (taken from its photo) in front of a drawn sun."""
    yy = np.linspace(0, 1, H)[:, None, None]
    o = (np.array(RED) * (1 - yy) + np.array(YELLOW) * yy).astype(np.uint8) * np.ones((1, W, 1), np.uint8)
    cv2.circle(o, (int(W * 0.5), int(H * 0.66)), int(H * 0.36), (120, 235, 255), -1, cv2.LINE_AA)
    hz = int(H * 0.80)
    o[hz:] = BLACK
    for i in range(7):
        cv2.ellipse(o, (int(W * (0.08 + 0.15 * i)), hz + 6), (int(W * 0.12), int(H * (0.03 + 0.018 * ((i * 5) % 3)))), 0, 180, 360, BLACK, -1, cv2.LINE_AA)
    a, m = subject(n, ouvre=11)
    place(o, a, m, W * 0.5, hz + H * 0.022, H * 0.42, plat=BLACK)
    o[int(hz + H * 0.008) :] = BLACK
    draw_text(o, mot, W // 2, int(H * 0.845), font("slab", H * 0.11), (255, 235, 120))
    panel_border(o, W, H)
    return o


couchant = sunset
