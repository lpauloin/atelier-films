"""lamba.py: the style of the Madagascar film — vibrant collage inspired by the lambahoany (flat colour, patterned border, title band), cutout stickers, painted lettering.
Main views (functions returning a BGR image): carton (A, chapter card: flat colour, two friezes, painted title, illustrations), plein (B, full frame: image edge to edge inside a thin cream border, bottom band for the place name), collage (C: flat colour, one frieze at the bottom, cutout subjects as stickers).
Building blocks: fond (the cloth with its patterned border), frise and bande (pattern strips), autocollant and poser (make and paste a sticker), tirage (photo laid down as a paper print), peint (painted sign lettering), element (cutout illustration), finir (paper grain over the finished image)."""

import cv2, numpy as np, functools, math, os
from PIL import Image, ImageDraw, ImageFont
from atelier.project import D
from atelier.compose import paste

# palette (BGR): laterite, mango, lagoon, indigo, leaf, paper
LAT, MAN, LAG, IND, FEU, PAP, NOI = (46, 87, 226), (40, 190, 250), (170, 170, 30), (110, 45, 38), (80, 140, 40), (228, 240, 246), (30, 24, 22)


def police(t, nom="phosphate"):
    return ImageFont.truetype(
        {"phosphate": "/System/Library/Fonts/Phosphate.ttc", "din": "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"}[nom],
        int(t),
        index=1 if nom == "phosphate" else 0,
    )


@functools.lru_cache(8)
def papier(W, H, g=7):
    """paper/fabric grain: slightly multiplies the image"""
    r = np.random.default_rng(g)
    a = r.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    a = (
        cv2.GaussianBlur(a, (0, 0), 0.8) * 1.4
        + cv2.resize(cv2.GaussianBlur(r.normal(0, 1, (H // 16, W // 16)).astype(np.float32), (0, 0), 2), (W // 2, H // 2), interpolation=cv2.INTER_CUBIC) * 1.2
    )
    tr = (np.sin(np.arange(H // 2)[:, None] * 2.2) + np.sin(np.arange(W // 2)[None] * 2.2)) * 0.5  # weave of the fabric
    return cv2.resize(np.clip(1 + 0.022 * a + 0.012 * tr, 0.85, 1.1), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]


def frise(W, h, c1, c2, c3, motif=0, pas=None):
    """strip of geometric patterns (diamonds, chevrons, teeth) in the manner of lamba cloth / Zafimaniry woodcarving"""
    pas = pas or h
    S = 3
    o = np.zeros((h * S, W * S, 3), np.uint8)
    o[:] = c1
    hh, p = h * S, pas * S
    for i in range(-1, W * S // p + 2):
        x = i * p
        if motif == 0:
            cv2.fillConvexPoly(o, np.int32([(x, hh // 2), (x + p // 2, int(hh * 0.08)), (x + p, hh // 2), (x + p // 2, int(hh * 0.92))]), c2, cv2.LINE_AA)
            cv2.fillConvexPoly(
                o, np.int32([(x + p // 4, hh // 2), (x + p // 2, int(hh * 0.30)), (x + 3 * p // 4, hh // 2), (x + p // 2, int(hh * 0.70))]), c3, cv2.LINE_AA
            )
        elif motif == 1:
            cv2.fillConvexPoly(o, np.int32([(x, hh), (x + p // 2, int(hh * 0.1)), (x + p, hh)]), c2, cv2.LINE_AA)
            cv2.circle(o, (x, int(hh * 0.32)), int(hh * 0.13), c3, -1, cv2.LINE_AA)
        else:
            cv2.polylines(o, [np.int32([(x, int(hh * 0.8)), (x + p // 2, int(hh * 0.2)), (x + p, int(hh * 0.8))])], False, c2, int(hh * 0.16), cv2.LINE_AA)
            cv2.circle(o, (x + p // 2, int(hh * 0.68)), int(hh * 0.09), c3, -1, cv2.LINE_AA)
    return cv2.resize(o, (W, h), interpolation=cv2.INTER_AREA)


@functools.lru_cache(16)
def fond(W, H, coul=LAT, bord=IND, acc=MAN, motif=0):
    """the cloth: flat colour + patterned border on all four sides + thin rule"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = coul
    b = int(H * 0.075)
    f = frise(W, b, bord, acc, PAP, motif)
    o[:b] = f
    o[H - b :] = f[::-1]
    fv = cv2.rotate(frise(H, b, bord, acc, PAP, motif), cv2.ROTATE_90_CLOCKWISE)
    o[:, :b] = fv
    o[:, W - b :] = fv[:, ::-1]
    for k in (0, 1):
        cv2.rectangle(
            o,
            (b + int(H * 0.012) * (k + 1) * 0 + k * int(H * 0.016), b + k * int(H * 0.016)),
            (W - b - k * int(H * 0.016), H - b - k * int(H * 0.016)),
            PAP if k == 0 else bord,
            max(2, int(H * 0.005)),
        )
    # scattering of small tone-on-tone patterns
    c2 = tuple(int(v * 0.88) for v in coul)
    p = int(H * 0.09)
    for j, y in enumerate(range(b + p, H - b - p // 2, p)):
        for x in range(b + p + (p // 2 if j % 2 else 0), W - b - p // 2, p):
            cv2.drawMarker(o, (x, y), c2, cv2.MARKER_DIAMOND, int(p * 0.28), max(2, int(H * 0.004)), cv2.LINE_AA)
    return o


def autocollant(img, m, liseré=0.012, ombre=True):
    """cutout subject -> (premultiplied BGR, alpha) with a white scissor-cut border and a drop shadow"""
    ys, xs = np.where(m > 128)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h = y1 - y0
    e = int(max(6, liseré * max(img.shape[:2]) * 1.6))
    pad = e * 3
    a = cv2.copyMakeBorder(img[y0:y1, x0:x1], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=PAP)
    al = cv2.copyMakeBorder(m[y0:y1, x0:x1], pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    al = cv2.GaussianBlur(al, (0, 0), 1.2)
    dur = (al > 110).astype(np.uint8) * 255
    bl = cv2.dilate(dur, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    bl = cv2.GaussianBlur(bl, (0, 0), e * 0.35)
    bl = np.clip((bl.astype(np.float32) - 110) * 6, 0, 255).astype(np.uint8)  # smoothed outline, as if cut out by hand
    A = al.astype(np.float32)[..., None] / 255
    B = bl.astype(np.float32)[..., None] / 255
    rgb = a.astype(np.float32) * A + np.array(PAP, np.float32) * (1 - A)
    return (rgb * B).astype(np.float32), B[..., 0]


def poser(o, st, cx, cy, haut, angle=0.0, ombre=0.45):
    """pastes the sticker: centre (cx, cy) as fractions, height as a fraction of the image, angle in degrees"""
    return paste.paste_sticker(o, st, cx, cy, haut, angle, ombre)


def tirage(o, img, x, y, w, angle=0.0, marge=0.03):
    """lays down a photo like a paper print (white margin, slight rotation, shadow); x, y = centre, w = width, as fractions"""
    H, W = o.shape[:2]
    pw = int(w * W)
    ph = int(pw * img.shape[0] / img.shape[1])
    mg = int(marge * pw)
    c = paste.with_border(cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA), mg, PAP)
    return poser(o, (c.astype(np.float32), np.ones(c.shape[:2], np.float32)), x, y, c.shape[0] / H, angle, 0.5)


def peint(o, txt, x, y, taille, coul=PAP, ombre=NOI, angle=0.0, nom="phosphate", contour=None):
    """painted sign lettering: solid letters, hard offset shadow (no blur), optional outline"""
    H, W = o.shape[:2]
    T = int(taille * H)
    f = police(T, nom)
    tw = int(f.getlength(txt))
    pad = int(T * 0.5)
    im = Image.new("RGBA", (tw + 2 * pad, int(T * 1.5) + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    dx = int(T * 0.07)
    rgb = lambda c: (c[2], c[1], c[0], 255)
    if ombre is not None:
        d.text((pad + dx, pad + dx), txt, rgb(ombre), font=f, stroke_width=int(T * 0.05) if contour is not None else 0, stroke_fill=rgb(ombre))
    d.text(
        (pad, pad), txt, rgb(coul), font=f, stroke_width=int(T * 0.05) if contour is not None else 0, stroke_fill=rgb(contour) if contour is not None else None
    )
    a = np.array(im)
    st = (a[..., 2::-1].astype(np.float32) * (a[..., 3:4] / 255.0), a[..., 3].astype(np.float32) / 255)
    return poser(o, st, x, y, a.shape[0] / H, angle, 0)


def finir(o):
    H, W = o.shape[:2]
    return np.clip(o.astype(np.float32) * papier(W, H), 0, 255).astype(np.uint8)


PAP = (228, 240, 246)
CRE = PAP


@functools.lru_cache(4)
def _motif():
    return cv2.imread(D + "/visuels/motifs/motif_lamba1.png")


def bande(W, h, k=0):
    """a frieze taken from the generated pattern: k = 0 diamonds, 1 rosettes, 2 chevrons; repeated across the width"""
    m = _motif()
    H0 = m.shape[0]
    y0, y1 = [(0.025, 0.135), (0.20, 0.335), (0.40, 0.50)][k]
    b = m[int(y0 * H0) : int(y1 * H0)]
    e = h / b.shape[0]
    b = cv2.resize(b, None, fx=e, fy=e, interpolation=cv2.INTER_CUBIC if e > 1 else cv2.INTER_AREA)
    return np.hstack([b] * (W // b.shape[1] + 1))[:h, :W]


@functools.lru_cache(64)
def element(nom, lisere=0.03):
    """cutout illustration (visuels/el/nom.png) -> sticker with a cream border"""
    x = cv2.imread(f"{D}/visuels/el/{nom}.png", cv2.IMREAD_UNCHANGED)
    e = int(max(4, lisere * max(x.shape[:2])))
    pad = e * 3
    x = cv2.copyMakeBorder(x, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0, 0))
    al = x[..., 3]
    bl = cv2.dilate((al > 100).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1)))
    bl = np.clip((cv2.GaussianBlur(bl, (0, 0), e * 0.3).astype(np.float32) - 110) * 6, 0, 255) / 255
    A = (al.astype(np.float32) / 255)[..., None]
    return ((x[..., :3].astype(np.float32) * A + np.array(CRE, np.float32) * (1 - A)) * bl[..., None]).astype(np.float32), bl


def carton(W, H, coul, titre, sous=None, els=(), k=0, ctitre=MAN):
    """(A) chapter card: flat colour, two friezes, painted title, illustrations; els = [(name, cx, cy, height, angle)]"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = coul
    b = int(H * 0.11)
    f = bande(W, b, k)
    o[:b] = f
    o[H - b :] = f[::-1]
    g = max(3, int(H * 0.008))
    o[b : b + g] = CRE
    o[H - b - g : H - b] = CRE
    for n, cx, cy, hh, an in els:
        o = poser(o, element(n), cx, cy, hh, an, 0.35)
    o = peint(o, titre, 0.5 if not els else 0.36, 0.47, 0.17, ctitre, NOI)
    if sous:
        o = peint(o, sous, 0.5 if not els else 0.36, 0.62, 0.05, CRE, None, 0.0, "din")
    return o


def plein(img, W, H, lieu=None, coul=IND, marge=0.022):
    """(B) full frame: image edge to edge inside a thin cream border; bottom band for the place name"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = CRE
    m = int(marge * H)
    h, w = img.shape[:2]
    e = max((W - 2 * m) / w, (H - 2 * m) / h)
    a = cv2.resize(img, None, fx=e, fy=e, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LANCZOS4)
    y = (a.shape[0] - (H - 2 * m)) // 2
    x = (a.shape[1] - (W - 2 * m)) // 2
    o[m : H - m, m : W - m] = a[y : y + H - 2 * m, x : x + W - 2 * m]
    if lieu:
        T = int(H * 0.052)
        f = police(T, "din")
        tw = int(f.getlength(lieu))
        bw, bh = tw + int(T * 1.6), int(T * 1.55)
        x0, y0 = int(W * 0.045), H - m - int(H * 0.05) - bh
        cv2.rectangle(o, (x0 + int(T * 0.12), y0 + int(T * 0.12)), (x0 + bw + int(T * 0.12), y0 + bh + int(T * 0.12)), NOI, -1)
        cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), coul, -1)
        cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), CRE, max(2, int(T * 0.07)))
        im = Image.fromarray(o[..., ::-1])
        ImageDraw.Draw(im).text((x0 + bw // 2, y0 + bh // 2 + int(T * 0.06)), lieu, (246, 240, 228), font=f, anchor="mm")
        o = np.array(im)[..., ::-1].copy()
    return o


def collage(W, H, coul, sujets, titre=None, k=1):
    """(C) collage: flat colour + one frieze at the bottom + cutout subjects (stickers); sujets = [(sticker, cx, cy, height, angle)]"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = coul
    b = int(H * 0.09)
    o[H - b :] = bande(W, b, k)
    o[H - b - max(3, int(H * 0.008)) : H - b] = CRE
    for st, cx, cy, hh, an in sujets:
        o = poser(o, st, cx, cy, hh, an, 0.4)
    if titre:
        o = peint(o, titre[0], titre[1], titre[2], titre[3], MAN if coul != MAN else IND, NOI)
    return o


if __name__ == "__main__":
    W, H = 1920, 1080
    L = lambda n: cv2.imread(f"{D}/originaux/{n}.jpg")
    Mq = lambda n: cv2.imread(f"{D}/work/masques/{n}.png", 0)
    a = carton(W, H, LAT, "MADAGASCAR", "OCTOBRE 2012", [("planche1_0", 0.80, 0.52, 0.62, 0), ("planche1_2", 0.66, 0.68, 0.30, 0)])
    b = plein(L("ANT_DSC_1006"), W, H, "SUR LA PISTE DE TSIROANOMANDIDY")
    c = collage(
        W,
        H,
        LAG,
        [
            (autocollant(L("ANTr_DSC_1438"), Mq("ANTr_DSC_1438")), 0.30, 0.50, 0.74, -2.0),
            (autocollant(L("ANT_DSC_1434"), Mq("ANT_DSC_1434")), 0.72, 0.52, 0.66, 2.0),
        ],
        ("TERRE ROUGE", 0.72, 0.12, 0.10),
    )
    d = carton(W, H, IND, "BAOBABS", "MORONDAVA", [("paire_baobabs_cascade_0", 0.78, 0.50, 0.64, 0)], 1)
    cv2.imwrite(D + "/work/style2.jpg", np.vstack([np.hstack([finir(a), finir(b)]), np.hstack([finir(c), finir(d)])]), [1, 90])
