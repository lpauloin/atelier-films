"""cloth_motifs.py: the style of the Madagascar film — vibrant collage inspired by the lambahoany (flat colour, patterned border, title band), cutout stickers, painted lettering.
Main views (functions returning a BGR image): title_card (A, chapter card: flat colour, two friezes, painted title, illustrations), full (B, full frame: image edge to edge inside a thin cream border, bottom band for the place name), collage (C: flat colour, one frieze at the bottom, cutout subjects as stickers).
Building blocks: background (the cloth with its patterned border), frieze and band (pattern strips), sticker and lay (make and paste a sticker), photo_print (photo laid down as a paper print), painted (painted sign lettering), element (cutout illustration), finish (paper grain over the finished image)."""

import cv2, numpy as np, functools, math, os
from PIL import Image, ImageDraw, ImageFont
from atelier.project import D
from atelier.text import glyphs
from atelier.compose import paste, stickers
from atelier.textures import cloth

# palette (BGR): laterite, mango, lagoon, indigo, leaf, paper
LATERITE, MANGO, LAGOON, IND, LEAF_GREEN, PAP, BLK = (46, 87, 226), (40, 190, 250), (170, 170, 30), (110, 45, 38), (80, 140, 40), (228, 240, 246), (30, 24, 22)


font = glyphs.named_font  # font(t, name="phosphate"): the system font `name` ("phosphate" or "din") at t pixels


paper_stock = cloth.weave_grain  # paper/fabric grain: slightly multiplies the image


def frieze(W, h, c1, c2, c3, motif=0, step=None):
    """strip of geometric patterns (diamonds, chevrons, teeth) in the manner of lamba cloth / Zafimaniry woodcarving"""
    step = step or h
    S = 3
    o = np.zeros((h * S, W * S, 3), np.uint8)
    o[:] = c1
    hh, p = h * S, step * S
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
def background(W, H, colour=LATERITE, border=IND, acc=MANGO, motif=0):
    """the cloth: flat colour + patterned border on all four sides + thin rule"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = colour
    b = int(H * 0.075)
    f = frieze(W, b, border, acc, PAP, motif)
    o[:b] = f
    o[H - b :] = f[::-1]
    fv = cv2.rotate(frieze(H, b, border, acc, PAP, motif), cv2.ROTATE_90_CLOCKWISE)
    o[:, :b] = fv
    o[:, W - b :] = fv[:, ::-1]
    for k in (0, 1):
        cv2.rectangle(
            o,
            (b + int(H * 0.012) * (k + 1) * 0 + k * int(H * 0.016), b + k * int(H * 0.016)),
            (W - b - k * int(H * 0.016), H - b - k * int(H * 0.016)),
            PAP if k == 0 else border,
            max(2, int(H * 0.005)),
        )
    # scattering of small tone-on-tone patterns
    c2 = tuple(int(v * 0.88) for v in colour)
    p = int(H * 0.09)
    for j, y in enumerate(range(b + p, H - b - p // 2, p)):
        for x in range(b + p + (p // 2 if j % 2 else 0), W - b - p // 2, p):
            cv2.drawMarker(o, (x, y), c2, cv2.MARKER_DIAMOND, int(p * 0.28), max(2, int(H * 0.004)), cv2.LINE_AA)
    return o


def sticker(img, m, edging=0.012, shadow=True):
    """cutout subject -> (premultiplied BGR, alpha) with a white scissor-cut border"""
    return stickers.cut_out(img, m, edging, PAP)


def lay(o, st, cx, cy, height, angle=0.0, shadow=0.45):
    """pastes the sticker: centre (cx, cy) as fractions, height as a fraction of the image, angle in degrees"""
    return paste.paste_sticker(o, st, cx, cy, height, angle, shadow)


def photo_print(o, img, x, y, w, angle=0.0, margin=0.03):
    """lays down a photo like a paper print (white margin, slight rotation, shadow); x, y = centre, w = width, as fractions"""
    return stickers.lay_print(o, img, x, y, w, angle, margin, PAP)


def painted(o, txt, x, y, size, colour=PAP, shadow=BLK, angle=0.0, name="phosphate", contour=None):
    """painted sign lettering: solid letters, hard offset shadow (no blur), optional outline"""
    H = o.shape[0]
    st = glyphs.paint_sticker(txt, int(size * H), colour, shadow, name, contour)
    return lay(o, st, x, y, st[1].shape[0] / H, angle, 0)


def finish(o):
    """the image seen through the grain of the cloth"""
    return cloth.grain_over(o)


PAP = (228, 240, 246)


@functools.lru_cache(4)
def _motif():
    return cv2.imread(D + "/visuals/motifs/motif_lamba1.png")


def band(W, h, k=0):
    """a frieze taken from the generated pattern: k = 0 diamonds, 1 rosettes, 2 chevrons; repeated across the width"""
    m = _motif()
    H0 = m.shape[0]
    y0, y1 = [(0.025, 0.135), (0.20, 0.335), (0.40, 0.50)][k]
    b = m[int(y0 * H0) : int(y1 * H0)]
    e = h / b.shape[0]
    b = cv2.resize(b, None, fx=e, fy=e, interpolation=cv2.INTER_CUBIC if e > 1 else cv2.INTER_AREA)
    return np.hstack([b] * (W // b.shape[1] + 1))[:h, :W]


@functools.lru_cache(64)
def element(name, edging=0.03):
    """cutout illustration (visuals/el/name.png) -> sticker with a cream border"""
    return stickers.from_cutout_image(cv2.imread(f"{D}/visuals/el/{name}.png", cv2.IMREAD_UNCHANGED), edging, PAP)


def title_card(W, H, colour, title, subtitle=None, elements=(), k=0, title_colour=MANGO):
    """(A) chapter card: flat colour, two friezes, painted title, illustrations; elements = [(name, cx, cy, height, angle)]"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = colour
    b = int(H * 0.11)
    f = band(W, b, k)
    o[:b] = f
    o[H - b :] = f[::-1]
    g = max(3, int(H * 0.008))
    o[b : b + g] = PAP
    o[H - b - g : H - b] = PAP
    for n, cx, cy, hh, an in elements:
        o = lay(o, element(n), cx, cy, hh, an, 0.35)
    o = painted(o, title, 0.5 if not elements else 0.36, 0.47, 0.17, title_colour, BLK)
    if subtitle:
        o = painted(o, subtitle, 0.5 if not elements else 0.36, 0.62, 0.05, PAP, None, 0.0, "din")
    return o


def full(img, W, H, place=None, colour=IND, margin=0.022):
    """(B) full frame: image edge to edge inside a thin cream border; bottom band for the place name"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = PAP
    m = int(margin * H)
    h, w = img.shape[:2]
    e = max((W - 2 * m) / w, (H - 2 * m) / h)
    a = cv2.resize(img, None, fx=e, fy=e, interpolation=cv2.INTER_AREA if e < 1 else cv2.INTER_LANCZOS4)
    y = (a.shape[0] - (H - 2 * m)) // 2
    x = (a.shape[1] - (W - 2 * m)) // 2
    o[m : H - m, m : W - m] = a[y : y + H - 2 * m, x : x + W - 2 * m]
    if place:
        T = int(H * 0.052)
        f = font(T, "din")
        tw = int(f.getlength(place))
        bw, bh = tw + int(T * 1.6), int(T * 1.55)
        x0, y0 = int(W * 0.045), H - m - int(H * 0.05) - bh
        cv2.rectangle(o, (x0 + int(T * 0.12), y0 + int(T * 0.12)), (x0 + bw + int(T * 0.12), y0 + bh + int(T * 0.12)), BLK, -1)
        cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), colour, -1)
        cv2.rectangle(o, (x0, y0), (x0 + bw, y0 + bh), PAP, max(2, int(T * 0.07)))
        im = Image.fromarray(o[..., ::-1])
        ImageDraw.Draw(im).text((x0 + bw // 2, y0 + bh // 2 + int(T * 0.06)), place, (246, 240, 228), font=f, anchor="mm")
        o = np.array(im)[..., ::-1].copy()
    return o


def collage(W, H, colour, subjects, title=None, k=1):
    """(C) collage: flat colour + one frieze at the bottom + cutout subjects (stickers); subjects = [(sticker, cx, cy, height, angle)]"""
    o = np.zeros((H, W, 3), np.uint8)
    o[:] = colour
    b = int(H * 0.09)
    o[H - b :] = band(W, b, k)
    o[H - b - max(3, int(H * 0.008)) : H - b] = PAP
    for st, cx, cy, hh, an in subjects:
        o = lay(o, st, cx, cy, hh, an, 0.4)
    if title:
        o = painted(o, title[0], title[1], title[2], title[3], MANGO if colour != MANGO else IND, BLK)
    return o


if __name__ == "__main__":
    W, H = 1920, 1080
    L = lambda n: cv2.imread(f"{D}/originals/{n}.jpg")
    Mq = lambda n: cv2.imread(f"{D}/work/masks/{n}.png", 0)
    a = title_card(W, H, LATERITE, "MADAGASCAR", "OCTOBRE 2012", [("sheet1_0", 0.80, 0.52, 0.62, 0), ("sheet1_2", 0.66, 0.68, 0.30, 0)])
    b = full(L("ANT_DSC_1006"), W, H, "SUR LA PISTE DE TSIROANOMANDIDY")
    c = collage(
        W,
        H,
        LAGOON,
        [
            (sticker(L("ANTr_DSC_1438"), Mq("ANTr_DSC_1438")), 0.30, 0.50, 0.74, -2.0),
            (sticker(L("ANT_DSC_1434"), Mq("ANT_DSC_1434")), 0.72, 0.52, 0.66, 2.0),
        ],
        ("TERRE ROUGE", 0.72, 0.12, 0.10),
    )
    d = title_card(W, H, IND, "BAOBABS", "MORONDAVA", [("pair_baobabs_waterfall_0", 0.78, 0.50, 0.64, 0)], 1)
    cv2.imwrite(D + "/work/style2.jpg", np.vstack([np.hstack([finish(a), finish(b)]), np.hstack([finish(c), finish(d)])]), [1, 90])
