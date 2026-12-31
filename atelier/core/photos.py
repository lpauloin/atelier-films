"""The photos of a film: reading, gentle grading, framing on the subject, pasting, cut-outs.

On import, reads the index of the film (work/index.jsonl, written by `atelier index`):
    FICH   short name -> file of originaux/; a visual visuels/x.png is named "V_x"
    IDX    short name -> record (date; visages, gens, att, obj: boxes x, y, w, h as fractions of the image, for the
           faces, the people, the attention areas and the objects; beau: beauty score)
    ROT    work/rotations.json: photos lying on their side, to be set upright, {name: quarter turns}
    MIEUX  a hook for a film: MIEUX(image, name) -> image, used instead of the gentle grading `soft_grade`
           (`import atelier.image.grade` sets it)

    photo(n, L)                    the graded photo, long side L pixels (kept in memory)
    subject(n), center(n)          box and center of the subject: the faces, otherwise the object, otherwise the attention area
    framing(n, proportion)         (cx, cy, largest zoom) such that no face and no cut-out subject is cropped
    view(a, W, H, cx, cy, z, my)   fills a W x H frame, centered on (cx, cy), zoom z
    paste(o, img, mask, x, y)      pastes an image through its mask, clipped at the edges
    mask(w, h, points)             smoothed polygon mask
    cutout(n, h)                   the cut-out subject (work/masques/n.png), its mask and its shadow
    ink_mask(W, H, e)              mask of spreading ink, for transitions

Former French names, still valid: etalon (soft_grade), sujet (subject), centre (center), cadre (framing), vue (view),
coller (paste), masque (mask), detoure (cutout), tache (ink_mask). `D` is the folder of the film.
"""

from atelier import project  # noqa: F401  (imported first: it sets the film of this process)
import cv2, numpy as np, functools, json, math, os
from PIL import Image, ImageOps
from atelier.core import engine
from atelier.core.engine import lisse, sort, ecrire, largeur, D  # noqa: F401  (handed on to the styles that do `from atelier.core.photos import *`)


def _listdir(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


FICH = {f.rsplit(".", 1)[0]: f for f in _listdir(D + "/originaux") if not f.startswith(".")}  # short name -> file in originaux/
FICH.update({"V_" + f[:-4]: "../visuels/" + f for f in _listdir(D + "/visuels") if f.endswith(".png")})  # made visuals: named "V_xxx", no automatic levels
IDX = {}
if os.path.exists(D + "/work/index.jsonl"):
    for l in open(D + "/work/index.jsonl"):
        r = json.loads(l)
        IDX[r["f"].rsplit(".", 1)[0]] = r
ROT = (
    json.load(open(D + "/work/rotations.json")) if os.path.exists(D + "/work/rotations.json") else {}
)  # photos lying on their side with no orientation tag: {name: counter-clockwise quarter turns}


def _rotate_box(b, k):
    """Box b = [x, y, w, h, ...] after k counter-clockwise quarter turns of its photo."""
    x, y, w, h = b[:4]
    return [[x, y, w, h], [y, 1 - x - w, h, w], [1 - x - w, 1 - y - h, w, h], [1 - y - h, x, h, w]][k % 4] + list(b[4:])


for _n, _k in ROT.items():
    if _n in IDX:
        _r = IDX[_n]
        for _c in ("visages", "gens", "att", "obj"):
            _r[_c] = [_rotate_box(b, _k) for b in (_r.get(_c) or [])]
        if _k % 2 and "w" in _r:
            _r["w"], _r["h"] = _r["h"], _r["w"]
        if _k % 2 and "W" in _r:
            _r["W"], _r["H"] = _r["H"], _r["W"]
MIEUX = None  # a film can plug an enhancement in here: MIEUX(image, name) -> image


def soft_grade(a):
    """Gentle levels: many photos are dark and gray (overcast sky); the ice must not be blown out."""
    f = a.astype(np.float32) / 255
    l = cv2.cvtColor(cv2.resize(f, (320, 213)), cv2.COLOR_BGR2GRAY)
    lo, me, hi = np.percentile(l, [0.7, 50, 99.6])
    lo = min(lo, 0.07)
    g = min(1.38, 0.97 / max(hi, 0.3))
    f = np.clip((f - lo * 0.8) * g / (1 - lo * 0.8) * 1.0, 0, None)
    me = max(0.05, (me - lo * 0.8) * g)
    ga = float(np.clip(math.log(0.44) / math.log(min(0.9, me)), 0.72, 1.0))
    f = np.clip(f, 0, 1) ** ga
    gr = f.mean(2, keepdims=True)
    f = gr + (f - gr) * 1.10
    f = (f - 0.5) * 1.05 + 0.5
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)


etalon = soft_grade


@functools.lru_cache(10)
def photo(n, L):
    """The graded photo n, upright, long side L pixels (kept in memory). A visual "V_x" is not graded; `MIEUX`, when set, replaces the grading."""
    im = ImageOps.exif_transpose(Image.open(f"{D}/originaux/{FICH[n]}")).convert("RGB")
    k = L / max(im.size)
    if k < 1 or n.startswith("V_"):
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    a = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    if ROT.get(n):
        a = np.ascontiguousarray(np.rot90(a, ROT[n]))
    if MIEUX and not n.startswith("V_"):
        return MIEUX(a, n)
    if n.startswith("V_"):
        return (
            cv2.addWeighted(a, 1.35, cv2.GaussianBlur(a, (0, 0), max(1.0, k * 0.9)), -0.35, 0) if k > 1.2 else a
        )  # made visual: enlarged, slightly sharpened, no automatic levels
    return soft_grade(a)


def subject(n):
    """Box (x, y, w, h) of the subject, origin at the top left: the faces, otherwise the object, otherwise the attention area."""
    r = IDX.get(n, {})
    v = r.get("visages") or []
    if v:
        x0 = min(b[0] for b in v)
        y0 = min(b[1] for b in v)
        x1 = max(b[0] + b[2] for b in v)
        y1 = max(b[1] + b[3] for b in v)
        return (x0, y0, x1 - x0, y1 - y0)
    b = (r.get("obj") or r.get("att") or [[0.3, 0.3, 0.4, 0.4]])[0]
    return tuple(b)


sujet = subject


def center(n):
    """The center (x, y) of the subject of photo n, as fractions of the image."""
    x, y, w, h = subject(n)
    return x + w / 2, y + h / 2


centre = center


def view(a, W, H, cx=0.5, cy=0.5, z=1.0, my=0):
    """A W x H frame filled by the image, centered on (cx, cy), zoom z.

    my = pixels hidden at the top and at the bottom (letterbox bars) under which the image may slide.
    """
    h, w = a.shape[:2]
    S = max(W / w, H / h) * z
    tx = min(0, max(W - S * w, W / 2 - S * cx * w))
    ty = min(my, max(H - S * h - my, H / 2 - S * cy * h))
    return cv2.warpAffine(
        a, np.float32([[S, 0, tx], [0, S, ty]]), (W, H), flags=cv2.INTER_AREA if S < 0.6 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


vue = view


def paste(o, img, m, x, y):
    """Paste img on o through its mask m (0-255), top-left corner at (x, y); what falls outside o is clipped, not refused. Returns o."""
    H, W = o.shape[:2]
    h, w = img.shape[:2]
    a0, b0, a1, b1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if a1 <= a0 or b1 <= b0:
        return o
    im = img[b0 - y : b1 - y, a0 - x : a1 - x]
    mm = cv2.merge([m[b0 - y : b1 - y, a0 - x : a1 - x]] * 3)
    r = o[b0:b1, a0:a1]
    o[b0:b1, a0:a1] = cv2.add(cv2.multiply(im, mm, scale=1 / 255), cv2.multiply(r, 255 - mm, scale=1 / 255))
    return o


coller = paste


def mask(w, h, pts):
    """A w x h mask (0-255) of the polygon `pts`, with smooth edges."""
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.int32(np.round(np.array(pts) * 16))], 255, lineType=cv2.LINE_AA, shift=4)
    return m


masque = mask


@functools.lru_cache(8)
def cutout(n, h):
    """The cut-out subject of photo n (work/masques/n.png) at height h: (image, mask, soft shadow to lay under it)."""
    a = photo(n, 3000)
    m = cv2.imread(f"{D}/work/masques/{n}.png", 0)
    m = cv2.resize(m, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
    x, y, w, hh = cv2.boundingRect((m > 40).astype(np.uint8))
    a, m = a[y : y + hh, x : x + w], m[y : y + hh, x : x + w]
    k = h / hh
    sz = (max(1, round(w * k)), h)
    a = cv2.resize(a, sz, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    m = cv2.resize(m, sz, interpolation=cv2.INTER_AREA)
    o = cv2.resize(m, (sz[0], max(2, h // 7)), interpolation=cv2.INTER_AREA)
    o = cv2.copyMakeBorder(o, h // 5, h // 5, h // 4, h // 4, cv2.BORDER_CONSTANT, value=0)
    o = cv2.GaussianBlur(o, (0, 0), h / 26)
    return a, m, o


detoure = cutout


def _noise(W, H, g, ech):
    """A smooth random field (0-1) of W x H, seed g, grain size `ech` pixels."""
    r = np.random.default_rng(g)
    return cv2.resize(r.random((max(2, H // ech), max(2, W // ech))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)


_bruit = _noise


@functools.lru_cache(6)
def _ink_field(W, H, g=11):
    x = np.linspace(-1, 1, W)[None]
    y = np.linspace(-1, 1, H)[:, None]
    return (np.sqrt(x * x + y * y) / 1.42 * 0.62 + _noise(W, H, g, max(8, W // 28)) * 0.30 + _noise(W, H, g + 1, max(4, W // 110)) * 0.08).astype(np.float32)


_tache = _ink_field


def ink_mask(W, H, e, g=11):
    """Mask of ink spreading from the center (0-255) as e goes from 0 to 1, and its fringe."""
    v = _ink_field(W, H, g)
    x = np.clip((e * 1.12 - v) / 0.05, 0, 1)
    return (x * 255).astype(np.uint8), (np.clip(1 - np.abs(x - 0.5) * 2, 0, 1) * 255).astype(np.uint8)


tache = ink_mask


@functools.lru_cache(400)
def framing(n, ap):
    """-> (cx, cy, zmax): center of the subject and largest zoom that keeps the faces (hair included) or the animal (box of its mask) whole
    inside the visible band; ap = aspect ratio of the frame."""
    v = IDX.get(n, {}).get("visages") or []
    p = f"{D}/work/masques/{n}.png"
    if v:
        hm = max(b[3] for b in v)
        wm = max(b[2] for b in v)
        x0, y0, x1, y1 = (
            min(b[0] for b in v) - 0.5 * wm,
            min(b[1] for b in v) - 0.75 * hm,
            max(b[0] + b[2] for b in v) + 0.5 * wm,
            max(b[1] + b[3] for b in v) + 0.45 * hm,
        )
    elif os.path.exists(p):
        m = cv2.imread(p, 0)
        x, y, w, h = cv2.boundingRect((m > 60).astype(np.uint8))
        H0, W0 = m.shape
        x0, y0, x1, y1 = x / W0 - 0.04, y / H0 - 0.05, (x + w) / W0 + 0.04, (y + h) / H0 + 0.05
    else:
        x, y, w, h = subject(n)
        x0, y0, x1, y1 = x, y, x + w, y + h
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(1, x1), min(1, y1)
    band = min(1.0, ap / (engine.BANDES or 1.778))
    return (x0 + x1) / 2, (y0 + y1) / 2, max(1.0, min(band / max(0.05, y1 - y0), 1 / max(0.05, x1 - x0)))


cadre = framing
