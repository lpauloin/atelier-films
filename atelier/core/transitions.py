"""Transitions that make use of what is INSIDE the photos.

    P(vue, temps, Through(), 1.8)                   transition of a shot

Through(force)        the far distance of the photo opens up, we move forward between its foregrounds, the next photo is
                      behind. A person keeps one single depth from head to feet: they are not distorted.
Neighbor(sens, fond)  the camera pulls back, the photo appears standing in the landscape `fond` (visuels/fonds/<fond>.jpg),
                      it slides to the photo next to it and goes into it. sens: "droite" (right), "gauche" (left),
                      "haut" (up), "bas" (down).

Through needs one depth map per photo (visuels/profondeur), computed once:

    atelier tool transitions NAME...       or, in a program: transitions.prepare(film)

Model: Depth Anything V2 Small, expected in data/profondeur (see docs/data.md); the [ia] extra is required.

Former French names, still valid: Traverse (Through), Voisine (Neighbor), preparer (prepare), calculer (compute),
cle (key), prof (depth), poser (place_quad). `ME` is the folder of the depth maps.
"""

import cv2, numpy as np, math, os, sys, functools
from atelier import project
from atelier.compose import paste
from atelier.core.engine import class_key, smooth, lisse, D  # noqa: F401  (lisse: former name of smooth, still importable from here)

ME = D + "/visuels/profondeur/"


def key(v):
    """Name of the depth map of a view that is not a plain photo: its class, its name and its photos.

    The class goes by its `class_key`: a class renamed to English keeps the files written under its former name.
    """
    return "-".join(str(x) for x in (class_key(v), getattr(v, "nom", ""), getattr(v, "n", ""), *(getattr(v, "ns", None) or ())))


cle = key


def prepare(film):
    """All the depth maps a film asks for: the photos (the style views named "Vue"), and the last frame of the other shots; film = its chapters."""
    from atelier.core.montage import layout

    L = layout(film)[0]
    os.makedirs(ME, exist_ok=True)
    N = [a.vue.n for a, b in zip(L, L[1:]) if isinstance(b.tr, Through) and class_key(a.vue) == "Vue"]
    compute(N)
    K = []
    for a, b in zip(L, L[1:]):
        k = "_" + key(a.vue)
        if isinstance(b.tr, Through) and class_key(a.vue) != "Vue":
            cv2.imwrite(ME + k + ".jpg", a.vue.image(a.t1 - a.t0 + 0.25, a.t1 - a.t0 + 0.5, 1400, 788))
            K.append(k)
    compute(K, True)


preparer = prepare


def compute(noms, images=False):
    """Compute and write the depth maps (<name>.png in visuels/profondeur) of the photos `noms`.

    With `images`, the maps of the frames saved there as <name>.jpg. Loads the depth model.
    """
    import torch
    from atelier.core import photos
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    from PIL import Image

    q = project.DATA + "/profondeur"
    pr = AutoImageProcessor.from_pretrained(q)
    m = AutoModelForDepthEstimation.from_pretrained(q).to("mps").eval()
    os.makedirs(ME, exist_ok=True)
    for n in noms:
        if os.path.exists(ME + n + ".png") and not images:
            continue
        a = cv2.imread(ME + n + ".jpg") if images else photos.photo(n, 1400)
        h, w = a.shape[:2]
        with torch.no_grad():
            d = m(**pr(images=Image.fromarray(a[..., ::-1]), return_tensors="pt").to("mps")).predicted_depth[0].float().cpu().numpy()
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
        r = np.argsort(np.argsort(d.ravel()[::7]))
        s = np.sort(d.ravel()[::7])
        e = np.interp(d, s, np.linspace(0, 1, len(s)))
        l = np.clip((d - s[0]) / (s[-1] - s[0] + 1e-6), 0, 1)
        d = np.float32(0.55 * e + 0.45 * l)
        cv2.imwrite(ME + n + ".png", np.uint8(np.clip(d, 0, 1) * 255))
        print(n, flush=True)


calculer = compute


@functools.lru_cache(12)
def _depth_map(n):
    """The depth map of photo n (0-255), each person brought to one single depth; None if it has not been computed."""
    a = cv2.imread(ME + n + ".png", 0)
    if a is None or n[0] == "_":
        return a
    from atelier.core import photos

    r = photos.IDX.get(n, {})
    h, w = a.shape
    f = a.astype(np.float32)
    o = f.copy()
    V = sorted(r.get("visages") or [], key=lambda v: v[2] * v[3])
    for q in V:  # a person stays whole: the same depth from head to feet, neither cut nor distorted
        x, y, l, t = q[:4]
        x0, x1 = int(max(0, x - 0.5 * l) * w), int(min(1, x + 1.5 * l) * w) + 1
        c = f[int(max(0, y) * h) : int(min(1, y + t) * h) + 1, int(max(0, x) * w) : int(min(1, x + l) * w) + 1]
        if not c.size:
            continue
        m = float(np.median(c))
        y0 = int(max(0, y - 0.45 * t) * h)
        z0, z1 = int(max(0, x - 1.6 * l) * w), int(min(1, x + 2.6 * l) * w) + 1
        g = np.zeros((h, w), np.uint8)
        g[y0:, z0:z1] = (np.abs(f[y0:, z0:z1] - m) < 38) * 255
        g[y0 : int(min(1, y + 1.1 * t) * h), x0:x1] = np.where(f[y0 : int(min(1, y + 1.1 * t) * h), x0:x1] > m - 46, 255, 0)
        k, e = cv2.connectedComponents(g)
        e0 = e[min(h - 1, int((y + t / 2) * h)), min(w - 1, int((x + l / 2) * w))]
        o[(e == e0) & (e0 > 0)] = max(m, 150)
    return cv2.GaussianBlur(o, (0, 0), 1.5).astype(np.uint8)


def depth(vue, t, d, W, H):
    """Depth (0 far, 1 near) framed exactly like the photo, for the view at time t of a shot of duration d."""
    n = getattr(vue, "n", None)
    g = _depth_map(n) if n else None
    if g is None or class_key(vue) != "Vue":
        g = _depth_map("_" + key(vue))
        return (
            np.repeat(np.linspace(0, 1, H, dtype=np.float32)[:, None], W, 1)
            if g is None
            else cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        )
    if g is None:
        return np.repeat(np.linspace(0, 1, H, dtype=np.float32)[:, None], W, 1)
    from atelier.core import photos

    real = photos.photo
    photos.photo = lambda k, L: cv2.resize(cv2.merge([g] * 3), (min(L, 2400), round(min(L, 2400) * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_LINEAR)
    try:
        r = vue.image(t, d, W, H)[..., 0]
    finally:
        photos.photo = real
    return cv2.GaussianBlur(r, (0, 0), W / 900).astype(np.float32) / 255


prof = depth


def zoom(a, z, cx=0.5, cy=0.5):
    """Frame a enlarged z times around the point (cx, cy), given as fractions (edges mirrored)."""
    h, w = a.shape[:2]
    return cv2.warpAffine(a, np.float32([[z, 0, w * cx * (1 - z)], [0, z, h * cy * (1 - z)]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


class Through:
    """Transition through the depth of the photo we leave: its far distance opens first onto the next shot. force = how far we move forward."""

    nom_cle = "Traverse"

    def __init__(s, force=1.0):
        s.f = force

    def __call__(s, pa, pb, A, B, t, e, W, H):
        d = depth(pa.vue, max(0.0, t - pa.t0 + 0.25), pa.t1 - pa.t0 + 0.5, W, H)
        x = smooth(e)
        v = x**1.3
        far = d < np.quantile(d, 0.12)
        yy, xx = np.nonzero(far[::8, ::8])
        cx, cy = (np.clip(xx.mean() * 8 / W, 0.3, 0.7), np.clip(yy.mean() * 8 / H, 0.25, 0.6)) if len(xx) else (0.5, 0.45)  # we move towards the far distance
        z = 1 + s.f * 0.42 * v
        a, q = zoom(A, z, cx, cy), zoom(d, z, cx, cy)  # we move forward: uniform enlargement, hence no distorted face
        th = -0.16 + 1.32 * x
        m = np.clip((q - th) / 0.16 + 0.5, 0, 1)
        m = m * m * (3 - 2 * m)
        b = zoom(B, 1 + 0.16 * (1 - x) ** 1.5, cx, cy).astype(np.float32)
        om = cv2.resize(cv2.GaussianBlur(cv2.resize(m, (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), W / 420), (W, H))
        b *= (1 - 0.42 * om * (1 - x))[..., None]  # the shadow of the foregrounds on the next photo
        return np.clip(a * m[..., None] + b * (1 - m[..., None]), 0, 255).astype(np.uint8)


Traverse = Through


@functools.lru_cache(12)
def _backdrop(f, W, H):
    """The landscape visuels/fonds/<f>.jpg, larger than the frame, slightly blurred and darkened."""
    a = cv2.imread(D + "/visuels/fonds/" + f + ".jpg")
    z = max(W * 1.35 / a.shape[1], H * 1.35 / a.shape[0])
    return cv2.convertScaleAbs(cv2.GaussianBlur(cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC), (0, 0), W / 700), alpha=0.86)


class Neighbor:
    """Transition where the camera pulls back and slides to the next photo, standing next to the first one in a landscape.

    sens: side where the next photo stands ("droite", "gauche", "haut", "bas"); fond: name of the landscape; recul: how far the camera pulls back.
    """

    nom_cle = "Voisine"

    def __init__(s, sens="droite", fond=None, recul=0.55):
        s.s, s.fond, s.r = sens, fond, recul

    def __call__(s, pa, pb, A, B, t, e, W, H):
        return s._pose(A, B, min(1.0, max(0.0, e)), W, H)

    def _pose(s, A, B, e, W, H):
        sx, sy = {"droite": (1, 0), "gauche": (-1, 0), "haut": (0, 1), "bas": (0, -1)}[s.s]
        x = smooth(np.clip((e - 0.10) / 0.80, 0, 1))
        ec = 1.16 if sx else 1.22
        ht = H / W
        b = _backdrop(s.fond, W, H)
        w_ = float(smooth(np.clip(e, 0, 1)))
        z = 1 + s.r * (max(0.0, math.sin(math.pi * w_)) ** 1.25)
        lac = 0.30 * math.sin(math.pi * e) * (1 if e < 0.5 else 1)
        dec = math.sin(2 * math.pi * w_) * 0.10  # pull back, then the gaze runs a little ahead of the move
        cx, cy = sx * ec * x, sy * ec * ht * x
        ya = -sx * dec * 1.3
        pi = sy * dec
        h2, w2 = b.shape[:2]
        mx, my = (w2 - W) / 2, (h2 - H) / 2
        o = b[int(my + sy * -(x - 0.5) * my * 0.8) :, int(mx + sx * (x - 0.5) * mx * 0.8) :][:H, :W].copy()
        for I, px, py in ((A, 0, 0), (B, sx * ec, sy * ec * ht)):
            c = []
            for u, v in ((-0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (-0.5, -0.5)):
                X, Y, Z = px + u - cx, py + v * ht - cy, z
                X, Z = X * math.cos(ya) - (Z) * math.sin(ya) * 0.5, Z + X * math.sin(ya)
                Y, Z = Y - Z * pi * 0.5 * 0, Z + Y * pi
                c.append((W / 2 + X / Z * W, H / 2 - Y / Z * W))
            c = np.float32(c)
            if c[:, 0].max() < 0 or c[:, 0].min() > W or c[:, 1].max() < 0 or c[:, 1].min() > H:
                continue
            o = place_quad(o, I, c)
        return o


Voisine = Neighbor


def place_quad(o, I, c, ombre=0.5, bord=0.010):
    """Photo I laid on the quadrilateral c (top-left, top-right, bottom-right, bottom-left), light edging (bord), soft shadow behind (ombre)."""
    return paste.place_quad(o, I, c, ombre, bord)


poser = place_quad


def main(argv=None):
    """Command line: compute the depth maps of the photos named."""
    noms = list(sys.argv[1:] if argv is None else argv)
    if not noms or noms[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if noms else 1
    compute(noms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
