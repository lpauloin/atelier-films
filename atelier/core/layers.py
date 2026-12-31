"""Prepare a photo in layers: background (subject erased), subject, mask; cropped and graded.

    prepare(n, cadre=None, rapport=16/9, L=4608, lum=None, chaud=0, force=1, plat=False) -> prefix of the files

`cadre` = (x, y, width) as fractions of the photo; without it, the crop is centered on the subject. If a mask
work/masques/<n>.png exists, the subject is separated and the hole it leaves is filled in (inpaint.py): the view
`engine.Photo` can then move the background behind it. `plat=True`: a single layer. The result is kept in work/couches
(created when the first photo is prepared), under a key made of the name and the settings; `read(prefix)` reads it back.

Grading shared by all the photos of a film (`grade`): gentle white balance, levels, saturation evened out between
cameras; `lum` and `chaud` correct it photo by photo.

Parameter names are the ones montages already use as keywords: `cadre` (crop), `rapport` (aspect ratio), `L` (width of
the prepared layers in pixels), `lum` (target brightness), `chaud` (warmth), `force` (strength of the grading),
`plat` (flat: one layer only). Module values: `D` is the folder of the film, `C` its layer cache (work/couches),
`SAT` the saturation every photo is brought towards.

Former French names, still valid: chemin_photo (photo_path), charge (load), masque (mask), mesure_sat
(measure_saturation), etalonner (grade), cadrer (crop), lire (read).
"""

import glob
import cv2, numpy as np, os, json, hashlib
from atelier.core.inpaint import inpaint, remplir  # noqa: F401  (remplir: former name, still importable from here)
from atelier.project import D

C = D + "/work/couches"  # created by the first `prepare` that writes: importing this module touches nothing


def photo_path(n):
    """The file of a photo: an absolute path, a path relative to the film ("visuels/x.png"), or a name in originaux/ with or without its extension."""
    n = str(n)
    if os.path.isabs(n):
        return n
    if "/" in n:
        return f"{D}/{n}"
    f = f"{D}/originaux/{n}"
    if not os.path.exists(f) and "." not in n:
        for x in sorted(glob.glob(glob.escape(f) + ".*")):
            if x.rsplit(".", 1)[1].lower() in ("jpg", "jpeg", "png", "heic", "tif", "tiff"):
                return x
    return f


chemin_photo = photo_path


def load(n):
    """The original image (BGR); FileNotFoundError if it is missing or unreadable."""
    f = photo_path(n)
    a = cv2.imread(f)
    if a is None:
        raise FileNotFoundError(f"photo missing or unreadable: {n} (looked for here: {f})")
    return a


charge = load


def mask(n, forme):
    """The cut-out mask of photo n (work/masques/<n>.png), resized to `forme` = (height, width); None if there is none."""
    m = cv2.imread(f"{D}/work/masques/{os.path.basename(str(n)).rsplit('.', 1)[0]}.png", 0)
    return None if m is None else (m if m.shape == forme else cv2.resize(m, forme[::-1], interpolation=cv2.INTER_LINEAR))


masque = mask


def _expose(a, m=None, lum=None, chaud=0.0, force=1.0):
    """Expose for the subject, open up the shadows without flattening them, lively but natural colors."""
    f = a.astype(np.float32) / 255
    p = cv2.resize(f, (480, int(480 * a.shape[0] / a.shape[1])), interpolation=cv2.INTER_AREA)
    Y = p @ np.array([0.114, 0.587, 0.299], np.float32)
    w = np.ones_like(Y)
    if m is not None and m.mean() > 4:
        w = 0.35 + cv2.resize(m, Y.shape[::-1], interpolation=cv2.INTER_AREA) / 255.0
    med = float(np.exp((np.log(Y + 0.02) * w).sum() / w.sum()) - 0.02)
    target = lum or 0.36
    g = np.clip(np.log(target) / np.log(np.clip(med, 0.02, 0.9)), 0.55, 1.5)
    g = 1 + (g - 1) * (0.8 if lum is None else 1) * force
    lo, hi = np.percentile(p.max(2), 0.3), np.percentile(p.max(2), 99.6)
    lo = min(lo, 0.10)
    hi = max(hi, 0.55)
    f = np.clip((f - lo * 0.8) / (hi - lo * 0.8), 0, 1.0)
    Y = f @ np.array([0.114, 0.587, 0.299], np.float32)
    s = cv2.resize(Y, None, fx=1 / 16, fy=1 / 16, interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.bilateralFilter(s, 0, 0.18, 14), Y.shape[::-1], interpolation=cv2.INTER_LINEAR)  # local lighting
    b2 = np.power(np.clip(b, 1e-3, 1), g)
    r = b2 / np.maximum(b, 1e-3)
    det = np.clip(Y / np.maximum(b, 0.02), 0, 3) ** (0.02 * force)
    f = f * (r * det)[..., None]
    x = np.clip(f, 0, 1.6)
    f = np.where(x > 0.8, 0.8 + 0.2 * np.tanh((x - 0.8) / 0.2), x)  # soft highlights
    f = f + force * 0.10 * f * (1 - f) * (2 * f - 1) * 2  # slight S-curve contrast
    Y = (f @ np.array([0.114, 0.587, 0.299], np.float32))[..., None]
    sat = f.max(2, keepdims=True) - f.min(2, keepdims=True)
    f = Y + (f - Y) * (1 + force * 0.20 * (1 - sat))
    if chaud:
        f = f * np.array([1 - 0.10 * chaud, 1, 1 + 0.07 * chaud], np.float32)
    return np.clip(f * 255 + 0.5, 0, 255).astype(np.uint8)


SAT = 0.46  # target saturation (evens out the four cameras)


def measure_saturation(o):
    """The saturation of an image: the 75th percentile of (max - min) / max over its pixels."""
    q = cv2.resize(o, (240, max(1, int(240 * o.shape[0] / o.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return float(np.percentile((q.max(2) - q.min(2)) / (q.max(2) + 0.05), 75))


mesure_sat = measure_saturation


def grade(a, m=None, lum=None, chaud=0.0, force=1.0):
    """Gentle white balance on the neutral areas (clouds, rock, mist), exposure, then saturation brought towards a common value."""
    p = cv2.resize(a, (240, max(1, int(240 * a.shape[0] / a.shape[1]))), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    mx, mn = p.max(2), p.min(2)
    Y = p @ np.array([0.114, 0.587, 0.299], np.float32)
    neutral = ((mx - mn) < 0.10) & (Y > 0.25) & (Y < 0.92)
    if neutral.mean() > 0.04:
        c = p[neutral].mean(0)
        g = np.clip((c.mean() / c) ** 0.6, 0.955, 1.045)
        a = np.clip(a.astype(np.float32) * g, 0, 255).astype(np.uint8)
    o = _expose(a, m, lum, chaud, force)
    k = float(np.clip((SAT / max(measure_saturation(o), 0.05)) ** 0.5, 0.90, 1.15))
    if abs(k - 1) > 0.02:
        f = o.astype(np.float32)
        Yo = (f @ np.array([0.114, 0.587, 0.299], np.float32))[..., None]
        o = np.clip(Yo + (f - Yo) * k + 0.5, 0, 255).astype(np.uint8)
    return o


etalonner = grade


def crop(n, a, m, rapport, cadre):
    """The crop (x, y, width, height in pixels) of image a at aspect ratio `rapport`: the given `cadre`, otherwise centered on the masked subject."""
    h, w = a.shape[:2]
    if cadre:
        x, y, l = cadre
        l = l * w
        return int(x * w), int(y * h), int(l), int(l / rapport)
    l = min(w, h * rapport)
    H = l / rapport
    x, y = (w - l) / 2, (h - H) / 2
    if m is not None and m.mean() > 1:
        s = cv2.resize(m, (300, 300 * h // w), interpolation=cv2.INTER_AREA) > 100
        ys, xs = np.where(s)
        if len(ys):
            k = w / 300
            t, b, g, d = ys.min() * k, ys.max() * k, xs.min() * k, xs.max() * k
            y = np.clip(t - 0.10 * H if b - t > 0.8 * H else (t + b) / 2 - 0.53 * H, 0, h - H)
            x = np.clip((g + d) / 2 - l / 2, 0, w - l)
    return int(x), int(y), int(l), int(H)


cadrer = crop


def prepare(n, cadre=None, rapport=16 / 9, L=4608, lum=None, chaud=0.0, force=1.0, plat=False):
    """Prepare the layers of photo n once and return the prefix of their files in work/couches (see the module documentation)."""
    key = hashlib.md5(json.dumps([str(n), cadre, round(rapport, 4), L, lum, chaud, force, plat, 8]).encode()).hexdigest()[:10]
    b = f"{C}/{str(n).replace(chr(47), chr(95))}_{key}"
    if os.path.exists(b + "_ok"):
        return b
    a = load(n)
    os.makedirs(C, exist_ok=True)
    m = mask(n, a.shape[:2])
    x, y, w, h = crop(n, a, m, rapport, cadre)
    x, y = max(0, min(x, a.shape[1] - w)), max(0, min(y, a.shape[0] - h))
    m0 = m
    a = a[y : y + h, x : x + w]
    m = None if m is None else m[y : y + h, x : x + w]
    H = round(L / rapport / 2) * 2
    it = cv2.INTER_AREA if w > L else cv2.INTER_LANCZOS4
    a = cv2.resize(a, (L, H), interpolation=it)
    m = None if m is None else cv2.resize(m, (L, H), interpolation=cv2.INTER_AREA if w > L else cv2.INTER_LINEAR)
    a = grade(a, m, lum, chaud, force)
    a = cv2.addWeighted(a, 1.18, cv2.GaussianBlur(a, (0, 0), 1.4 * max(1, L / w)), -0.18, 0)
    if not plat and m is not None and 0.004 < (m > 128).mean() < 0.80:
        T = cv2.dilate(cv2.resize(m, (L // 4, H // 4), interpolation=cv2.INTER_AREA), np.ones((9, 9), np.uint8))
        T = cv2.resize(T, (L, H), interpolation=cv2.INTER_LINEAR) > 10
        i = inpaint(a, T)
        k = cv2.GaussianBlur(cv2.resize(T.astype(np.float32), (L // 2, H // 2)), (0, 0), 3)
        k = cv2.resize(k, (L, H))[..., None]
        background = (a * (1 - k) + i * k).astype(np.uint8)
        background[T] = i[T]
        m = np.clip((m.astype(np.float32) - 20) * 255 / 215, 0, 255).astype(np.uint8)
        cv2.imwrite(b + "_f.jpg", background, [1, 95])
        cv2.imwrite(b + "_m.png", m, [16, 1])
    cv2.imwrite(b + "_a.jpg", a, [1, 96])
    open(b + "_ok", "w").close()
    return b


def read(b):
    """The layers written by `prepare` under prefix b: (whole image, background or None, mask or None)."""
    a = cv2.imread(b + "_a.jpg")
    f = cv2.imread(b + "_f.jpg") if os.path.exists(b + "_f.jpg") else None
    return a, f, cv2.imread(b + "_m.png", 0) if f is not None else None


lire = read
