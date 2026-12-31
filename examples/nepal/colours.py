"""colours.py: the color grading of the film. Each photo is measured once at small size (same result at every size): white balance, levels without clipping anything, opened shadows, local contrast, measured sharpening."""
import cv2, numpy as np, functools, math
from atelier.core import photos
MANUAL = {"L_DSCF9151": (.74, 1.0, 1.30), "L_DSCF9155": (.84, 1.0, 1.16)}                                                                        # dawns too blue to offer a reference grey
STRENGTH = {"L_DSCF9141": 0., "L_DSCF9144": 0., "L_DSCF9147": 0., "L_DSCF8872": .10, "L_DSCF9307": .10, "L_DSCF9151": .45, "L_DSCF9155": .45, "L_DSCF9170": .3, "L_DSCF9159": .5, "L_DSCF9160": .5, "L_DSCF9397": .30, "L_DSCF9454": .15, "L_DSCF9403": .3, "L_DSCF9394": .3}   # dawn stays slightly blue, the gold of the temples stays warm
HAZY = {"L_DSCF9140", "L_DSCF9141", "L_DSCF9144", "L_DSCF9147", "S_P1070344", "L_DSCF9094", "L_DSCF9080", "L_DSCF9124"}                                                 # real mist stays soft
def _lin(f): return np.power(f, 2.2)
def _dev(f): return np.power(np.maximum(f, 0), 1 / 2.2)
def shoulder(x, k=.80):
    """above k, the light rolls off towards 1 without ever reaching it: sky and snow keep their texture"""
    d = 1 - k; return np.where(x > k, k + d * (1 - np.exp(-(np.maximum(x, k) - k) / d)), x)
@functools.lru_cache(400)
def measurements(n):
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(f"{photos.D}/originals/{photos.FILES[n]}")).convert("RGB"); im.thumbnail((640, 640)); f = np.asarray(im)[..., ::-1].astype(np.float32) / 255
    if photos.ROT.get(n): f = np.rot90(f, photos.ROT[n])
    L = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_BGR2LAB); l, c = L[..., 0], np.hypot(L[..., 1], L[..., 2]); m = (l > 22) & (l < 93) & (c < 20) & (f.max(2) < .985); g = np.ones(3, np.float32)
    if m.mean() > .02:                                                 # the greys of the photo (stone, snow, cloud, mist): they are the ones that must be neutral
        s = m & (c <= np.quantile(c[m], .5)); bl = (l > 80) & (l < 98) & (c < 9) & (f.max(2) < .995)
        if bl.mean() > .012 and n not in STRENGTH: s = bl                    # clouds or snow: the best reference; the blue haze of the distance is not one
        q = np.median(_lin(f[s]), 0); q = np.maximum(q, 1e-3); k = STRENGTH.get(n, .60) * min(1., m.mean() / .10); g = np.clip((q.mean() / q) ** k, .86, 1.18)
    if n in MANUAL: g = np.float32(MANUAL[n])
    b = _dev(_lin(f) * g); y = b @ np.float32((.114, .587, .299)); lo, me, hi = np.percentile(y, (.6, 50, 99.5)); lo = min(lo, .06 if n in HAZY else .17); y0 = cv2.cvtColor((f * 255).astype(np.uint8), cv2.COLOR_BGR2GRAY); sharpness = float(np.percentile(np.abs(cv2.Laplacian(y0, cv2.CV_32F)), 96)); return g, float(lo), float(me), float(hi), sharpness
def improve(a, n):
    g, lo, me, hi, sharpness = measurements(n); f = a.astype(np.float32) / 255; f = _dev(_lin(f) * g); f = (f - lo * .85) / (1 - lo * .85); hi = (hi - lo * .85) / (1 - lo * .85); me = max(.05, (me - lo * .85) / (1 - lo * .85)); f = np.maximum(f, 0) * min(1.32, .95 / max(hi, .3)); me = min(.9, me * min(1.32, .95 / max(hi, .3)))
    y = f @ np.float32((.114, .587, .299)); h, w = y.shape; k = max(1, round(max(h, w) / 400)); p = cv2.resize(y, (w // k, h // k), interpolation=cv2.INTER_AREA); r = 14                                                          # smoothed base that preserves edges (guided filter)
    bo = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1)); mu = bo(p); va = bo(p * p) - mu * mu; A = va / (va + .006); B = mu * (1 - A); base = cv2.resize(bo(A), (w, h)) * y + cv2.resize(bo(B), (w, h)); base = np.maximum(base, 1e-3)
    ga = float(np.clip(math.log(.45) / math.log(me), .74, 1.10)); om = np.clip((.42 - base) / .42, 0, 1); nb = np.power(base, ga) * (1 + .38 * om * (1 - om) * 2); de = (y / base); de = np.power(np.clip(de, .3, 3), 1.10 if n in HAZY else 1.22); ny = nb * de; ny = ny + .10 * np.sin(2 * np.pi * np.clip(ny, 0, 1)) * -.45
    f = f * (ny / np.maximum(y, 1e-3))[..., None]; f = np.where(np.isfinite(f), f, 0); gr = (f @ np.float32((.114, .587, .299)))[..., None]; ch = f.max(2, keepdims=True) - f.min(2, keepdims=True); f = gr + (f - gr) * (1 + .16 * np.clip(1 - ch * 1.6, 0, 1))      # dull colors lifted a little, vivid ones left alone
    f = shoulder(f); s = max(.6, max(h, w) / 1900); q = float(np.clip(.95 - sharpness / 60, .30, .85)); d = f - cv2.GaussianBlur(f, (0, 0), s); f = f + q * np.clip(d, -.09, .09); return (np.clip(f, 0, 1) * 255 + .5).astype(np.uint8)
photos.IMPROVE = improve; photos.photo.cache_clear()
