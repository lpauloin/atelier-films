"""Rescue photos that are too dark, too bright, turned blue by the flash or soft, without hardening faces.

    atelier enhance NAME [NAME ...]

NAME: short name of a photo of originaux/ (DSCF1234). Writes work/ameliore_controle.jpg: for each photo,
the image before (with no grading at all) beside the image after, two photos per row.

Above all a library, to plug into a style or a montage:

    from atelier.core import photos
    from atelier.image import ameliorer
    photos.MIEUX = ameliorer.improve            # every photo read by the engine then goes through `improve`

(`atelier.image.grade` does the same job in another way and plugs itself in: do not use both.)

What `improve(image, name)` does, in order: denoising of dark photos (before brightening, otherwise the
noise comes up in blotches), blue cast of the flash removed, levels, shadows lifted more than highlights,
skin tones held back (`soften_skin`), deconvolution of soft photos (`deconvolve`), a slight final firming.

- the sharpness of each photo is read in work/net.json (made by `atelier contact_sheets`): below 7 the photo is
  soft and goes through `deconvolve`; without that file, no deconvolution;
- the sensitivity (field "iso" of the index) holds the deconvolution back, as it would bring out the grain;
- a style may replace `enhance.peau` with its own function: `improve` calls the one of the module.

Old names, still valid: mieux (improve), peau (soften_skin), net (deconvolve).

To fix one day (left as it is so that no image of the finished films changes): the denoising and the final
firming have a fixed radius in pixels, hence slightly stronger in 720p than in 4K.
"""

import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

from atelier import project

LUMA = np.array([0.114, 0.587, 0.299], np.float32)  # weights of blue, green and red in the light of a point
DARK = 0.26  # median of the light (0 to 1) below which the photo is called dark
SOFT = 7.0  # sharpness score (work/net.json) below which the photo is soft
SHARP = 9.0  # score assumed when it is not known: nothing to rescue


def _preview(a):
    """Return the photo reduced to 320 x 240 (BGR from 0 to 1) and its light: every measure is made on it, hence the same at all sizes."""
    p = cv2.resize(a, (320, 240), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return p, p @ LUMA


def _remove_cast(f, p, l, dark, n):
    """Remove the blue of the flash: in the highlights, then in the mid-tones of an indoor photo."""
    hi = l > np.percentile(l, 85)
    c = p[hi].mean(0) if hi.sum() > 50 else np.ones(3, np.float32)
    if c[0] > c[2] * 1.10 and c[0] > c[1] * 1.03:
        g = np.clip(c.mean() / np.maximum(c, 0.05), 0.80, 1.30)
        f = f * (1 + (g - 1) * 0.7)  # blue cast of the flash only; the yellow of lamps and the gold of the evening are kept
    mid = (l > 0.18) & (l < 0.72)
    cm = p[mid].mean(0) if mid.sum() > 200 else np.ones(3, np.float32)
    if cm[0] > cm[2] * 1.03 and (dark or _iso(n) >= 200):
        g = np.clip(cm.mean() / np.maximum(cm, 0.05), 0.74, 1.32)
        f = f * (1 + (g - 1) * 0.85)  # indoor flash: blue mid-tones (shadows, hair) are warmed; never on landscapes (low sensitivity)
    return f


def _levels(f, p, l):
    """Black brought close to 0 and white close to 1, without burning a channel that is already saturated."""
    lo, top = np.percentile(l, [0.6, 99.5])
    lo = min(lo, 0.06)
    top = max(top, float(np.percentile(p.max(2), 99.2)))
    return np.clip((f - lo * 0.8) / max(0.30, min(1.0, top + 0.02) - lo * 0.8), 0, 1).astype(np.float32)


def _brighten(f, long_side):
    """Light curve: a dark photo is brightened, shadows more than highlights; made denser only if much white is burnt."""
    L = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    B = cv2.GaussianBlur(L, (0, 0), long_side / 45)  # the light of the large areas
    m = float(np.median(L))
    burnt = float((L > 0.93).mean())
    target = 0.40 if m < 0.34 else (0.52 if (m > 0.62 and burnt > 0.12) else m)
    ga = float(
        np.clip(math.log(target) / math.log(max(0.03, min(0.97, m))), 0.58 if m < 0.20 else 0.76, 1.35)
    )  # dark -> brightened; made denser only if much white is burnt
    curve = np.clip(ga * (1 + 0.25 * (B - 0.5) * 2 * (1 if ga <= 1 else 0.5)), 0.5, 1.5)
    Ls = np.clip(L, 2e-3, 1)
    k = np.minimum((Ls**curve) / Ls, 2.6)[..., None]  # shadows lifted more than highlights, gain capped
    return np.clip(f * k, 0, 1)


def _firm_up(o, n, dark):
    """Deconvolution of a soft photo, stronger when it is more blurred; held back if it is dark or shot at high sensitivity."""
    softness = _sharpness_scores().get(n, SHARP) if n else SHARP
    if softness < SOFT:
        o = deconvolve(
            o,
            sigma=float(np.clip(2.4 - softness * 0.2, 1.0, 2.2)) * max(o.shape[:2]) / 2000,
            strength=float(np.clip(0.8 - softness * 0.08, 0.22, 0.6)) * (0.35 if dark or _iso(n) >= 400 else 1.0),
        )
    return o


def improve(a, n=None):
    """Return the BGR uint8 image `a` rescued (same size, uint8); `n` = short name of the photo, for its sharpness and its sensitivity (optional)."""
    p, l = _preview(a)
    med = float(np.median(l))
    dark = med < DARK
    if dark:
        a = cv2.fastNlMeansDenoisingColored(a, None, 3, 5, 5, 15)  # denoise before brightening, otherwise the noise comes up in blotches
    f = a.astype(np.float32) / 255
    f = _remove_cast(f, p, l, dark, n)
    f = _levels(f, p, l)
    f = _brighten(f, max(a.shape[:2]))
    gr = f.mean(2, keepdims=True)
    f = np.clip(gr + (f - gr) * (0.96 if dark else 1.04), 0, 1)  # a little more colour, a little less if the photo was dark
    o = (f * 255 + 0.5).astype(np.uint8)
    o = peau(o)  # by its old name on purpose: styles replace `enhance.peau` with their own skin function
    o = _firm_up(o, n, dark)
    return cv2.addWeighted(o, 1.10, cv2.GaussianBlur(o, (0, 0), 1.4), -0.10, 0)


mieux = improve  # old name, used by styles


def _grain(o):
    """Return the noise of the image: median of the fine detail in the luminance; above 0.011 deconvolution would bring out the grain on skin."""
    y = cv2.cvtColor(cv2.resize(o, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    return float(np.median(np.abs(y - cv2.GaussianBlur(y, (0, 0), 1.0))))


def _iso(n):
    """Return the sensitivity the photo was shot at (field "iso" of the index), 0 if it is not known."""
    from atelier.core import photos

    return photos.IDX.get(n, {}).get("iso") or 0  # high sensitivity: deconvolution would bring out the grain on skin


_SCORES = []


def _sharpness_scores():
    """Return the sharpness scores of `atelier contact_sheets` (work/net.json): short name -> score, read once; below 7 the photo is soft."""
    if not _SCORES:
        p = project.D + "/work/net.json"
        if os.path.exists(p):
            with open(p) as file:
                _SCORES.append({k.rsplit(".", 1)[0]: v for k, v in json.load(file).items()})
        else:
            _SCORES.append({})
    return _SCORES[0]


def deconvolve(o, sigma=1.6, strength=0.7, rounds=12):
    """Richardson-Lucy deconvolution on the luminance (blur assumed Gaussian), damped so as not to create fringes; colours are not touched."""
    lab = cv2.cvtColor(o, cv2.COLOR_BGR2LAB).astype(np.float32)
    y = lab[..., 0] / 255 + 1e-3
    x = y.copy()
    for _ in range(rounds):
        x = x * cv2.GaussianBlur(y / np.maximum(cv2.GaussianBlur(x, (0, 0), sigma), 1e-3), (0, 0), sigma)
    d = np.clip(x - y, -0.12, 0.12)
    flat = cv2.GaussianBlur(np.abs(cv2.Laplacian(y, cv2.CV_32F, ksize=3)), (0, 0), sigma * 2)
    d *= np.clip(flat / 0.012, 0.25, 1.0)  # in flat areas (sky, smooth skin) it is held back: no strengthened grain
    lab[..., 0] = np.clip((y + d * strength - 1e-3) * 255, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def net(o, sigma=1.6, force=0.7, tours=12):
    """Old name of `deconvolve`, with its old argument names."""
    return deconvolve(o, sigma, force, tours)


def soften_skin(o, threshold=0.34, keep=0.30):
    """Hold back skin tones (red > green > blue) that are too saturated: no red or orange faces after a brightening or a flash."""
    f = o.astype(np.float32) / 255
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    mx = r
    mn = b
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    skin = np.clip((r - g) / 0.04, 0, 1) * np.clip((g - b) / 0.02 + 0.5, 0, 1) * np.clip((r - 0.30) / 0.1, 0, 1)
    k = np.where(sat > threshold, (threshold + (sat - threshold) * keep) / np.maximum(sat, 1e-3), 1.0)  # above the threshold, only `keep` of the excess stays
    k = 1 + (k - 1) * skin
    f = mx[..., None] - (mx[..., None] - f) * k[..., None]
    return (np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)


def peau(o, seuil=0.34, reste=0.30):
    """Old name of `soften_skin`, with its old argument names; styles call it and replace it."""
    return soften_skin(o, seuil, reste)


def check_sheet(names):
    """Write work/ameliore_controle.jpg (before | after for each photo, two photos per row) and return its path."""
    from atelier.core import photos

    unknown = [n for n in names if n not in photos.FICH]
    if unknown:
        raise SystemExit(f"unknown photo: {', '.join(unknown)} (expected: the short name of a file of {project.D}/originaux, without its extension)")
    R = []
    for n in names:
        photos.MIEUX = lambda a, n: a  # the photo as it is, with no grading at all
        photos.photo.cache_clear()
        a = photos.photo(n, 1400)
        b = improve(a, n)
        cx, cy, _ = photos.cadre(n, 640 / 480)
        R.append(np.hstack([photos.vue(a, 640, 480, cx, cy), photos.vue(b, 640, 480, cx, cy)]))
    C = 2
    R += [np.zeros_like(R[0])] * (-len(R) % C)
    output = project.D + "/work/ameliore_controle.jpg"
    cv2.imwrite(output, np.vstack([np.hstack(R[i : i + C]) for i in range(0, len(R), C)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return output


def main(argv=None):
    p = argparse.ArgumentParser(prog="atelier enhance", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", metavar="NAME", help="short names of the photos to try")
    a = p.parse_args(argv)
    check_sheet(a.names)
    print("work/ameliore_controle.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
