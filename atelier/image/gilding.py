"""Lay real gold letters on a 3D-rendered image, from the mask of these letters (gilding).

A library (it is not run on its own):

    from atelier.image import gilding
    image = gilding.gild(image, mask, u)      # u from 0 to 1: progress of the glint that crosses the word

Blender's AgX rendering whitens metal: the colour of the gold is therefore made here, in 2D. The mask is the
"passe_lettres" pass of blender/terrain/real_terrain.py, a four-channel PNG read with
`cv2.imread(file, cv2.IMREAD_UNCHANGED)`:

- transparency: where the letters are;
- red: lighting of the face (the sides and bevels are darker);
- green: height inside the letter, from 0 (bottom) to 1 (top);
- blue: place in the word, from 0 to 1 (the glint crosses it in that direction).

Every size (shadow, glow) follows the size of the image: same look in 720p and in 4K.
The old names `dorer` and `OR` still work.
"""

import cv2
import numpy as np

GOLD = np.float32(
    [
        (0, 96, 54, 10),
        (0.18, 190, 124, 28),
        (0.40, 250, 200, 84),
        (0.50, 255, 232, 150),
        (0.54, 158, 98, 22),
        (0.72, 226, 160, 44),
        (0.90, 255, 214, 104),
        (1, 255, 240, 180),
    ]
)  # (height, red, green, blue), from bottom to top: a dark horizon in the middle, like a metal reflecting the sky and the ground
OR = GOLD  # old name
WARM_WHITE = np.float32([215, 245, 255])  # colour of the glint (blue, green, red)
GLOW = np.float32([90, 170, 220])  # colour of the glow the glint leaves around the letters
GLINT_WIDTH = 0.045  # half-width of the glint, as a fraction of the width of the word


def gild(img, M, u):
    """Return the gilded image (uint8), or `img` itself if the mask is missing, has no transparency or is empty.

    img: rendered image; M: mask PNG (alpha, R lighting, G height, B place); u: 0..1, progress of the glint."""
    h, w = img.shape[:2]
    if M is None or M.shape[2] < 4 or M[..., 3].max() < 3:
        return img
    if M.shape[:2] != (h, w):
        M = cv2.resize(M, (w, h), interpolation=cv2.INTER_AREA)
    m = M.astype(np.float32) / 255
    a = m[..., 3]
    x, y, l = m[..., 0], m[..., 1], m[..., 2]  # BGR png: B=place, G=height, R=lighting
    # the colour of gold according to the height inside the letter, then the lighting of the face
    c = np.stack([np.interp(y, GOLD[:, 0], GOLD[:, k]) for k in (3, 2, 1)], -1).astype(np.float32)
    c *= (0.55 + 0.62 * np.clip(l, 0, 1))[..., None]  # sides and bevels darker than the face
    # the glint: a slightly slanted light band, going from before the word (u = 0) to after it (u = 1)
    g = np.exp(-(((x + 0.10 * y - (-0.2 + 1.5 * u)) / GLINT_WIDTH) ** 2))[..., None]
    c = c + (WARM_WHITE - c) * g * 0.85
    # the image: drop shadow, letters, glow of the glint
    o = img.astype(np.float32)
    s = cv2.GaussianBlur(a, (0, 0), w / 420)
    s = np.roll(s, (int(h / 220), int(w / 420)), (0, 1))
    o *= (1 - 0.45 * np.clip(s - a, 0, 1))[..., None]  # small drop shadow: the letters stand out
    o = o * (1 - a[..., None]) + np.minimum(c, 255) * a[..., None]
    e = cv2.GaussianBlur(a[..., None] * g, (0, 0), w / 160)
    return np.clip(o + e[..., None] * GLOW * 0.6, 0, 255).astype(np.uint8)


dorer = gild  # old name
