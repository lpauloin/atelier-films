"""What is put on the line of a trip: the dot of a stop, a drawing or a cut-out photo riding at the tip of the track, their shadow.

A library, not a tool:

- `dot(image, p, radius, colour, halo_radius)`: the dot of a stop, on a larger pale disc;
- `drawing(name, h)`: the drawing `visuels/carte/NAME.png` of the film (a PNG with transparency) at a given height;
- `sticker(name, h)`: a cut-out photo of the film as a sticker with a white edge (its mask is in work/masques, see
  `atelier matte`);
- `turned(image, mask, degrees)`: both turned around their centre; `drop_shadow`: a soft shadow under a mask.

Used by `light_map`, `itinerary`, `sea_chart` and `road_map`. `drawing` and `sticker` read the current film.
"""

import functools

import cv2
import numpy as np

from atelier import project
from atelier.core import effects
from atelier.core.photos import coller

WHITE = (255, 255, 255)


def dot(image, p, radius, colour, halo_radius=None, halo_colour=WHITE):
    """Draw the dot of a stop at p (pixels): a disc of `radius`, on a disc of `halo_radius` in `halo_colour` if it is given."""
    c = tuple(np.int32(p))
    if halo_radius is not None:
        cv2.circle(image, c, halo_radius, halo_colour, -1, cv2.LINE_AA)
    cv2.circle(image, c, radius, colour, -1, cv2.LINE_AA)


@functools.lru_cache(400)
def drawing(name, h):
    """Return the drawing visuels/carte/NAME.png at height h: (colours, transparency)."""
    f = project.D + "/visuels/carte/" + name + ".png"
    a = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 3 or a.shape[2] != 4:
        raise FileNotFoundError(f"map drawing missing or without transparency: {f} (a PNG image with a transparent background is needed)")
    k = h / a.shape[0]
    a = cv2.resize(a, (max(2, int(a.shape[1] * k)), h), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(a[..., :3]), np.ascontiguousarray(a[..., 3])


@functools.lru_cache(8)
def sticker(name, h):
    """Return the cut-out photo `name` as a sticker of height h: (image on a white background, mask including the white edge)."""
    a, m = effects.sujet(name, 1600)
    k = h / a.shape[0]
    a = cv2.resize(a, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (a.shape[1], a.shape[0]))
    p = max(3, h // 14)  # width of the white edge
    a = cv2.copyMakeBorder(a, p, p, p, p, cv2.BORDER_CONSTANT, value=WHITE)
    m = cv2.copyMakeBorder(m, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
    g = cv2.dilate(cv2.threshold(m, 100, 255, 0)[1], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p, p)))
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    b = np.full_like(a, 255)
    coller(b, a, m, 0, 0)
    return b, g


def turned(image, mask, degrees, background=WHITE):
    """Return (image, mask) turned by `degrees` (counter-clockwise) around their centre, at the same size: leave a margin around the subject."""
    M = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), degrees, 1.0)
    return cv2.warpAffine(image, M, (image.shape[1], image.shape[0]), borderValue=background), cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]))


def drop_shadow(image, mask, x, y, sigma, opacity, colour=(0, 0, 0)):
    """Paint the shadow of a mask into the image, its top-left corner at (x, y): the mask blurred by `sigma`, in `colour`, at `opacity`."""
    shadow = cv2.convertScaleAbs(cv2.GaussianBlur(mask, (0, 0), sigma), alpha=opacity)
    coller(image, np.full(mask.shape[:2] + (3,), colour, np.uint8), shadow, x, y)
