"""The relief of a map: mountains drawn from ridge lines, light on the slopes, tints by altitude, contour lines.

A library, not a tool. An altitude field is an image of real numbers (metres for real terrain, 0 to 1 for drawn
mountains):

- `ridge_heights(shape, ridges)`: mountains drawn by hand: each ridge line (or single point) raises the ground
  around it; `uneven(z, cell)` makes the ridges irregular;
- `hillshade(z, scale)`: the factor that lightens one side of the slopes and darkens the other;
- `tint(z, levels, colours)`: the colour of each altitude;
- `slope(z)` and `contour_distance(z, interval, slope)`: how far each pixel is from the nearest contour line.

Used by `light_map` (drawn relief), `road_map` and `topo_map` (real elevation). This module needs neither a film nor the engine.
"""

import cv2
import numpy as np


def ridge_heights(shape, ridges):
    """Return the altitude field (h, w) of mountains drawn from ridges: [(points in pixels, height, width in pixels), …].

    A ridge is a line of points, or a single point for a massif; the ground falls off like a bell on each side.
    Where two ranges meet, the higher one wins.
    """
    h, w = shape
    z = np.zeros((h, w), np.float32)
    for points, height, width in ridges:
        m = np.full((h, w), 255, np.uint8)
        if len(points) > 1:
            cv2.polylines(m, [points], False, 0, 2)
        else:
            cv2.circle(m, tuple(points[0]), 2, 0, -1)
        z = np.maximum(z, height * np.exp(-((cv2.distanceTransform(m, cv2.DIST_L2, 3) / width) ** 2)))
    return z


def uneven(z, cell, seed=7):
    """Return the altitude field with irregular ridges: multiplied by three layers of smooth noise whose largest grain is `cell` pixels."""
    h, w = z.shape
    rng = np.random.default_rng(seed)
    noise = sum(
        cv2.resize(rng.random((h // k + 2, w // k + 2), dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * a
        for k, a in ((int(cell * 0.9) + 2, 0.5), (int(cell * 0.35) + 2, 0.3), (int(cell * 0.12) + 2, 0.2))
    )
    return (z * (0.45 + 1.1 * noise) + 0.05 * noise).astype(np.float32)


def hillshade(z, scale, strength=0.006, darkest=0.88, lightest=1.07):
    """Return the factor to multiply the colours by: slopes that rise towards the bottom right are darkened, the others lightened.

    `scale`: pixels per unit of distance of the map (slopes are measured per pixel: this keeps the same light at every image size).
    """
    gx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=5)
    return np.clip(1 - (gx + gy) * scale * strength, darkest, lightest)


def tint(z, levels, colours):
    """Return the colour image (real numbers) of an altitude field: `colours[i]` at `levels[i]`, blended in between."""
    C = np.array(colours, float)
    return np.stack([np.interp(z, levels, C[:, i]) for i in range(3)], -1).astype(np.float32)


def slope(z):
    """Return the steepness of an altitude field, in altitude units per pixel (never 0)."""
    return np.hypot(cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=3) / 8, cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=3) / 8) + 1e-3


def contour_distance(z, interval, steepness):
    """Return the distance in pixels from each pixel to the nearest contour line, the lines being `interval` apart in altitude."""
    return np.abs((z / interval + 0.5) % 1 - 0.5) * interval / steepness
