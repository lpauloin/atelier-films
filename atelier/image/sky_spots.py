"""Sensor spots in the sky of a photo taken against the light with a closed aperture: found and erased in the sky only, never on a person.

    mask(a, fine=False)               the spots of the photo `a` (BGR), as an image of 0 and 1 of the same size
    clean(a, fine=False, passes=1)    the photo with its spots filled in from the sky around them

A library to plug into the grading of a film, for the photos that need it:

    from atelier.core import photos
    from atelier.image import grade, sky_spots
    SPOTTED = {"DSCF1234"}
    photos.IMPROVE = lambda a, n: grade.grade(sky_spots.clean(a, passes=2) if n in SPOTTED else a, n)

A spot is a small darker disc on an even sky. Small sharp spots are looked for everywhere in the sky; large blurred
ones (fine=False) only far from any silhouette, where a dark shape cannot be a head or a tree. The sky is what is
bright and without texture: a spot on a wall or on a face is never touched.
"""

import cv2
import numpy as np


def mask(a, fine=False):
    """The spots of `a`: 1 on a disc around each spot, 0 elsewhere. fine=True: only the small sharp ones."""
    h, w = a.shape[:2]
    k = 2400 / w
    p = cv2.resize(a, (2400, int(h * k)), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
    o = np.zeros(g.shape, np.uint8)
    tex = cv2.GaussianBlur(np.abs(g - cv2.GaussianBlur(g, (0, 0), 2)), (0, 0), 25)
    sky = (tex < 1.6) & (g > 60)
    dark = (g < 70).astype(np.uint8)
    searches = ((3, 18, 2.2, 12, 2500, 61), (8, 40, 1.5, 250, 9000, 181))  # small sharp spots; then large blurred ones, far from any silhouette
    for s1, s2, threshold, amin, amax, margin in searches[: 1 if fine else 2]:
        not_sky = cv2.dilate(dark, np.ones((margin, margin), np.uint8))
        d = cv2.GaussianBlur(g, (0, 0), s2) - cv2.GaussianBlur(g, (0, 0), s1)
        m = ((d > threshold) & sky).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, ce = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            if amin < st[i, 4] < amax and 0.4 < st[i, 2] / max(1, st[i, 3]) < 2.5:
                c = np.zeros_like(o)
                cv2.circle(c, (int(ce[i][0]), int(ce[i][1])), int(6 + 1.6 * st[i, 4] ** 0.5), 1, -1)
                if not (c & not_sky).any():
                    o |= c
    return cv2.resize(o, (w, h), interpolation=cv2.INTER_NEAREST)


def clean(a, fine=False, passes=1):
    """The photo with its sky spots filled in; passes=2 for large spots, whose rim is still visible after one pass."""
    for _ in range(passes):
        a = cv2.inpaint(a, mask(a, fine), max(4, a.shape[1] // 300), cv2.INPAINT_TELEA)
    return a
