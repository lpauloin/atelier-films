"""Fades: straight from one image to the other, or through a colour, a page or black in between."""

import cv2
import numpy as np

from atelier.core.engine import smooth


def crossfade(A, B, e):
    """Plain dissolve from A to B, eased at both ends."""
    return cv2.addWeighted(A, 1 - smooth(e), B, smooth(e), 0)


def through_colour(A, B, e, colour=(255, 255, 255)):
    """A fades to the flat `colour` (BGR), which fades to B."""
    N = np.full_like(A, colour)
    return cv2.addWeighted(A, 1 - smooth(e * 2), N, smooth(e * 2), 0) if e < 0.5 else cv2.addWeighted(N, 1 - smooth(e * 2 - 1), B, smooth(e * 2 - 1), 0)


def through_image(A, B, e, page):
    """A fades to the image `page` (a sheet of paper, a cloth: same size as A), which fades to B."""
    return cv2.addWeighted(A, 1 - smooth(e * 2), page, smooth(e * 2), 0) if e < 0.5 else cv2.addWeighted(page, 1 - smooth(e * 2 - 1), B, smooth(e * 2 - 1), 0)


def through_black(A, B, e, ease=smooth):
    """A goes out, B comes up from black; `ease` shapes each half (0 -> 1)."""
    return cv2.convertScaleAbs(A, alpha=1 - ease(e * 2)) if e < 0.5 else cv2.convertScaleAbs(B, alpha=ease(e * 2 - 1))
