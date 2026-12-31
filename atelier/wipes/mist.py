"""Mist transition: a bank of fog drifts in, hides the first image, and clears on the second."""

import numpy as np

from atelier.core.engine import smooth
from atelier.textures import noise


def mist(A, B, e, colour=(226, 214, 206), drift=0.35):
    """The frame at progress e (0 -> 1) between images A and B; `colour` (BGR) of the fog, `drift` = how far it travels, in frame widths."""
    H, W = A.shape[:2]
    f = noise.fog(W, H)[:, int(drift * W * e) : int(drift * W * e) + W]
    k = smooth(min(1, e * 2.3)) if e < 0.5 else smooth(min(1, (1 - e) * 2.3))
    m = np.clip((f - 1 + k * 1.75) / 0.45, 0, 1)[..., None]
    bl = np.float32(colour) * (0.70 + 0.34 * f[..., None])
    return np.clip((A if e < 0.5 else B) * (1 - m) + bl * m, 0, 255).astype(np.uint8)
