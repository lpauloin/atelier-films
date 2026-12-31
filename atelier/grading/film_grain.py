"""Film grain: barely visible over the finished frame, the same at every size of the film; and to give matter to an enlarged image.

grain(o, t)              a finish (`engine.FINISH = film_grain.grain`): five plates of grain in a loop
enlarged(a, W, H)        an image brought to W x H; when it has to be enlarged it is sharpened and grained, so it does not look soft in 4K
"""

import functools

import cv2
import numpy as np

from atelier.core import engine


@functools.lru_cache(1)
def plates(seed=4, strength=2.4, count=5):
    """`count` grain images (720 x 1280, float32, in grey levels around 0) that follow one another in a loop."""
    r = np.random.default_rng(seed)
    return [cv2.GaussianBlur(r.normal(0, strength, (720, 1280)).astype(np.float32), (0, 0), 0.7) for _ in range(count)]


def grain(o, t):
    """The frame `o` at time t (seconds) with its grain: a finish to set as `engine.FINISH`."""
    H, W = o.shape[:2]
    g = plates()[int(t * engine.FPS) % 5]
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.clip(o.astype(np.float32) + g[..., None], 0, 255).astype(np.uint8)


def enlarged(a, W, H, seed=19):
    """The image `a` at the render size W x H (uint8).

    Up to 1.2 times its own width it is simply resized. Beyond, it is upscaled (Lanczos), slightly sharpened, and gets a
    fine grain, stronger in the mid-tones than in the shadows: without it an enlarged drawing looks soft next to the photos.
    """
    k = W / a.shape[1]
    if k <= 1.2:
        return cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    f = cv2.resize(a, (W, H), interpolation=cv2.INTER_LANCZOS4).astype(np.float32)
    f += 0.85 * (f - cv2.GaussianBlur(f, (0, 0), 0.62 * k))
    g = f.mean(2) / 255
    n = cv2.GaussianBlur(np.random.default_rng(seed).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.75)
    return np.clip(f + (n * (3.0 + 11.0 * np.clip(g, 0, 0.5)))[..., None], 0, 255).astype(np.uint8)
