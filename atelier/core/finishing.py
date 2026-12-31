"""The finish of every frame of the film: grain, black bars, and the cinema look.

    finish(o, t)    the frame as it goes into the film

By default a very light grain, and black bars when `settings.BANDES` gives a wide ratio. In cinema mode
(`settings.CINE`): vignette, anamorphic streaks on the lights, halation, stronger grain, bars at `settings.RATIO`.
A theme replaces it all with `engine.FINIR = function(frame, t) -> frame`.

The grain is six frames drawn once from a fixed seed and played in a loop at `settings.FPS`: the same instant
always gets the same grain, whatever process computes it.

Former French name, still valid: finir (finish).
"""

import functools

import cv2
import numpy as np

from atelier.core import settings


@functools.lru_cache(3)
def _vignette(W, H):
    gx = np.linspace(-1, 1, 160)[None]
    gy = np.linspace(-1, 1, 90)[:, None]
    g = 1 - 0.20 * np.clip((gx**2 + gy**2) / 2, 0, 1) ** 1.5
    g = cv2.resize((g * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    return cv2.merge([g] * 3)


@functools.lru_cache(2)
def _grain_frames(W, H):
    r = np.random.default_rng(5)
    return [
        cv2.resize(cv2.GaussianBlur(r.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (0, 0), 0.7), (W, H), interpolation=cv2.INTER_LINEAR) for _ in range(6)
    ]


def finish(o, t=0.0):
    """The finish of every frame. Default: a very light grain, and black bars when settings.BANDES is set. settings.FINIR, when set, replaces it all.

    Cinema mode (settings.CINE): vignette, anamorphic streaks on the lights, halation, grain, bars (2.39:1 when this was written; the ratio is settings.RATIO).
    """
    H, W = o.shape[:2]
    if settings.FINIR:
        return settings.FINIR(o, t)
    if not settings.CINE:
        n = _grain_frames(W, H)[int(t * settings.FPS) % 6]
        o = np.clip(o.astype(np.float32) + (n * 0.9)[..., None], 0, 255).astype(np.uint8)  # very light grain, no vignette
        if settings.BANDES:
            b = int(round((H - W / settings.BANDES) / 2))
            o[:b] = 0
            o[H - b :] = 0
        return o
    p = cv2.resize(o, (W // 8, H // 8), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    l = p.max(2, keepdims=True)
    hl = p * np.clip((l - 0.86) / 0.14, 0, 1) ** 2
    st = (
        cv2.blur(cv2.blur(hl, (W // 8 // 5 | 1, 1)), (W // 8 // 8 | 1, 1)) * np.array([1.9, 1.15, 0.7], np.float32) * 0.7
        + cv2.GaussianBlur(hl, (0, 0), H / 8 * 0.03) * np.array([0.5, 0.75, 1.0], np.float32) * 0.9
    )  # bluish streak + warm halo
    g = cv2.resize((np.clip(st, 0, 1) * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
    o = cv2.add(o, cv2.multiply(g, cv2.bitwise_not(o), scale=1 / 255))
    o = cv2.multiply(o, _vignette(W, H), scale=1 / 255)
    n = _grain_frames(W, H)[int(t * settings.FPS) % 6]
    lum = cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    o = np.clip(o.astype(np.float32) + (n * (1.5 * (1 - 0.6 * lum)))[..., None], 0, 255).astype(np.uint8)
    b = int(round((H - W / settings.RATIO) / 2))
    o[:b] = 0
    o[H - b :] = 0
    return o


finir = finish
