"""A photo that lands on the map at its place, and a photo born from a place of the map: the joins between a map and its photos.

In a film that follows a route, each stage ends and starts on the map (terrain/journey_map.py, views/map_leg.py).
The last photo of a stage shrinks into a small print, with a white border and a shadow, and settles on the map at
the place we are leaving; the first photo of the next stage grows out of the dot of the place we have just reached.

    print_on(ground, photo, p, u, W, H)   the photo as a print on `ground`: tiny at the point `p` when u = 0,
                                          full frame when u = 1 (the border and the shadow vanish as it fills the frame)
    settle(a, b, A, B, t, e, W, H)        a transition for a map shot: the previous photo settles on the map
    rise(a, b, A, B, t, e, W, H)          a transition for the shot AFTER a map shot: the photo rises from the map

Both are given as `tr` to a shot: `P(MapLeg(...), beats, map_prints.settle, 1.15)`, `P(photo, 4, map_prints.rise, 1.0)`.
They ask the map view where the place is at that moment: `view.place(shot, t, W, H, which)`, `which` being "from"
(the stage the leg leaves) or "to" (the one it reaches); any view that answers it can be joined this way.
"""

import cv2
import numpy as np


def _quintic(u):
    t = min(1.0, max(0.0, u))
    return t * t * t * (t * (6 * t - 15) + 10)


def print_on(ground, photo, p, u, W, H):
    """Return `photo` laid on `ground` as a print centred between the point `p` (u = 0, tiny) and the middle of the frame (u = 1, full)."""
    s = max(0.004, u)
    w, h = W * s, H * s
    k = 1 - u
    cx, cy = p[0] + (W / 2 - p[0]) * u, p[1] + (H / 2 - p[1]) * u
    border = 0.012 * W * min(1.0, s * 2.5) * min(1.0, k * 6)
    o = ground.astype(np.float32)
    z = np.zeros((H, W), np.float32)
    box = lambda g, dx=0, dy=0: cv2.rectangle(
        z * 0, (int(cx - w / 2 - g + dx), int(cy - h / 2 - g + dy)), (int(cx + w / 2 + g + dx), int(cy + h / 2 + g + dy)), 1.0, -1
    )
    shadow = cv2.GaussianBlur(box(border, 0.006 * W * min(1, k * 4), 0.010 * W * min(1, k * 4)), (0, 0), 0.010 * W * max(0.15, s)) * 0.55 * min(1.0, k * 5)
    o *= (1 - shadow)[..., None]
    c = box(border)[..., None]
    o = o * (1 - c) + np.float32((244, 247, 248)) * c
    if s < 0.5:
        q = cv2.resize(photo, (max(2, int(w)), max(2, int(h))), interpolation=cv2.INTER_AREA)
        M = np.float32([[1, 0, cx - w / 2], [0, 1, cy - h / 2]])
        im = cv2.warpAffine(q, M, (W, H), flags=cv2.INTER_LINEAR)
        m = cv2.warpAffine(np.ones(q.shape[:2], np.float32), M, (W, H))
    else:
        M = np.float32([[s, 0, cx - w / 2], [0, s, cy - h / 2]])
        im = cv2.warpAffine(photo, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = cv2.warpAffine(np.ones((H, W), np.float32), M, (W, H))
    return np.clip(o * (1 - m[..., None]) + im.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)


def settle(a, b, A, B, t, e, W, H):
    """The photo of shot `a` moves back and settles on the map of shot `b`, at the place the leg leaves."""
    o = print_on(B, A, b.view.place(b, t, W, H, "from"), 1 - _quintic(e / 0.88), W, H)
    k = np.clip((e - 0.80) / 0.20, 0, 1)
    return o if k <= 0 else cv2.addWeighted(o, 1 - k, B, k, 0)


def rise(a, b, A, B, t, e, W, H):
    """The photo of shot `b` is born from the place the map of shot `a` has reached, and fills the frame."""
    k = np.clip(e / 0.10, 0, 1)
    o = print_on(A, B, a.view.place(a, t, W, H, "to"), _quintic((e - 0.04) / 0.96), W, H)
    return o if k >= 1 else cv2.addWeighted(A, 1 - k, o, k, 0)
