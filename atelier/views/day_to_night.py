"""Day turns into night between two photos of the same place: the blue falls, then the lights come on one by one."""

import cv2
import numpy as np

from atelier.compose.easing import smootherstep


class Dusk:
    """day, night = two full-frame views of the same place (objects with `bare(u, W, H)`), framed alike.

    The day turns blue and falls; then the lights of the night come on, from the brightest to the faintest. a, b = progress
    of the shot (0..1) at which the change starts and ends.
    """

    lead = 0.25
    dusk = (0.62, 0.36, 0.22)  # what the falling day is multiplied by (BGR)

    def __init__(s, day, night, a=0.18, b=0.86):
        s.j, s.night_view, s.a, s.b = day, night, a, b
        s.n = day.n
        s.place = None

    def base(s, W, H):
        return None

    def image(s, t, d, W, H, under=None):
        u = min(1.0, max(0.0, (t - s.lead) / (d - 2 * s.lead)))
        J = s.j.bare(u, W, H).astype(np.float32) / 255
        e = (u - s.a) / (s.b - s.a)
        if e <= 0:
            return (J * 255).astype(np.uint8)
        N = s.night_view.bare(u, W, H).astype(np.float32) / 255
        if e >= 1:
            return (N * 255).astype(np.uint8)
        so = smootherstep(e / 0.62)
        l = J @ np.float32([0.114, 0.587, 0.299])
        B = (0.45 * J + 0.55 * l[..., None]) * np.float32(s.dusk)
        J2 = J * (1 - so) + B * so
        J2 = J2 * (1 - 0.72 * smootherstep((e - 0.25) / 0.6)) * (1 - smootherstep((e - 0.62) / 0.38))
        lu = cv2.GaussianBlur(N.max(2), (0, 0), W / 420)
        threshold = 1.02 - 1.14 * smootherstep((e - 0.16) / 0.80)
        k = np.clip((lu - threshold) / 0.20, 0, 1)
        k = k * k * (3 - 2 * k)
        return np.clip((1 - (1 - J2) * (1 - N * k[..., None])) * 255, 0, 255).astype(np.uint8)
