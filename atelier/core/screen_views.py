"""Views that arrange the screen rather than show a picture: a plain colour, several views side by side, a burst.

    Black(c)               a plain screen of colour c (BGR)
    Split(cases, fond, j)  split screen: each panel holds a view and slides in from a side
    panel_box(...)         the pixels of a panel: the render and the preparation of the views must agree on them
    Burst(vues, temps)     a series of views cut on the beats

Split and Burst hold other views and call their `image`; `montage.views` goes through them to prepare each one.

Former French names, still valid: Noir (Black), Ecran (Split), Rafale (Burst).
"""

import numpy as np

from atelier.core.tweens import ease_out


class Black:
    """A plain screen of color c (BGR)."""

    nom_cle = "Noir"

    def __init__(s, c=(14, 12, 10)):
        s.c = c

    def image(s, t, d, W, H, dessous=None):
        o = np.full((H, W, 3), s.c, np.uint8)
        return dessous(o, None) if dessous else o


Noir = Black


def panel_box(x, y, w, h, gap, W, H):
    """The pixels (X0, Y0, X1, Y1) of a panel given as fractions of a W x H screen; half of `gap` pixels is taken off each side that touches another panel."""
    X0 = round(x * W + (gap / 2 if x > 0.001 else 0))
    X1 = round((x + w) * W - (gap / 2 if x + w < 0.999 else 0))
    Y0 = round(y * H + (gap / 2 if y > 0.001 else 0))
    Y1 = round((y + h) * H - (gap / 2 if y + h < 0.999 else 0))
    return X0, Y0, X1, Y1


class Split:
    """Several views at once. cases = [(view, x, y, w, h, entry time in s, side it comes from)], as fractions of the screen.

    Side: "g" left, "d" right, "h" top, "b" bottom, "" none. fond: background color; j: gap between panels, as a fraction of the width.
    """

    nom_cle = "Ecran"

    def __init__(s, cases, fond=(16, 14, 12), j=0.006):
        s.cases, s.fond, s.j = cases, fond, j

    def image(s, t, d, W, H, dessous=None):
        o = np.full((H, W, 3), s.fond, np.uint8)
        j = s.j * W
        for v, x, y, w, h, t0, de in s.cases:
            if t < t0:
                continue
            X0, Y0, X1, Y1 = panel_box(x, y, w, h, j, W, H)
            p = v.image(t - t0, max(0.5, d - t0), X1 - X0, Y1 - Y0)
            e = 1 - ease_out((t - t0) / 0.45, 4)
            dx, dy = {"g": (-1, 0), "d": (1, 0), "h": (0, -1), "b": (0, 1), "": (0, 0)}[de]
            dx, dy = round(dx * e * (X1 - X0)), round(dy * e * (Y1 - Y0))  # the view is revealed inside its panel
            a, b = max(0, dx), max(0, dy)
            w2, h2 = X1 - X0 - abs(dx), Y1 - Y0 - abs(dy)
            if w2 > 0 and h2 > 0:
                o[Y0 + b : Y0 + b + h2, X0 + a : X0 + a + w2] = p[max(0, -dy) : max(0, -dy) + h2, max(0, -dx) : max(0, -dx) + w2]
        return dessous(o, None) if dessous else o


Ecran = Split


class Burst:
    """A series of frames cut on the beats: the animal comes alive. temps = instants (s) of each change."""

    nom_cle = "Rafale"

    def __init__(s, vues, temps):
        s.v, s.t = vues, temps

    def image(s, t, d, W, H, dessous=None):
        i = max(0, sum(1 for x in s.t if x <= t + 1e-4) - 1)
        i = min(i, len(s.v) - 1)
        return s.v[i].image(t, d, W, H, dessous)


Rafale = Burst
