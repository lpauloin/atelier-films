"""Views that stage one effect of `core.effects`: a title in window letters, a follow spot, a portrait out of its print, binoculars.

Each is the effect played over the length of the shot; `caption(o, t, d)` is the look's place name or narration
(the instance holds place, said, top for it).
"""

from atelier.core import effects, engine
from atelier.core.photos import IDX


class _Shot:
    def caption(s, o, t, d):
        return o

    def base(s, W, H):
        return None


class WindowLetters(_Shot):
    """Title in window letters: the landscape shows through the word, then we enter a letter (the next shot can be the same photo, as a straight cut)."""

    def __init__(s, word, n, subtitle="", background=effects.YELLOW, bands=(effects.BLUE, effects.RED)):
        s.word, s.n, s.subtitle, s.background, s.bands = word, n, subtitle, background, bands

    def image(s, t, d, W, H, under=None):
        return effects.window_letters(5.0 * min(1.0, t / max(d - 0.75, 0.1)), W, H, s.word, s.n, s.subtitle, s.background, s.bands)


class FollowSpot(_Shot):
    """The follow spot moves from one face to the next, then the light comes back; excluded = ranks (from left to right) of the faces not to light."""

    def __init__(s, n, excluded=(), said=None, place=None, top=False):
        s.n, s.excluded, s.said, s.place, s.top = n, excluded, said, place, top

    def image(s, t, d, W, H, under=None):
        nb = max(1, len(IDX[s.n]["faces"]) - len(s.excluded))
        r = max(0.7, (d - 2.2) / nb)
        return s.caption(effects.spotlight(t, W, H, s.n, s.excluded, rhythm=r, opens=nb * r), t, d)


class OutOfFrame(_Shot):
    """Portrait: the print arrives, the head and shoulders stick out of it (needs work/masks/<n>.png); visible_window = the print, background = its backdrop colour."""

    def __init__(s, n, visible_window=(0.30, 0.30, 0.98, 0.98), background=effects.BLUE, said=None, place=None, top=False):
        s.n, s.visible_window, s.background, s.said, s.place, s.top = n, visible_window, background, said, place, top

    def image(s, t, d, W, H, under=None):
        return s.caption(engine.zoomed(effects.out_of_frame(t, W, H, s.n, s.visible_window, s.background), 1.30 + 0.04 * min(1.0, t / max(d, 0.1))), t, d)


class Binoculars(_Shot):
    """An animal seen through binoculars, with its observation sheet: the title after 0.6 s, then one line every 1.1 s."""

    def __init__(s, n, title="", lines=()):
        s.n, s.title, s.lines = n, title, lines

    def image(s, t, d, W, H, under=None):
        return effects.binoculars(t, W, H, s.n, s.title if t > 0.6 else "", s.lines[: max(0, int((t - 1.2) / 1.1) + 1)] if t > 1.2 else ())
