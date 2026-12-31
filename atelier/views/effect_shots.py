"""Views that stage one effect of `core.effects`: a title in window letters, a follow spot, a portrait out of its print, binoculars.

Each is the effect played over the length of the shot; `caption(o, t, d)` is the look's place name or narration
(the instance holds lieu, dit, haut for it).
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

    def __init__(s, mot, n, sous="", fond=effects.YELLOW, bandes=(effects.BLUE, effects.RED)):
        s.mot, s.n, s.sous, s.fond, s.bandes = mot, n, sous, fond, bandes

    def image(s, t, d, W, H, dessous=None):
        return effects.window_letters(5.0 * min(1.0, t / max(d - 0.75, 0.1)), W, H, s.mot, s.n, s.sous, s.fond, s.bandes)


class FollowSpot(_Shot):
    """The follow spot moves from one face to the next, then the light comes back; sauf = ranks (from left to right) of the faces not to light."""

    def __init__(s, n, sauf=(), dit=None, lieu=None, haut=False):
        s.n, s.sauf, s.dit, s.lieu, s.haut = n, sauf, dit, lieu, haut

    def image(s, t, d, W, H, dessous=None):
        nb = max(1, len(IDX[s.n]["visages"]) - len(s.sauf))
        r = max(0.7, (d - 2.2) / nb)
        return s.caption(effects.spotlight(t, W, H, s.n, s.sauf, rythme=r, ouvre=nb * r), t, d)


class OutOfFrame(_Shot):
    """Portrait: the print arrives, the head and shoulders stick out of it (needs work/masques/<n>.png); fen = the print, fond = its backdrop colour."""

    def __init__(s, n, fen=(0.30, 0.30, 0.98, 0.98), fond=effects.BLUE, dit=None, lieu=None, haut=False):
        s.n, s.fen, s.fond, s.dit, s.lieu, s.haut = n, fen, fond, dit, lieu, haut

    def image(s, t, d, W, H, dessous=None):
        return s.caption(engine.zoomed(effects.out_of_frame(t, W, H, s.n, s.fen, s.fond), 1.30 + 0.04 * min(1.0, t / max(d, 0.1))), t, d)


class Binoculars(_Shot):
    """An animal seen through binoculars, with its observation sheet: the title after 0.6 s, then one line every 1.1 s."""

    def __init__(s, n, titre="", lignes=()):
        s.n, s.titre, s.lignes = n, titre, lignes

    def image(s, t, d, W, H, dessous=None):
        return effects.binoculars(t, W, H, s.n, s.titre if t > 0.6 else "", s.lignes[: max(0, int((t - 1.2) / 1.1) + 1)] if t > 1.2 else ())
