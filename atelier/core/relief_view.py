"""A relief map computed in Blender, replayed with a crisp layer of place names laid over it.

    ReliefMap(dos, i0, i1, noms, taille)    frames i0..i1 of blender/<dos>, and the pins of `noms`

The frames (blender/<dos>/0001.jpg...) and the position on screen of each place on each frame (etapes.json, key
"ecran") are written by the Blender scene; the names are drawn here, at the size of the film, so that they stay
sharp in 4K.

Former French name, still valid: CarteRelief (ReliefMap).
"""

import functools

import cv2

from atelier.core import settings
from atelier.core.typeset import pin


@functools.lru_cache(6)
def _map_frame(dos, i):
    return cv2.imread(f"{settings.D}/blender/{dos}/{i:04d}.jpg")


@functools.lru_cache(4)
def _map_meta(dos):
    import json

    return json.load(open(f"{settings.D}/blender/{dos}/{'ecran' if dos == 'europe' else 'etapes'}.json"))


class ReliefMap:
    """Relief map (Blender frames i0..i1 of blender/<dos>) + a sharp layer of names.

    noms = [(key, text, start, end, subtitle)], start and end as fractions of the shot; taille: size of the names.
    """

    nom_cle = "CarteRelief"

    def __init__(s, dos, i0, i1, noms=(), taille=0.064):
        s.dos, s.i0, s.i1, s.noms, s.taille = dos, i0, i1, noms, taille

    def image(s, t, d, W, H, dessous=None):
        u = min(1.0, max(0.0, (t - 0.25) / max(0.1, d - 0.5)))
        i = int(round(s.i0 + u * (s.i1 - s.i0)))
        a = _map_frame(s.dos, i)
        o = cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC) if a.shape[1] != W else a.copy()
        if dessous:
            o = dessous(o, None)
        E = _map_meta(s.dos)["ecran"]
        for key, txt, a0, a1, sous in s.noms:
            e = min((u - a0) / 0.10, (a1 - u) / 0.06) if a1 < 1 else (u - a0) / 0.10
            if e > 0:
                x, y = E[key][i - 1]
                o = pin(o, txt, x, y, min(1.0, e), s.taille, sous)
        return o


CarteRelief = ReliefMap
