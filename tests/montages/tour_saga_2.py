"""The saga style, second part: the video clip, the strips that drop into place, the light options of Plein and Heros."""

from atelier import project
import _assets

_assets.video("DEMO_0003", 1, 2)

from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    plans = [
        P(Film("DEMO_0003", 1, 2, dit=["Le vent se lève"]), 4),
        P(Film("DEMO_0003", 1, 2, vitesse=0.5, k=0.6, dit=["Plus lentement,", "plus sombre"], haut=True, cy=0.4), 4, "noir", 0.6),
        P(tri(N[8:11], 0.5), 6, "fondu", 0.6),
        P(tri([N[0], N[1], N[4], N[5]], 0.5, sens=("b", "h", "b", "h")), 6, "brise", 0.8),
        P(Plein(N[9], eclat=0.6, rayons=(0.3, 0.2), pas=0.5, lieu="LE COL", dit=["sous la lumière"]), 4, "luma", 0.8),
        P(Heros(N[10], "LE BALLON", "vu d'en bas", dit=["il attend"], cote="d", bas=True, pas=0.5), 6, "aile", 0.8),
        P(Plein(N[11], z=(1.1, 1.0), k=0.7, ancre=(0.4, 0.5), serre=1.0), 4, "fondu", 0.6),
    ]
    return [Chapter("saga 2", "DEMO", 0, plans, fin=1.0)]
