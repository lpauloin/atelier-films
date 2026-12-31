"""Le style annapurna : photos plein cadre, verticales parcourues, panorama, mur de photos, lieux."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    plans = [
        P(Vue(N[0]), 4, dessus=lieu("LE CAMP", "4 130 m")),
        P(Vue(N[1], "arriere"), 4, "nuage", 1.0),
        P(Haut(N[3]), 6, "moulin", 1.0),
        P(Cote(N[3], N[8]), 6, "fondu", 0.8),
        P(Large(N[2]), 6, "fondu", 0.8),
        P(Mur(N, 4, 4, 9), 8, "fondu", 0.8),
    ]
    return [Chapter("annapurna", "DEMO", 0, plans, fin=1.0)]
