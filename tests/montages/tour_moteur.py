"""Le moteur seul, sans style : chaque vue de base et chaque transition."""

import projet
from montage import P, Chapitre
from moteur import Photo, Glisse, Pano, Ecran, Rafale, Travelling, Noir

A, B, C, D_, V = "DEMO_0001.jpg", "DEMO_0002.jpg", "DEMO_0003.jpg", "DEMO_0005.jpg", "DEMO_0004.jpg"


def film():
    plans = [
        P(Photo(A), 4),
        P(Photo(B, sens="arriere"), 4, "fondu", 0.8),
        P(Glisse(C, "droite"), 4, "glisse", 0.6),
        P(Glisse(D_, "gauche", cy=0.4), 4, "monte", 0.6),
        P(Travelling(A, sens="gauche"), 4, "zoom", 0.6),
        P(Ecran([(Photo(B, plat=True), 0, 0, 0.5, 1, 0.0, "g"), (Photo(C, plat=True), 0.5, 0, 0.5, 1, 0.5, "d")]), 4, "glisse-", 0.6),
        P(Rafale([Photo(A, plat=True), Photo(B, plat=True), Photo(C, plat=True)], [0, 1, 2]), 6, "soleil", 0.8),
        P(Noir(), 2, "fondu", 0.5),
        P(Photo(V), 4, "monte-", 0.6, nom="LE BALLON"),
    ]
    return [Chapitre("moteur", "DEMO", 0, plans, fin=1.0)]
