"""The kapa style: roc, pote and mini merged into one graphic family (ivory cartouches, painted map, rock niches)."""

from atelier import project
import _assets

# three friends on one photo: the reframings of kapa are checked against the faces of the index
_assets.visages("DEMO_0012", [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11), (0.72, 0.43, 0.07, 0.11)])

from atelier.core.montage import P, Chapter
from atelier.themes.ivory_cartouche import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
PAS = 0.5
G = "DEMO_0012"
# The big whole prints go without the enhancement (BRUT: the gentle grading only), which is slow on large photos;
# the other photos go through it.
BRUT.update([N[2], N[4], N[5], G])


def film():
    vallee = [P(Vue(N[1]), 4, "arc", 0.8), P(Vue(N[2], pan=(0.3, 0.7)), 4), P(Vue(N[3], tilt=(0.7, 0.3), pas=PAS), 4)]
    un = [
        P(Titre("Kapadokya", "la Cappadoce", N[0], date="2009"), 6),
        *lieu("Vadi", "la vallée", vallee, debut=0.3, avant=0.3),
        P(Coup(N[4], pas=PAS), 4, "claque", 0.4),
        P(Carte("tout", 1, etape=1, titre=("Birinci gün", "premier jour", "2 mai", 0.3, 0.3)), 8, "fondu", 0.6),
        P(Trajet(1, titre=("Güzelyurt", "le premier jour", "2 mai")), 6, "fondu", 0.6),
        P(Trajet("tout", pale=0.6), 6, "fondu", 0.6),
        P(Passage(N[5], N[6], pas=PAS), 6, "fondu", 0.6),
        P(Vue(N[6], z=(1.0, 1.04)), 2),
        P(Refrain(G, tr="Hep beraber", fr="tous ensemble", pas=PAS), 6, "claque", 0.4),
    ]
    haut = P(Vue(N[9], ancre=(0.5, 0.4)), 4, "fondu", 0.6)
    lieu("Yukarı", "en haut, à droite", haut, cote="d", haut=True)
    deux = [
        P(
            Mur(
                N[7],
                [(N[k], (0.5, 0.5), z) for k, z in ((0, 1.0), (1, 1.2), (2, 1.0), (4, 1.0))],
                pas=PAS,
                tr="Güvercinlik",
                fr="les niches",
                miroir=True,
                rangs=2,
            ),
            6,
        ),
        P(Nuit(N[8]), 4, "fondu", 0.6),
        P(Ronde(N[10], r=0.45, paroi=N[7]), 6, "fondu", 0.6),
        P(Lueur(N[10], chemin=((0.3, 0.5), (0.7, 0.4))), 4, "fondu", 0.6),
        P(Rafale([(N[0], 2, None), (N[1], 2, (0.5, 0.5)), (N[0], 1, None), (N[1], 1, None)], pas=PAS), 4, "claque", 0.4),
        P(Parts([N[4], N[5], N[6]], (0.4, 0.35, 0.25), pas=PAS), 6, "fondu", 0.6),
        haut,
        P(Portrait(N[3]), 4, "fondu", 0.6),
        P(Fin(N[0], noir=1.5), 4, "fondu", 0.6),
        P(Noir(), 1),
    ]
    return [Chapter("kapa", "DEMO", 0, un, fin=0.5), Chapter("kapa 2", "DEMO", 0, deux, fin=1.0)]
