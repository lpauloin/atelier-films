"""The mini style: the illuminated travel notebook (tiles, kilims, gilded cartouches, painted map), all drawn in code."""

from atelier import project
import _assets

# three friends on one photo, for the wall of tiles (a face per tile)
_assets.visages("DEMO_0012", [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11), (0.72, 0.43, 0.07, 0.11)])

from atelier.core.montage import P, Chapter
from atelier.themes.illuminated import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
PAS = 0.5
G = "DEMO_0012"
# Only the photos 4, 6 and 10 go through the enhancement, which is slow on large prints. The others are declared BRUT
# (the gentle grading only): among them the photos that tour_roc and tour_tuf enhance, since the three styles keep
# their enhanced photos in the same folder (work/mieux).
BRUT.update(n for n in N if n not in (N[3], N[5], N[9]))


def film():
    un = [
        P(Titre("Kapadokya", "la Cappadoce", N[0], date="2009"), 6),
        P(Carte("tout", 1, etape=1), 8, "page", 1.0),
        P(Carte(1, 2, etape=2, vu=1, arrive=1.0), 6, "kilim", 0.8),
        P(Plein(N[1], tr="Vadi", fr="la vallée"), 4, "carreaux", 1.0),
        P(Plein(N[2], fr="à droite, en haut", cote="d", haut=True, pan=(0.3, 0.7)), 4, "rideau", 0.8),
        P(Page([N[4]], tr="Göl", fr="le lac"), 4, "nazar", 0.8),
        P(Page([N[5], N[3]], fr="deux photos", bord="kilim", g=1), 4, "ebru", 0.8),
        P(Page([N[6], N[7], N[8]], bord="or"), 4, "fondu", 0.6),
        P(Page([N[9]], orn="kilim", cote="g", bord="iznik"), 4, "fondu", 0.6),
        P(Page([N[10]], orn="carreaux"), 4, "fondu", 0.6),
    ]
    deux = [
        P(Medaillons([(N[0], 0.5, 0.5, 0.5), (N[1], 0.5, 0.5, 0.5), (N[2], 0.5, 0.5, 0.6)], tr="Kızlar", fr="les filles", pas=PAS), 6),
        P(Semse(N[4], 0.5, 0.5, 0.6, tr="Rehber", fr="la guide"), 4, "fondu", 0.6),
        P(Frise([N[5], N[6], N[7], N[9]], tr="Arkadaşlar", fr="les copains", pas=PAS), 6, "fondu", 0.6),
        P(Mur([(G, 0), (G, 1), (G, 2)], cols=3, rangs=2, pas=PAS, tr="Hepsi", fr="tous"), 6, "fondu", 0.6),
        P(Derviche(N[10], pas=PAS, tr="Semazen", fr="la ronde"), 6, "fondu", 0.6),
    ]
    return [Chapter("mini", "DEMO", 0, un, fin=0.5), Chapter("mini 2", "DEMO", 0, deux, fin=1.0)]
