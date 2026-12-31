"""The roc style: everything is carved, engraved and lit in the rock.

roc, tuf and mini keep their enhanced photos in the same folder (work/mieux), and the tours run side by side: each
tour enhances its own photos only (here 1, 2 and 3), so that none reads what another one wrote. Its other photos
are declared BRUT (the gentle grading only, nothing kept on disk).
"""

from atelier import project
import _assets

_assets.suite("visuels/demo_galerie", 70, graine=2)
_assets.panorama("visuels/demo_large.png", graine=4)

from atelier.core.montage import P, Chapter
from atelier.themes.carved_stone import *

N = [f"DEMO_{i:04d}" for i in range(1, 7)]
BRUT.update(N[3:])


def film():
    un = [
        P(Grave("KAYA", N[1], fr="la roche"), 8),
        P(Vue(N[0], tr="Göreme", fr="le village"), 4, "meule", 1.0),
        P(Traversee(N[2], N[4], tr="Mağara", fr="la grotte"), 6, "fondu", 0.6),
        P(Vue(N[4], fr="de l'autre côté", z=(1.0, 1.05)), 4),
        P(Lampe(N[5], chemin=((0.2, 0.6), (0.5, 0.4), (0.8, 0.6)), tr="Yeraltı", fr="sous terre"), 6, "fondu", 0.6),
        P(Meneaux([N[0], N[1]], tr="Pencere", fr="les fenêtres"), 6, "meule", 1.0),
        P(Meneaux([N[3], N[2], N[5]], grille="3g", zooms={N[2]: 1.2}, ancres={N[5]: (0.5, 0.5)}), 6, "fondu", 0.6),
    ]
    deux = [
        P(Ombres(N[2], paroi=N[4], pas=0.5, tr="Gölge", fr="les ombres"), 8),
        P(Ombres(N[0], paroi=N[4], ombre=0, tourne=3.0, cote=-1), 4, "fondu", 0.6),
        P(CarteGravee(), 8, "meule", 1.0),
        P(CarteGravee(etapes=(3, 6), vues=((0, 38.5, 34.8, 1.5), (1, 38.62, 34.86, 3.0))), 6, "fondu", 0.6),
        P(Galerie("demo_galerie", tr="Güvercinlik", fr="le pigeonnier"), 4, "flash", 0.4),
        P(Pano("V_demo_large", fr="la vallée"), 6, "fondu", 0.6),
    ]
    return [Chapter("roc", "DEMO", 0, un, fin=0.5), Chapter("roc 2", "DEMO", 0, deux, fin=1.0)]
