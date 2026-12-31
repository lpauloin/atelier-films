"""Le style saga (conte sombre, format large)."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    plans = [
        P(Titre(N[0], "LA DÉMONSTRATION", "un film d'essai"), 8),
        P(Chap(N[1], "Premier chapitre", "les montagnes", "I"), 6, "luma", 0.8),
        P(Plein(N[2], lieu="LE LAC"), 4, "brise", 0.8),
        P(Plein(N[4], dit="une légende", pan=(0.3, 0.7)), 4, "aile", 0.8),
        P(Heros(N[5], "LE BALLON", "espèce rare"), 6, "noir", 0.8),
        P(Recit(N[6], ["Il était une fois", "un ballon rouge."]), 6, "fondu", 0.8),
        P(Plein(N[3], haut=True), 4, "zoom", 0.6),
        P(Plein(N[7], tilt=(0.3, 0.7)), 4, "glisse", 0.6),
    ]
    return [Chapter("saga", "DEMO", 0, plans, fin=1.0)]
