"""The illuminated theme: the illuminated travel notebook (tiles, kilims, gilded cartouches, painted map), all drawn in code."""

from atelier import project
import _assets

# three friends on one photo, for the wall of tiles (a face per tile)
_assets.faces("DEMO_0012", [(0.22, 0.42, 0.07, 0.11), (0.47, 0.40, 0.07, 0.11), (0.72, 0.43, 0.07, 0.11)])

from atelier.core.montage import P, Chapter
from atelier.themes.illuminated import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
STEP = 0.5
G = "DEMO_0012"
# Only the photos 4, 6 and 10 go through the enhancement, which is slow on large prints. The others are declared RAW
# (the gentle grading only): among them the photos that tour_carved_stone and tour_rock_windows enhance, since the three styles keep
# their enhanced photos in the same folder (work/improve).
RAW.update(n for n in N if n not in (N[3], N[5], N[9]))


def film():
    one = [
        P(Title("Kapadokya", "la Cappadoce", N[0], date="2009"), 6),
        P(Map("all", 1, stage=1), 8, "page", 1.0),
        P(Map(1, 2, stage=2, seen=1, arrival=1.0), 6, "kilim", 0.8),
        P(FullFrame(N[1], tr="Vadi", fr="la vallée"), 4, "tiles", 1.0),
        P(FullFrame(N[2], fr="à droite, en haut", side="r", top=True, pan=(0.3, 0.7)), 4, "curtain", 0.8),
        P(Page([N[4]], tr="Göl", fr="le lac"), 4, "nazar", 0.8),
        P(Page([N[5], N[3]], fr="deux photos", border="kilim", g=1), 4, "ebru", 0.8),
        P(Page([N[6], N[7], N[8]], border="gold"), 4, "crossfade", 0.6),
        P(Page([N[9]], orn="kilim", side="l", border="iznik"), 4, "crossfade", 0.6),
        P(Page([N[10]], orn="tiles"), 4, "crossfade", 0.6),
    ]
    two = [
        P(Medallions([(N[0], 0.5, 0.5, 0.5), (N[1], 0.5, 0.5, 0.5), (N[2], 0.5, 0.5, 0.6)], tr="Kızlar", fr="les filles", step=STEP), 6),
        P(Semse(N[4], 0.5, 0.5, 0.6, tr="Rehber", fr="la guide"), 4, "crossfade", 0.6),
        P(Frieze([N[5], N[6], N[7], N[9]], tr="Arkadaşlar", fr="les copains", step=STEP), 6, "crossfade", 0.6),
        P(Wall([(G, 0), (G, 1), (G, 2)], cols=3, rows=2, step=STEP, tr="Hepsi", fr="tous"), 6, "crossfade", 0.6),
        P(Dervish(N[10], step=STEP, tr="Semazen", fr="la ronde"), 6, "crossfade", 0.6),
    ]
    return [Chapter("illuminated", "DEMO", 0, one, end=0.5), Chapter("illuminated 2", "DEMO", 0, two, end=1.0)]
