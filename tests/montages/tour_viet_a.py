"""The viet_a style: silk, lacquer and lanterns. Its decor images (lacquer panel, sheet of motifs, bamboos) are drawn
stand-ins. The embroidered map, which needs the real coastline, has its own tour: tour_viet_a_carte."""

from atelier import project
import _assets

_assets.image("visuels/laque.png", 1344, 756, 11)  # the painting under the lacquer
_assets.planche("visuels/motifs.png")  # nine motifs on white, three per row
_assets.tiges("visuels/bambous.png", [0.080, 0.215, 0.363, 0.500, 0.643, 0.785, 0.93])  # the stalks viet_a.TIGES points at
_assets.suite("visuels/demo_riziere", 70, graine=5)

from atelier.core.montage import P, Chapter
from atelier.themes.lacquer_silk import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]
PAS = 0.5


def film():
    un = [
        P(Laque("laque", "Việt Nam", "tháng 5 · mai"), 8),
        *lieu("Sài Gòn", "Saigon · 10 mai", [P(Vue(N[0]), 4, "ponce", 0.7), P(Vue(N[1], pan=(0.3, 0.7)), 4)]),
        P(Vue(N[3], tilt=(0.62, 0.38), z=(1.02, 1.02)), 4, "store", 0.7),
        P(Bambouseraie(N[4]), 6, "bambous", 0.7),
        P(KeoQuan(N[5:9], pas=PAS, tous=2, ancres={N[5]: (0.5, 0.5)}), 8, "nacre", 0.9),
    ]
    deux = [
        P(Reflet(N[9]), 6),
        P(Paravent([N[3], N[8], N[3]]), 6, "coudre", 0.7),
        P(Soie([N[8], N[3]]), 6, "fondu", 0.6),
        P(Soie([N[3], N[8], N[3]], dur=1.5, sens=-1), 4, "fondu", 0.6),
        P(Coffret(N[4:8], pas=PAS), 8, "fondu", 0.6),
        P(Suite("demo_riziere"), 4, "fondu", 0.6),
        P(Suite("demo_riziere", vitesse=0.5, debut=10), 4, "fondu", 0.6),
        P(Fin(N[10], fondu=1.5), 4, "fondu", 0.6),
        P(Noir(), 1),
    ]
    return [Chapter("viet_a", "DEMO", 0, un, fin=0.5), Chapter("viet_a 2", "DEMO", 0, deux, fin=1.0)]
