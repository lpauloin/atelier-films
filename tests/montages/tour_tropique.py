"""Le style tropique (clair, plein écran) et ses écrans vifs."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bright import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    plans = [
        P(Lettres("DEMO", N[0], "un essai"), 8),
        P(Plein(N[1], lieu="Le lac"), 4, "luma", 0.8),
        P(Tirages([N[3], N[8]], lieu="Les verticales"), 6, "iris", 0.8),
        P(Mosaique(N[:4]), 6, "bandes", 0.6),
        P(Pellicule(N[4:9]), 6, "volets", 0.6),
        P(Vrac(N[6:11]), 6, "pose", 0.6),
        P(Coup(N[2]), 4, "flash", 0.4),
        P(HorsCadre(N[5]), 6, "feuilles", 0.8),
        P(Jumelles(N[7], "LE BALLON", ["rouge", "rond"]), 6, "fondu", 0.6),
    ]
    return [Chapter("tropique", "DEMO", 0, plans, fin=1.0)]
