"""The bright theme (light, full screen) and its lively split screens."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bright import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    shots = [
        P(Letters("DEMO", N[0], "un essai"), 8),
        P(FullFrame(N[1], place="Le lac"), 4, "luma", 0.8),
        P(Prints([N[3], N[8]], place="Les verticales"), 6, "iris", 0.8),
        P(Mosaic(N[:4]), 6, "bands", 0.6),
        P(Filmstrip(N[4:9]), 6, "shutters", 0.6),
        P(Scatter(N[6:11]), 6, "laid_print", 0.6),
        P(Punch(N[2]), 4, "flash", 0.4),
        P(OutOfFrame(N[5]), 6, "leaves", 0.8),
        P(Binoculars(N[7], "LE BALLON", ["rouge", "rond"]), 6, "crossfade", 0.6),
    ]
    return [Chapter("tropique", "DEMO", 0, shots, end=1.0)]
