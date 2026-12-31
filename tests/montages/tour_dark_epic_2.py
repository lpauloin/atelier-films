"""The dark_epic theme, second part: the video clip, the strips that drop into place, the light options of FullFrame and Hero."""

from atelier import project
import _assets

_assets.video("DEMO_0003", 1, 2)

from atelier.core.montage import P, Chapter
from atelier.themes.dark_epic import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    shots = [
        P(Film("DEMO_0003", 1, 2, said=["Le vent se lève"]), 4),
        P(Film("DEMO_0003", 1, 2, speed=0.5, k=0.6, said=["Plus lentement,", "plus sombre"], top=True, cy=0.4), 4, "black", 0.6),
        P(triptych(N[8:11], 0.5), 6, "crossfade", 0.6),
        P(triptych([N[0], N[1], N[4], N[5]], 0.5, direction=("b", "t", "b", "t")), 6, "shattering", 0.8),
        P(FullFrame(N[9], bloom=0.6, rays=(0.3, 0.2), step=0.5, place="LE COL", said=["sous la lumière"]), 4, "luma", 0.8),
        P(Hero(N[10], "LE BALLON", "vu d'en bas", said=["il attend"], side="r", bottom=True, step=0.5), 6, "wing", 0.8),
        P(FullFrame(N[11], z=(1.1, 1.0), k=0.7, anchor=(0.4, 0.5), tight=1.0), 4, "crossfade", 0.6),
    ]
    return [Chapter("dark_epic 2", "DEMO", 0, shots, end=1.0)]
