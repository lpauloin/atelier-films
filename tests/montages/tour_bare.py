"""The bare theme: full-frame photos, vertical photos travelled along, panorama, wall of photos, places."""

from atelier import project
from atelier.core.montage import P, Chapter
from atelier.themes.bare import *

N = [f"DEMO_{i:04d}" for i in range(1, 13)]


def film():
    shots = [
        P(View(N[0]), 4, over=place("LE CAMP", "4 130 m")),
        P(View(N[1], "back"), 4, "cloud", 1.0),
        P(TallScan(N[3]), 6, "prayer_wheel", 1.0),
        P(SideBySide(N[3], N[8]), 6, "crossfade", 0.8),
        P(Wide(N[2]), 6, "crossfade", 0.8),
        P(Wall(N, 4, 4, 9), 8, "crossfade", 0.8),
    ]
    return [Chapter("annapurna", "DEMO", 0, shots, end=1.0)]
